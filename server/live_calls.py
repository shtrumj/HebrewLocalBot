"""Live PBX call transcription hub (AMI MixMonitor → Whisper → WebSocket)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import WebSocket

from server.config import DEFAULT_LANGUAGE, MODEL, SAMPLE_RATE, load_asterisk_config
from server.performance import PerformanceMeter
from server.streaming import StreamingSession, TranscriptUpdate

logger = logging.getLogger(__name__)

TELEPHONY_RATE = 8_000
LIVE_PREFIXES = ("SIP/", "IAX2/", "DAHDI/", "PJSIP/", "Zap/", "MISDN/", "Dongle/")
SKIP_PREFIXES = ("Local/", "AsyncGoto/", "Parking/", "Agent/")


def upsample_8k_to_16k(pcm16: bytes) -> bytes:
    """Linear upsample little-endian int16 mono 8 kHz → 16 kHz."""
    if not pcm16:
        return b""
    # Drop trailing odd byte if any.
    usable = pcm16 if len(pcm16) % 2 == 0 else pcm16[:-1]
    if not usable:
        return b""
    samples = np.frombuffer(usable, dtype="<i2").astype(np.float32)
    if samples.size == 0:
        return b""
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=samples.size * 2, endpoint=False)
    up = np.interp(x_new, x_old, samples)
    return np.clip(up, -32768, 32767).astype("<i2").tobytes()


def pcm_window_rms(path: Path, t0: float, t1: float, sample_rate: int = SAMPLE_RATE) -> float:
    """RMS of a 16-bit PCM window. Missing or short files count as silence."""
    try:
        if not path.is_file():
            return 0.0
        start = max(0, int(t0 * sample_rate))
        end = max(start, int(t1 * sample_rate))
        with path.open("rb") as handle:
            handle.seek(start * 2)
            raw = handle.read((end - start) * 2)
        if len(raw) < 4:
            return 0.0
        samples = np.frombuffer(raw[: len(raw) - (len(raw) % 2)], dtype="<i2").astype(np.float32)
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(samples))))
    except Exception:
        return 0.0


def speaker_for_span(
    pcm_paths: dict[str, Path],
    t0: float,
    t1: float,
    fallback: str = "mixed",
) -> str:
    """Label a live window by which side leg actually has the energy."""
    caller = pcm_window_rms(pcm_paths.get("caller") or Path(), t0, t1)
    agent = pcm_window_rms(pcm_paths.get("agent") or Path(), t0, t1)
    if caller < 400.0 and agent < 400.0:
        return fallback or "mixed"
    if caller >= agent * 1.25 and caller >= 400.0:
        return "caller"
    if agent >= caller * 1.25 and agent >= 400.0:
        return "agent"
    return "caller" if caller >= agent else "agent"


def segment_span(update: TranscriptUpdate) -> tuple[float, float]:
    """Place text where its audio sits in the recording, not when decode finished."""
    t0 = max(0.0, float(getattr(update, "audio_origin_s", 0.0) or 0.0))
    t1 = t0 + max(0.0, float(update.audio_seconds or 0.0))
    return t0, t1


def is_monitorable_channel(channel: str) -> bool:
    if not channel:
        return False
    if any(channel.startswith(prefix) for prefix in SKIP_PREFIXES):
        return False
    return any(channel.startswith(prefix) for prefix in LIVE_PREFIXES)


@dataclass
class LiveCallState:
    call_id: str
    channel: str
    uniqueid: str
    linkedid: str = ""
    caller: str = ""
    connected_line: str = ""
    direction: str = "inbound"
    remote_file: str = ""
    remote_caller_file: str = ""
    remote_agent_file: str = ""
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    partial_text: str = ""
    final_text: str = ""
    status: str = "starting"  # starting | live | ended | error
    error: str = ""
    segments: list[dict[str, Any]] = field(default_factory=list)
    audio: dict[str, str] = field(default_factory=dict)


class LiveCallHub:
    """Tracks active PBX calls and fans out live transcripts to browsers."""

    def __init__(self) -> None:
        self.calls: dict[str, LiveCallState] = {}
        self._subscribers: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.meter = PerformanceMeter()

    def list_calls(self) -> list[dict[str, Any]]:
        return [self._public(call) for call in self.calls.values()]

    def get_call(self, call_id: str) -> Optional[dict[str, Any]]:
        call = self.calls.get(call_id)
        return self._public(call) if call else None

    def _public(self, call: LiveCallState) -> dict[str, Any]:
        preview = call.partial_text or call.final_text
        if len(preview) > 160:
            preview = preview[:160] + "…"
        return {
            "call_id": call.call_id,
            "channel": call.channel,
            "uniqueid": call.uniqueid,
            "linkedid": call.linkedid,
            "caller": call.caller,
            "connected_line": call.connected_line,
            "started_at": call.started_at,
            "partial_text": call.partial_text,
            "final_text": call.final_text,
            "status": call.status,
            "error": call.error,
            "text": call.partial_text or call.final_text,
            "preview": preview,
            "segments": call.segments,
            "audio": call.audio,
            "speakers": sorted(
                {
                    str(seg.get("speaker") or "")
                    for seg in call.segments
                    if seg.get("speaker")
                }
            ),
        }

    async def subscribe(self, websocket: WebSocket) -> None:
        self._subscribers.add(websocket)
        await websocket.send_json(
            {"type": "snapshot", "calls": self.list_calls()}
        )

    def unsubscribe(self, websocket: WebSocket) -> None:
        self._subscribers.discard(websocket)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._subscribers):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._subscribers.discard(ws)

    async def upsert_call(self, state: LiveCallState) -> None:
        async with self._lock:
            self.calls[state.call_id] = state
        await self.broadcast({"type": "call_started", "call": self._public(state)})

    async def update_transcript(
        self,
        call_id: str,
        *,
        text: str,
        is_final: bool,
        processing_ms: float = 0.0,
        speaker: str = "mixed",
        segment: Optional[dict[str, Any]] = None,
    ) -> None:
        call = self.calls.get(call_id)
        if call is None:
            return
        if is_final:
            call.final_text = text
            call.partial_text = text
        else:
            call.partial_text = text
            if not call.final_text or len(text) >= len(call.final_text):
                # Keep best cumulative text even while still live.
                call.final_text = text
        if segment:
            is_seg_final = bool(segment.get("final"))
            if is_seg_final:
                # Drop trailing non-final for same speaker, then append commit.
                while call.segments and not call.segments[-1].get("final"):
                    call.segments.pop()
                call.segments.append(segment)
            else:
                if (
                    call.segments
                    and not call.segments[-1].get("final")
                    and call.segments[-1].get("speaker") == segment.get("speaker")
                ):
                    call.segments[-1] = segment
                else:
                    call.segments.append(segment)
        call.status = "live"
        await self.broadcast(
            {
                "type": "final" if is_final else "partial",
                "call_id": call_id,
                "text": text,
                "speaker": speaker,
                "processing_ms": processing_ms,
                "call": self._public(call),
            }
        )
        from server.tika_bot import notify_transcript

        asyncio.get_running_loop().create_task(
            asyncio.to_thread(notify_transcript, call_id, text, final=is_final)
        )

    async def end_call(self, call_id: str, *, error: str = "") -> Optional[LiveCallState]:
        call = self.calls.get(call_id)
        if call is None:
            return None
        call.status = "error" if error else "ended"
        call.error = error
        if call.partial_text and not call.final_text:
            call.final_text = call.partial_text
        await self.broadcast({"type": "call_ended", "call": self._public(call)})
        return call

    async def apply_retranscript(
        self,
        call_id: str,
        *,
        text: str,
        segments: list[dict[str, Any]],
        audio: Optional[dict[str, str]] = None,
    ) -> None:
        """Replace the one-channel live transcript with the two-speaker catalog."""
        call = self.calls.get(call_id)
        if call is None:
            return
        call.final_text = text
        call.partial_text = text
        call.segments = list(segments)
        if audio:
            call.audio = dict(audio)
        call.status = "ended"
        await self.broadcast({"type": "call_ended", "call": self._public(call)})

    async def remove_call(self, call_id: str) -> None:
        async with self._lock:
            self.calls.pop(call_id, None)


live_hub = LiveCallHub()


def _build_ssh_tail_command(
    *,
    host: str,
    user: str,
    port: int,
    password: str,
    key_path: str,
    remote_file: str,
) -> list[str]:
    remote = (
        f"for i in $(seq 1 100); do "
        f"if [ -f '{remote_file}' ]; then break; fi; sleep 0.1; done; "
        f"tail -f -c +1 '{remote_file}'"
    )
    ssh = shutil.which("ssh")
    if not ssh:
        raise RuntimeError("ssh not found")
    base = [
        ssh,
        "-p",
        str(port),
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=15",
    ]
    if key_path:
        base.extend(["-i", key_path])
    elif password:
        base.extend(
            [
                "-o",
                "PreferredAuthentications=password",
                "-o",
                "PubkeyAuthentication=no",
            ]
        )
    base.extend([f"{user}@{host}", remote])

    if password and not key_path:
        sshpass = shutil.which("sshpass")
        if not sshpass:
            raise RuntimeError(
                "sshpass is required for live PBX audio (brew install sshpass)"
            )
        # Caller must set SSHPASS in the process env (see LiveCallStreamer._run).
        return [sshpass, "-e", *base]

    return base


class LiveCallStreamer:
    """SSH-tails MixMonitor legs, catalogs audio locally, diarizes by energy."""

    def __init__(
        self,
        *,
        call: LiveCallState,
        config: Optional[dict[str, Any]] = None,
        hub: Optional[LiveCallHub] = None,
        language: str = DEFAULT_LANGUAGE,
        model: str = MODEL,
    ) -> None:
        from server.asr_enhance import (
            build_initial_prompt,
            crm_lexicon,
            is_desk_opener_call,
        )
        from server.voice_catalog import catalog_dir, save_manifest

        self.call = call
        self.config = config or load_asterisk_config()
        self.hub = hub or live_hub
        self.language = language
        self.model = model
        self._tasks: list[asyncio.Task] = []
        self._procs: list[asyncio.subprocess.Process] = []
        self._session = StreamingSession(
            language=language,
            model=model,
            sample_rate=SAMPLE_RATE,
            interval_s=1.4,
            window_s=12.0,
            min_rms=0.0004,
            meter=self.hub.meter,
        )
        customer_name = ""
        company = ""
        try:
            from server.crm import find_customer_by_phone, normalize_phone

            for raw in (call.caller or "", call.connected_line or ""):
                phone = normalize_phone(raw)
                if len(phone) < 9:
                    continue
                customer = find_customer_by_phone(phone)
                if not customer:
                    continue
                # A company or email means the name came from Tika, not a transcript guess.
                if not (customer.get("company") or customer.get("email")):
                    continue
                raw_name = (customer.get("name") or "").strip()
                if raw_name and not re.fullmatch(r"לקוח\s+\d+", raw_name):
                    customer_name = raw_name
                company = (customer.get("company") or "").strip()
                break
        except Exception:
            logger.debug("caller CRM lookup failed", exc_info=True)
        lexicon = crm_lexicon(call.connected_line or call.caller or "")
        if company and company not in lexicon:
            lexicon = [company, *lexicon]
        if customer_name and customer_name not in lexicon:
            lexicon = [customer_name, *lexicon]
        self._session.known_terms = lexicon
        self._session.party_name = customer_name
        self._session.party_company = company
        # Desk channel (e.g. SIP/209) answering outside or internal — opens "טרוט שלום".
        desk_opener = is_desk_opener_call(
            channel=call.channel,
            caller=call.caller or "",
            connected_line=call.connected_line or "",
        )
        self._session.initial_prompt = build_initial_prompt(
            language=language,
            customer_name=customer_name,
            company=company,
            known_terms=lexicon[:40],
            desk_opener=desk_opener,
        )
        # Audio overlap already links commits. Conditioning on the previous
        # transcript makes Whisper repeat the opening line on every window.
        self._session.condition_on_previous_text = False
        self._session.use_bert_polish = (
            str(self.config.get("use_bert_polish") or os.getenv("ASR_USE_BERT", "1"))
            in {"1", "true", "yes"}
        )
        self._executor_busy = False
        self._commit_fail_until = 0.0
        self._catalog = catalog_dir(call.call_id)
        self._pcm_paths = {
            "mixed": self._catalog / "mixed.pcm",
            "caller": self._catalog / "caller.pcm",
            "agent": self._catalog / "agent.pcm",
        }
        for path in self._pcm_paths.values():
            path.write_bytes(b"")
        from server.share_ids import new_share_uuid

        save_manifest(
            call.call_id,
            {
                "channel": call.channel,
                "caller": call.caller,
                "connected_line": call.connected_line,
                "direction": call.direction or "inbound",
                "started_at": call.started_at,
                "uniqueid": call.uniqueid,
                "linkedid": call.linkedid,
                "share_uuid": new_share_uuid(),
            },
        )
        self._last_speaker = "mixed"
        # Audio bytes wait here while Whisper runs, so the SSH reader never blocks.
        self._pcm_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._capture_done = asyncio.Event()

    def start(self) -> None:
        self._tasks.append(
            asyncio.create_task(
                self._consume_transcript(), name=f"asr-{self.call.call_id}"
            )
        )
        self._tasks.append(
            asyncio.create_task(self._run_leg("mixed", self.call.remote_file), name=f"mix-{self.call.call_id}")
        )
        if self.call.remote_caller_file:
            self._tasks.append(
                asyncio.create_task(
                    self._run_leg("caller", self.call.remote_caller_file, transcribe=False),
                    name=f"caller-{self.call.call_id}",
                )
            )
        if self.call.remote_agent_file:
            self._tasks.append(
                asyncio.create_task(
                    self._run_leg("agent", self.call.remote_agent_file, transcribe=False),
                    name=f"agent-{self.call.call_id}",
                )
            )

    async def stop(self) -> None:
        # Close the tails first and let the reader drain them. Cancelling the
        # reader while it is inside Whisper used to drop the rest of the call.
        for proc in self._procs:
            if proc.returncode is None:
                proc.terminate()
        for proc in self._procs:
            try:
                await asyncio.wait_for(proc.wait(), timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._tasks, return_exceptions=True),
                    timeout=180,
                )
            except asyncio.TimeoutError:
                for task in self._tasks:
                    task.cancel()
                await asyncio.gather(*self._tasks, return_exceptions=True)
                while not self._pcm_queue.empty():
                    self._session.append_pcm16(self._pcm_queue.get_nowait())
        self._tasks.clear()
        self._procs.clear()

        # Final ASR + local catalog finalize.
        update = await asyncio.to_thread(self._session.finalize)
        if update is not None and (update.committed_delta or "").strip():
            delta = update.committed_delta.strip()
            t0, t1 = segment_span(update)
            speaker = speaker_for_span(self._pcm_paths, t0, t1, self._last_speaker)
            await self.hub.update_transcript(
                self.call.call_id,
                text=update.text,
                is_final=True,
                processing_ms=update.processing_ms,
                speaker=speaker,
                segment={
                    "speaker": speaker,
                    "text": delta,
                    "t0": t0,
                    "t1": t1,
                    "final": True,
                },
            )
        from server.voice_catalog import (
            finalize_call_audio,
            load_manifest,
            save_manifest,
            save_segments,
        )

        self.call.audio = finalize_call_audio(self.call.call_id)
        try:
            from pathlib import Path

            from server.asr_enhance import (
                crm_lexicon,
                domain_lexicon,
                drop_noise_hallucinations,
                mark_loose_context,
                retroactive_name_repair,
            )
            from server.config import ROOT

            audio_by: dict[str, Path] = {}
            for kind, rel in (self.call.audio or {}).items():
                if not rel:
                    continue
                path = Path(str(rel))
                if not path.is_absolute():
                    path = ROOT / path
                if path.is_file():
                    audio_by[str(kind)] = path
            self.call.segments = drop_noise_hallucinations(
                self.call.segments or [],
                audio_by_speaker=audio_by or None,
            )
            try:
                from server.call_summary import (
                    _samples_from_audio_paths,
                    recover_live_coverage_gaps,
                )
                from server.config import MODEL, load_credentials

                gap_samples = _samples_from_audio_paths(audio_by)
                if gap_samples:
                    creds = load_credentials()
                    self.call.segments = recover_live_coverage_gaps(
                        self.call.segments or [],
                        gap_samples,
                        model_id=creds.get("model", MODEL),
                        language="he",
                    )
            except Exception:
                logger.debug("live gap recovery failed", exc_info=True)
            phone = (self.call.caller or "").strip()
            lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
            self.call.segments = retroactive_name_repair(
                self.call.segments or [], extra_terms=lexicon
            )
            relisten = None
            try:
                from server.call_summary import (
                    _samples_from_audio_paths,
                    context_relisten_fn,
                )
                from server.config import MODEL, load_credentials

                samples = _samples_from_audio_paths(audio_by)
                if samples:
                    creds = load_credentials()
                    relisten = context_relisten_fn(
                        samples,
                        model_id=creds.get("model", MODEL),
                        language="he",
                    )
            except Exception:
                logger.debug("live context relisten setup failed", exc_info=True)
            self.call.segments = mark_loose_context(
                self.call.segments, lexicon=lexicon, relisten_fn=relisten
            )
            from server.sentence_scores import attach_consistency_scores

            self.call.segments = attach_consistency_scores(
                self.call.segments, lexicon=lexicon
            )
        except Exception:
            logger.debug("loose context on live call failed", exc_info=True)
        save_segments(self.call.call_id, self.call.segments)
        # Mark empty MixMonitor sides so offline ASR never hunts foreign catalogs.
        missing_caller = False
        try:
            from server.voice_catalog import empty_recorded_side_leg

            missing_caller = empty_recorded_side_leg(self.call.call_id, "caller")
        except Exception:
            missing_caller = False
        save_manifest(
            self.call.call_id,
            {
                **load_manifest(self.call.call_id),
                "channel": self.call.channel,
                "caller": self.call.caller,
                "connected_line": self.call.connected_line,
                "direction": self.call.direction or "inbound",
                "started_at": self.call.started_at,
                "uniqueid": self.call.uniqueid,
                "linkedid": self.call.linkedid,
                "missing_caller_leg": missing_caller,
                "text": self.call.final_text or self.call.partial_text,
                "audio": self.call.audio,
                "speakers": sorted(
                    {
                        str(seg.get("speaker") or "")
                        for seg in self.call.segments
                        if seg.get("speaker")
                    }
                ),
            },
        )

    async def _run_leg(
        self, leg: str, remote_file: str, *, transcribe: bool = True
    ) -> None:
        try:
            cmd = _build_ssh_tail_command(
                host=self.config["host"],
                user=self.config["ssh_user"],
                port=int(self.config["ssh_port"]),
                password=self.config.get("ssh_password") or "",
                key_path=self.config.get("ssh_key") or "",
                remote_file=remote_file,
            )
            env = dict(os.environ)
            password = (self.config.get("ssh_password") or "").strip().strip("'").strip('"')
            if password and not (self.config.get("ssh_key") or ""):
                env["SSHPASS"] = password
                env.pop("SSH_ASKPASS", None)
                env["SSH_ASKPASS_REQUIRE"] = "never"
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
            )
            self._procs.append(proc)
            if transcribe:
                self.call.status = "live"
                await self.hub.broadcast(
                    {"type": "call_live", "call": self.hub._public(self.call)}
                )
            assert proc.stdout is not None
            buf = bytearray()
            chunk_bytes = int(TELEPHONY_RATE * 0.2) * 2
            while True:
                data = await proc.stdout.read(chunk_bytes)
                if not data:
                    break
                buf.extend(data)
                usable = len(buf) - (len(buf) % 2)
                if usable <= 0:
                    continue
                pcm8 = bytes(buf[:usable])
                del buf[:usable]
                pcm16 = upsample_8k_to_16k(pcm8)
                with self._pcm_paths[leg].open("ab") as handle:
                    handle.write(pcm16)
                if not transcribe:
                    # Energy-only tracking for diarization hints.
                    samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32)
                    if samples.size:
                        rms = float(np.sqrt(np.mean(np.square(samples))))
                        if rms > 400:
                            self._last_speaker = (
                                "caller" if leg == "caller" else "agent"
                            )
                    continue
                # Never await Whisper here. A slow decode used to fill the SSH
                # pipe and the hangup then killed the tail, cutting the recording.
                self._pcm_queue.put_nowait(pcm16)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if transcribe:
                logger.exception("live stream failed for %s", self.call.call_id)
                await self.hub.end_call(self.call.call_id, error=str(exc))
        finally:
            if transcribe:
                self._capture_done.set()

    async def _consume_transcript(self) -> None:
        """Transcribe queued PCM without stalling the recording reader."""
        while True:
            if self._capture_done.is_set() and self._pcm_queue.empty():
                break
            try:
                pcm16 = await asyncio.wait_for(self._pcm_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            self._session.append_pcm16(pcm16)
            await self._maybe_commit()
            await self._maybe_partial()

    async def _maybe_commit(self) -> None:
        if self._executor_busy or not self._session.needs_commit():
            return
        if time.monotonic() < self._commit_fail_until:
            return
        self._executor_busy = True
        try:
            update = await asyncio.to_thread(self._session.commit_ready)
            if update is not None and (update.committed_delta or "").strip():
                delta = update.committed_delta.strip()
                t0, t1 = segment_span(update)
                speaker = speaker_for_span(
                    self._pcm_paths, t0, t1, self._last_speaker or "mixed"
                )
                await self.hub.update_transcript(
                    self.call.call_id,
                    text=update.text,
                    is_final=False,
                    processing_ms=update.processing_ms,
                    speaker=speaker,
                    segment={
                        "speaker": speaker,
                        "text": delta,
                        "t0": t0,
                        "t1": t1,
                        "final": True,
                    },
                )
        except Exception:
            # Avoid tight retry loops when decode kwargs/runtime fail.
            self._commit_fail_until = time.monotonic() + 2.0
            logger.exception("live commit failed for %s", self.call.call_id)
        finally:
            self._executor_busy = False

    async def _maybe_partial(self) -> None:
        if self._executor_busy or not self._session.ready_for_partial():
            return
        self._executor_busy = True
        try:
            update = await asyncio.to_thread(self._session.transcribe, is_final=False)
            if update is not None and update.text.strip():
                speaker = self._last_speaker or "mixed"
                # Show only the live hypothesis tail in the segment; full text on call.
                hyp = (update.hypothesis or update.text).strip()
                await self.hub.update_transcript(
                    self.call.call_id,
                    text=update.text,
                    is_final=False,
                    processing_ms=update.processing_ms,
                    speaker=speaker,
                    segment={
                        "speaker": speaker,
                        "text": hyp,
                        "t0": segment_span(update)[0],
                        "t1": segment_span(update)[1],
                        "final": False,
                    },
                )
        except Exception:
            logger.exception("live partial failed for %s", self.call.call_id)
        finally:
            self._executor_busy = False
