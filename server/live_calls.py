"""Live PBX call transcription hub (AMI MixMonitor → Whisper → WebSocket)."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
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
    caller: str = ""
    connected_line: str = ""
    remote_file: str = ""
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    partial_text: str = ""
    final_text: str = ""
    status: str = "starting"  # starting | live | ended | error
    error: str = ""


class LiveCallHub:
    """Tracks active PBX calls and fans out live transcripts to browsers."""

    def __init__(self) -> None:
        self.calls: dict[str, LiveCallState] = {}
        self._subscribers: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.meter = PerformanceMeter()

    def list_calls(self) -> list[dict[str, Any]]:
        return [self._public(call) for call in self.calls.values()]

    def _public(self, call: LiveCallState) -> dict[str, Any]:
        return {
            "call_id": call.call_id,
            "channel": call.channel,
            "uniqueid": call.uniqueid,
            "caller": call.caller,
            "connected_line": call.connected_line,
            "started_at": call.started_at,
            "partial_text": call.partial_text,
            "final_text": call.final_text,
            "status": call.status,
            "error": call.error,
            "text": call.partial_text or call.final_text,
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
    ) -> None:
        call = self.calls.get(call_id)
        if call is None:
            return
        if is_final:
            call.final_text = text
            call.partial_text = text
        else:
            call.partial_text = text
        call.status = "live"
        await self.broadcast(
            {
                "type": "final" if is_final else "partial",
                "call_id": call_id,
                "text": text,
                "processing_ms": processing_ms,
                "call": self._public(call),
            }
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
    """SSH-tails a remote MixMonitor .sln and runs rolling Whisper ASR."""

    def __init__(
        self,
        *,
        call: LiveCallState,
        config: Optional[dict[str, Any]] = None,
        hub: Optional[LiveCallHub] = None,
        language: str = DEFAULT_LANGUAGE,
        model: str = MODEL,
    ) -> None:
        self.call = call
        self.config = config or load_asterisk_config()
        self.hub = hub or live_hub
        self.language = language
        self.model = model
        self._task: Optional[asyncio.Task] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._expect_script: Optional[Path] = None
        self._session = StreamingSession(
            language=language,
            model=model,
            sample_rate=SAMPLE_RATE,
            interval_s=1.2,
            window_s=10.0,
            min_rms=0.0005,
            meter=self.hub.meter,
        )
        self._partial_task: Optional[asyncio.Future] = None
        self._executor_busy = False

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"live-{self.call.call_id}")

    async def stop(self) -> None:
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3)
            except Exception:
                self._proc.kill()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        if self._expect_script and self._expect_script.exists():
            self._expect_script.unlink(missing_ok=True)

    async def _run(self) -> None:
        try:
            cmd = _build_ssh_tail_command(
                host=self.config["host"],
                user=self.config["ssh_user"],
                port=int(self.config["ssh_port"]),
                password=self.config.get("ssh_password") or "",
                key_path=self.config.get("ssh_key") or "",
                remote_file=self.call.remote_file,
            )
            if cmd and Path(cmd[0]).name == "expect" and len(cmd) >= 3 and cmd[1] == "-f":
                self._expect_script = Path(cmd[2])

            env = dict(os.environ)
            password = (self.config.get("ssh_password") or "").strip().strip("'").strip('"')
            if password and not (self.config.get("ssh_key") or ""):
                env["SSHPASS"] = password
                env.pop("SSH_ASKPASS", None)
                env["SSH_ASKPASS_REQUIRE"] = "never"
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            self.call.status = "live"
            await self.hub.broadcast(
                {"type": "call_live", "call": self.hub._public(self.call)}
            )
            assert self._proc.stdout is not None
            buf = bytearray()
            chunk_bytes = int(TELEPHONY_RATE * 0.2) * 2  # 200ms of 8 kHz PCM16
            while True:
                data = await self._proc.stdout.read(chunk_bytes)
                if not data:
                    break
                buf.extend(data)
                # Keep even length for int16 frames.
                usable = len(buf) - (len(buf) % 2)
                if usable <= 0:
                    continue
                pcm8 = bytes(buf[:usable])
                del buf[:usable]
                pcm16 = upsample_8k_to_16k(pcm8)
                self._session.append_pcm16(pcm16)
                await self._maybe_partial()

            # Final pass when stream ends.
            update = await asyncio.to_thread(self._session.finalize)
            if update is not None and update.text.strip():
                await self.hub.update_transcript(
                    self.call.call_id,
                    text=update.text,
                    is_final=True,
                    processing_ms=update.processing_ms,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("live stream failed for %s", self.call.call_id)
            await self.hub.end_call(self.call.call_id, error=str(exc))
        finally:
            if self._expect_script and self._expect_script.exists():
                self._expect_script.unlink(missing_ok=True)

    async def _maybe_partial(self) -> None:
        if self._executor_busy or not self._session.ready_for_partial():
            return
        self._executor_busy = True

        def _partial() -> Optional[TranscriptUpdate]:
            try:
                return self._session.transcribe(is_final=False)
            finally:
                pass

        try:
            update = await asyncio.to_thread(_partial)
            if update is not None and update.text.strip():
                await self.hub.update_transcript(
                    self.call.call_id,
                    text=update.text,
                    is_final=False,
                    processing_ms=update.processing_ms,
                )
        except Exception:
            logger.exception("live partial failed for %s", self.call.call_id)
        finally:
            self._executor_busy = False
