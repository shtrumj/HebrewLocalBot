"""Compare local Whisper turns to ElevenLabs Scribe and collect review deltas."""

from __future__ import annotations

import re
import uuid
from typing import Any

from server.elevenlabs_scribe import load_cached, transcribe_call
from server.voice_catalog import audio_path, load_segments, read_wav_f32, write_wav_pcm16
from server.config import ROOT, SAMPLE_RATE
from pathlib import Path
import numpy as np

LISTEN_PAD_S = 5.0


def _norm_token(token: str) -> str:
    return re.sub(r"[^\wא-ת]+", "", (token or "").strip().lower())


def _norm_phrase(text: str) -> str:
    toks = [_norm_token(t) for t in (text or "").split()]
    return " ".join(t for t in toks if t)


def _local_words(call_id: str) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for seg in load_segments(call_id):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        t0 = float(seg.get("t0") or 0.0)
        t1 = float(seg.get("t1") or t0)
        speaker = str(seg.get("speaker") or "mixed")
        tokens = text.split()
        if not tokens:
            continue
        if t1 <= t0:
            t1 = t0 + max(0.4, 0.25 * len(tokens))
        step = (t1 - t0) / len(tokens)
        for index, token in enumerate(tokens):
            words.append(
                {
                    "text": token,
                    "t0": t0 + index * step,
                    "t1": t0 + (index + 1) * step,
                    "speaker": speaker,
                }
            )
    return words


def _words_in_span(words: list[dict[str, Any]], t0: float, t1: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for word in words:
        mid = (float(word.get("t0") or 0.0) + float(word.get("t1") or 0.0)) / 2.0
        if t0 - 0.05 <= mid <= t1 + 0.05:
            out.append(word)
    return out


def _phrase(words: list[dict[str, Any]]) -> str:
    return " ".join((w.get("text") or "").strip() for w in words if (w.get("text") or "").strip()).strip()


def _cluster_local_spans(local: list[dict[str, Any]], gap_s: float = 0.9) -> list[tuple[float, float, str, list[dict[str, Any]]]]:
    """Build short local phrases for comparison."""
    if not local:
        return []
    ordered = sorted(local, key=lambda w: float(w.get("t0") or 0.0))
    clusters: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = [ordered[0]]
    for word in ordered[1:]:
        prev = current[-1]
        gap = float(word.get("t0") or 0.0) - float(prev.get("t1") or 0.0)
        same = (word.get("speaker") or "") == (prev.get("speaker") or "")
        if same and gap <= gap_s and len(current) < 12:
            current.append(word)
        else:
            clusters.append(current)
            current = [word]
    clusters.append(current)
    spans: list[tuple[float, float, str, list[dict[str, Any]]]] = []
    for cluster in clusters:
        t0 = float(cluster[0].get("t0") or 0.0)
        t1 = float(cluster[-1].get("t1") or t0)
        speaker = str(cluster[0].get("speaker") or "mixed")
        spans.append((t0, t1, speaker, cluster))
    return spans


def find_deltas(call_id: str, *, force_scribe: bool = False, language: str = "he") -> dict[str, Any]:
    """Return disagreements between local ASR and ElevenLabs Scribe v3."""
    scribe = transcribe_call(call_id, language=language, force=force_scribe)
    local = _local_words(call_id)
    remote = list(scribe.get("words") or [])
    deltas: list[dict[str, Any]] = []
    covered_remote: set[int] = set()

    for t0, t1, speaker, cluster in _cluster_local_spans(local):
        ours = _phrase(cluster)
        theirs_words = _words_in_span(remote, t0, t1)
        for word in theirs_words:
            # mark by identity of timing+text
            for index, cand in enumerate(remote):
                if index in covered_remote:
                    continue
                if abs(float(cand.get("t0") or 0) - float(word.get("t0") or 0)) < 0.02 and (
                    cand.get("text") or ""
                ) == (word.get("text") or ""):
                    covered_remote.add(index)
                    break
        theirs = _phrase(theirs_words)
        if not ours and not theirs:
            continue
        if _norm_phrase(ours) == _norm_phrase(theirs):
            continue
        listen_t0 = max(0.0, t0 - LISTEN_PAD_S)
        listen_t1 = t1 + LISTEN_PAD_S
        deltas.append(
            {
                "id": str(uuid.uuid4()),
                "kind": "mismatch" if ours and theirs else ("local_only" if ours else "remote_only"),
                "speaker": speaker,
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "listen_t0": round(listen_t0, 3),
                "listen_t1": round(listen_t1, 3),
                "ours": ours,
                "theirs": theirs,
                "status": "open",
            }
        )

    # Remote phrases that never overlapped a local cluster.
    remote_only: list[dict[str, Any]] = []
    for index, word in enumerate(remote):
        if index in covered_remote:
            continue
        remote_only.append(word)
    if remote_only:
        cluster: list[dict[str, Any]] = []
        for word in sorted(remote_only, key=lambda w: float(w.get("t0") or 0.0)):
            if (
                cluster
                and float(word.get("t0") or 0.0) - float(cluster[-1].get("t1") or 0.0) > 0.9
            ):
                t0 = float(cluster[0].get("t0") or 0.0)
                t1 = float(cluster[-1].get("t1") or t0)
                theirs = _phrase(cluster)
                if theirs and not any(
                    abs(d["t0"] - t0) < 0.35 and _norm_phrase(d["theirs"]) == _norm_phrase(theirs)
                    for d in deltas
                ):
                    deltas.append(
                        {
                            "id": str(uuid.uuid4()),
                            "kind": "remote_only",
                            "speaker": "mixed",
                            "t0": round(t0, 3),
                            "t1": round(t1, 3),
                            "listen_t0": round(max(0.0, t0 - LISTEN_PAD_S), 3),
                            "listen_t1": round(t1 + LISTEN_PAD_S, 3),
                            "ours": "",
                            "theirs": theirs,
                            "status": "open",
                        }
                    )
                cluster = [word]
            else:
                cluster.append(word)
        if cluster:
            t0 = float(cluster[0].get("t0") or 0.0)
            t1 = float(cluster[-1].get("t1") or t0)
            theirs = _phrase(cluster)
            if theirs:
                deltas.append(
                    {
                        "id": str(uuid.uuid4()),
                        "kind": "remote_only",
                        "speaker": "mixed",
                        "t0": round(t0, 3),
                        "t1": round(t1, 3),
                        "listen_t0": round(max(0.0, t0 - LISTEN_PAD_S), 3),
                        "listen_t1": round(t1 + LISTEN_PAD_S, 3),
                        "ours": "",
                        "theirs": theirs,
                        "status": "open",
                    }
                )

    deltas.sort(key=lambda d: float(d.get("t0") or 0.0))
    return {
        "call_id": call_id,
        "model": scribe.get("model") or "scribe_v3",
        "elevenlabs_text": scribe.get("text") or "",
        "elevenlabs_audio": scribe.get("audio") or "",
        "elevenlabs_audio_kind": scribe.get("audio_kind") or "",
        "delta_count": len(deltas),
        "deltas": deltas,
    }


def cut_listen_clip(call_id: str, listen_t0: float, listen_t1: float) -> Path:
    """Write a temporary wav for the ±pad listen window."""
    path = None
    for kind in ("mixed", "agent", "caller"):
        path = audio_path(call_id, kind)
        if path is not None and path.exists():
            break
    if path is None:
        raise FileNotFoundError(f"no audio for {call_id}")
    samples, rate = read_wav_f32(path)
    rate = rate or SAMPLE_RATE
    i0 = max(0, int(float(listen_t0) * rate))
    i1 = min(samples.size, int(float(listen_t1) * rate))
    if i1 <= i0:
        i1 = min(samples.size, i0 + rate)
    clip = np.clip(samples[i0:i1], -32768, 32767).astype("<i2").tobytes()
    out_dir = ROOT / "data" / "asr_delta_clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{call_id}-{int(listen_t0 * 1000)}-{int(listen_t1 * 1000)}.wav"
    write_wav_pcm16(out, clip, sample_rate=rate)
    return out


def resolve_delta(
    call_id: str,
    *,
    choice: str,
    ours: str,
    theirs: str,
    t0: float,
    t1: float,
    speaker: str = "agent",
    custom_text: str = "",
) -> dict[str, Any]:
    """Mark the accurate option and store it as a gold ASR correction."""
    from server.corrections import apply_correction

    choice = (choice or "").strip().lower()
    custom = " ".join((custom_text or "").split())
    ours_s = (ours or "").strip()
    theirs_s = (theirs or "").strip()
    if choice in {"custom", "edit", "manual"}:
        after = custom
        before = ours_s or theirs_s
    elif custom and custom not in {ours_s, theirs_s}:
        # Typed text wins even if a side button was clicked.
        after = custom
        before = ours_s or theirs_s
        choice = "custom"
    elif choice in {"ours", "local", "whisper"}:
        after = ours_s
        before = theirs_s
    elif choice in {"theirs", "eleven", "elevenlabs", "scribe"}:
        after = theirs_s
        before = ours_s
    else:
        raise ValueError("choice must be ours, theirs, or custom")
    if not after:
        raise ValueError("chosen text is empty")
    result = apply_correction(
        call_id,
        text=after,
        speaker=speaker or "agent",
        t0=float(t0),
        t1=float(t1) if float(t1) > float(t0) else float(t0) + 0.5,
    )
    result["delta_choice"] = choice
    result["before_rival"] = before
    return result
