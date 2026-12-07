"""Local voice catalog for PBX calls (audio stays here, not on the PBX)."""

from __future__ import annotations

import json
import logging
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from server.config import ROOT

logger = logging.getLogger(__name__)

CATALOG_ROOT = ROOT / "data" / "voice_catalog"


def catalog_dir(call_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in call_id)
    path = CATALOG_ROOT / safe
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_wav_pcm16(path: Path, pcm16: bytes, *, sample_rate: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm16)
    return path


def append_pcm16(path: Path, pcm16: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(pcm16)


def pcm_file_to_wav(pcm_path: Path, wav_path: Path, *, sample_rate: int = 16_000) -> Optional[Path]:
    if not pcm_path.exists() or pcm_path.stat().st_size < 4:
        return None
    pcm = pcm_path.read_bytes()
    if len(pcm) % 2:
        pcm = pcm[:-1]
    return write_wav_pcm16(wav_path, pcm, sample_rate=sample_rate)


def save_segments(call_id: str, segments: list[dict[str, Any]]) -> Path:
    path = catalog_dir(call_id) / "segments.json"
    payload = {
        "call_id": call_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "segments": segments,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_segments(call_id: str) -> list[dict[str, Any]]:
    path = catalog_dir(call_id) / "segments.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("segments") or [])
    except Exception:
        logger.exception("failed reading segments for %s", call_id)
        return []


def save_manifest(call_id: str, manifest: dict[str, Any]) -> Path:
    path = catalog_dir(call_id) / "manifest.json"
    manifest = {
        **manifest,
        "call_id": call_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_manifest(call_id: str) -> dict[str, Any]:
    path = catalog_dir(call_id) / "manifest.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_f32(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros(0, dtype=np.float32)
    raw = path.read_bytes()
    if len(raw) % 2:
        raw = raw[:-1]
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32)


def repair_truncated_mix(call_id: str) -> bool:
    """Rebuild mixed.pcm/wav from the legs when the mix was cut short.

    Live decode used to block the mix reader, so mixed.wav stopped while the
    caller and agent files still held the rest of the call.
    """
    base = catalog_dir(call_id)
    caller_path = base / "caller.pcm"
    agent_path = base / "agent.pcm"
    if not caller_path.exists() or not agent_path.exists():
        return False
    caller = _read_f32(caller_path)
    agent = _read_f32(agent_path)
    leg_samples = max(int(caller.size), int(agent.size))
    if leg_samples < 16_000:
        return False
    mixed_path = base / "mixed.pcm"
    mixed_samples = int(_read_f32(mixed_path).size) if mixed_path.exists() else 0
    if mixed_samples + 16_000 * 2 >= leg_samples:
        return False
    n = leg_samples
    mix = np.zeros(n, dtype=np.float32)
    if caller.size:
        mix[: caller.size] += caller
    if agent.size:
        mix[: agent.size] += agent
    mix *= 0.5
    pcm = np.clip(np.rint(mix), -32768, 32767).astype("<i2").tobytes()
    mixed_path.write_bytes(pcm)
    pcm_file_to_wav(mixed_path, base / "mixed.wav")
    logger.info(
        "rebuilt truncated mix for %s (%.1fs -> %.1fs)",
        call_id,
        mixed_samples / 16_000,
        n / 16_000,
    )
    return True


def finalize_call_audio(call_id: str) -> dict[str, str]:
    """Convert raw local PCM captures into WAVs for playback/training."""
    repair_truncated_mix(call_id)
    base = catalog_dir(call_id)
    out: dict[str, str] = {}
    mapping = {
        "mixed.pcm": "mixed.wav",
        "caller.pcm": "caller.wav",
        "agent.pcm": "agent.wav",
    }
    for pcm_name, wav_name in mapping.items():
        wav = pcm_file_to_wav(base / pcm_name, base / wav_name)
        if wav is not None:
            try:
                out[wav_name.replace(".wav", "")] = str(wav.relative_to(ROOT))
            except ValueError:
                out[wav_name.replace(".wav", "")] = str(wav)
    manifest = load_manifest(call_id)
    manifest["audio"] = out
    save_manifest(call_id, manifest)
    return out


def list_catalog_calls(limit: int = 100) -> list[dict[str, Any]]:
    if not CATALOG_ROOT.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(CATALOG_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_dir():
            continue
        man = load_manifest(path.name)
        segs = load_segments(path.name)
        rows.append(
            {
                "call_id": path.name,
                "manifest": man,
                "segments_count": len(segs),
                "has_audio": bool((man.get("audio") or {})),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def audio_path(call_id: str, kind: str = "mixed") -> Optional[Path]:
    path = catalog_dir(call_id) / f"{kind}.wav"
    return path if path.exists() else None
