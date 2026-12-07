"""Local voice catalog for PBX calls (audio stays here, not on the PBX)."""

from __future__ import annotations

import json
import logging
import re
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from server.config import ROOT

logger = logging.getLogger(__name__)

CATALOG_ROOT = ROOT / "data" / "voice_catalog"


def extension_from_channel(channel: str) -> str:
    """Extract extension-like id from SIP/100-0000001 → 100."""
    if not channel:
        return ""
    head = str(channel).split("-", 1)[0]
    if "/" in head:
        return head.split("/", 1)[1]
    return head


def bridge_identity_tokens(man: dict[str, Any] | None) -> set[str]:
    """Phones + internal extensions that identify a bridge participant."""
    man = man or {}
    raw = {
        str(man.get("caller") or "").strip(),
        str(man.get("connected_line") or "").strip(),
        str(man.get("source_phone") or "").strip(),
        extension_from_channel(str(man.get("channel") or "")),
    }
    tokens: set[str] = set()
    for value in raw:
        if not value:
            continue
        digits = re.sub(r"\D+", "", value)
        if len(digits) >= 7:
            tokens.add(digits)
        # Internal PBX extensions (200↔209) are short but still bridge keys.
        if digits.isdigit() and 2 <= len(digits) <= 5:
            tokens.add(digits)
        elif value.isdigit() and 2 <= len(value) <= 5:
            tokens.add(value)
    return tokens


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


def read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    """Return mono float32 samples in int16 scale, and the sample rate."""
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate() or 16_000
        channels = handle.getnchannels() or 1
        raw = handle.readframes(handle.getnframes())
    if not raw:
        return np.zeros(0, dtype=np.float32), rate
    width = 2
    if len(raw) % (width * channels):
        raw = raw[: len(raw) - (len(raw) % (width * channels))]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def align_to_reference(
    samples: np.ndarray, *, offset_s: float, sample_rate: int = 16_000
) -> np.ndarray:
    """Place `samples` on a reference timeline.

    `offset_s` is added to this file's own timestamps. A negative offset
    drops the audio from before the reference started.
    """
    if samples.size == 0:
        return samples
    shift = int(round(offset_s * sample_rate))
    if shift > 0:
        return np.concatenate([np.zeros(shift, dtype=np.float32), samples])
    if shift < 0:
        drop = min(-shift, samples.size)
        return samples[drop:]
    return samples


def best_lag_correlation(
    left: np.ndarray,
    right: np.ndarray,
    *,
    sample_rate: int = 16_000,
    max_lag_s: float = 0.5,
    window_s: float = 6.0,
) -> float:
    """Peak correlation of the loudest window of `left` against `right`."""
    if left.size < 100 or right.size < 100:
        return 0.0
    step = max(1, sample_rate // 2000)
    aa = np.asarray(left[::step], dtype=np.float32)
    bb = np.asarray(right[::step], dtype=np.float32)
    rate = sample_rate / step
    max_lag = int(max_lag_s * rate)
    room = min(int(aa.size), int(bb.size)) - 2 * max_lag
    win = min(int(window_s * rate), room)
    if win < int(0.25 * rate):
        return 0.0
    hop = max(1, win // 4)
    best_start = 0
    best_energy = -1.0
    for start in range(0, aa.size - win + 1, hop):
        piece = aa[start : start + win]
        energy = float(np.dot(piece, piece))
        if energy > best_energy:
            best_energy = energy
            best_start = start
    piece = aa[best_start : best_start + win]
    piece = piece - float(piece.mean())
    denom_left = float(np.linalg.norm(piece)) + 1e-9
    lag_step = max(1, int(0.01 * rate))
    best = 0.0
    for lag in range(-max_lag, max_lag + 1, lag_step):
        start = best_start + lag
        if start < 0 or start + win > bb.size:
            continue
        other = bb[start : start + win]
        other = other - float(other.mean())
        corr = float(np.dot(piece, other) / (denom_left * (float(np.linalg.norm(other)) + 1e-9)))
        if corr > best:
            best = corr
    return best


def signals_match(
    left: np.ndarray,
    right: np.ndarray,
    *,
    sample_rate: int = 16_000,
    threshold: float = 0.85,
) -> bool:
    """True when the two files are the same voice, including a small delay."""
    if left.size < sample_rate // 4 or right.size < sample_rate // 4:
        return False
    return best_lag_correlation(left, right, sample_rate=sample_rate) >= threshold


def _parse_started(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def iter_audio_legs(call_id: str) -> list[tuple[str, Path]]:
    legs: list[tuple[str, Path]] = []
    for kind in ("caller", "agent", "mixed"):
        path = audio_path(call_id, kind)
        if path is not None and path.exists() and path.stat().st_size > 1000:
            legs.append((kind, path))
    return legs


def partition_legs(
    call_id: str,
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Split a catalog into distinct signals and delayed copies of those signals.

    A full recording that is the customer file shifted by a few milliseconds
    is an echo, not a second speaker. Mixed that only partly matches a leg is
    still treated as an echo so bridge_partner can attach the real other voice.
    """
    keepers: list[tuple[str, Path]] = []
    echoes: list[tuple[str, Path]] = []
    kept_audio: list[np.ndarray] = []
    kept_kinds: list[str] = []
    for kind, path in iter_audio_legs(call_id):
        samples, rate = read_wav_f32(path)
        echo = False
        for prev in kept_audio:
            corr = best_lag_correlation(prev, samples, sample_rate=rate)
            # Strict match for any leg; softer match when the candidate is mixed.
            if corr >= 0.85 or (kind == "mixed" and corr >= 0.55):
                echo = True
                break
        if echo:
            echoes.append((kind, path))
            continue
        keepers.append((kind, path))
        kept_audio.append(samples)
        kept_kinds.append(kind)
    # Prefer real caller/agent over mixed when both somehow survived.
    if len(keepers) > 1 and any(k == "mixed" for k, _ in keepers):
        real = [(k, p) for k, p in keepers if k != "mixed"]
        mixed = [(k, p) for k, p in keepers if k == "mixed"]
        if real:
            keepers = real
            echoes.extend(mixed)
    return keepers, echoes


def bridge_partner(call_id: str) -> Optional[dict[str, Any]]:
    """The other direction of the same bridge, when this catalog has only one.

    Returns the sibling leg that is not a copy of our audio, with the offset
    that places its timestamps on our timeline.
    """
    keepers, _echoes = partition_legs(call_id)
    if len(keepers) != 1 or not CATALOG_ROOT.exists():
        return None
    started = _parse_started((load_manifest(call_id) or {}).get("started_at"))
    if started is None:
        return None
    primary, rate = read_wav_f32(keepers[0][1])
    if primary.size < rate:
        return None
    best: Optional[dict[str, Any]] = None
    best_key: Optional[tuple[float, float]] = None
    for folder in CATALOG_ROOT.iterdir():
        if not folder.is_dir() or folder.name == call_id:
            continue
        if not (folder / "manifest.json").exists():
            continue
        other_started = _parse_started((load_manifest(folder.name) or {}).get("started_at"))
        if other_started is None:
            continue
        delta = (other_started - started).total_seconds()
        if abs(delta) > 45:
            continue
        for kind, path in iter_audio_legs(folder.name):
            samples, _other_rate = read_wav_f32(path)
            aligned = align_to_reference(samples, offset_s=delta, sample_rate=rate)
            if aligned.size < rate or signals_match(primary, aligned, sample_rate=rate):
                continue
            window = aligned[: min(aligned.size, rate * 30)]
            rms = float(np.sqrt(np.mean(np.square(window))))
            if rms < 40:
                continue
            # The mix of the sibling is still mostly our own voice. Prefer the
            # leg that shares the least audio with us.
            corr = best_lag_correlation(primary, aligned, sample_rate=rate)
            key = (corr, -rms)
            if best_key is None or key < best_key:
                best_key = key
                best = {
                    "call_id": folder.name,
                    "kind": kind,
                    "path": path,
                    "offset_s": delta,
                }
    return best


def bridge_dual_legs(call_id: str) -> Optional[dict[str, Any]]:
    """When this call has only one real signal, use a sibling's caller+agent files.

    Covers mix-only trunk recordings and internal extension legs that captured
    only one side while the peer MixMonitor kept both mono channels.
    """
    keepers, _echoes = partition_legs(call_id)
    if len(keepers) != 1 or not CATALOG_ROOT.exists():
        return None
    man = load_manifest(call_id) or {}
    started = _parse_started(man.get("started_at"))
    if started is None:
        return None
    primary, rate = read_wav_f32(keepers[0][1])
    if primary.size < rate:
        return None
    our_ids = bridge_identity_tokens(man)

    best: Optional[dict[str, Any]] = None
    best_key: Optional[tuple] = None
    for folder in CATALOG_ROOT.iterdir():
        if not folder.is_dir() or folder.name == call_id:
            continue
        if not (folder / "manifest.json").exists():
            continue
        other_man = load_manifest(folder.name) or {}
        other_started = _parse_started(other_man.get("started_at"))
        if other_started is None:
            continue
        delta = (other_started - started).total_seconds()
        if abs(delta) > 45:
            continue
        caller_path = audio_path(folder.name, "caller")
        agent_path = audio_path(folder.name, "agent")
        if caller_path is None or agent_path is None:
            continue
        caller, _ = read_wav_f32(caller_path)
        agent, _ = read_wav_f32(agent_path)
        if signals_match(caller, agent, sample_rate=rate):
            continue
        caller_al = align_to_reference(caller, offset_s=delta, sample_rate=rate)
        agent_al = align_to_reference(agent, offset_s=delta, sample_rate=rate)
        if caller_al.size < rate or agent_al.size < rate:
            continue
        c_rms = float(np.sqrt(np.mean(np.square(caller_al[: min(caller_al.size, rate * 30)]))))
        a_rms = float(np.sqrt(np.mean(np.square(agent_al[: min(agent_al.size, rate * 30)]))))
        if c_rms < 40 or a_rms < 40:
            continue
        other_ids = bridge_identity_tokens(other_man)
        id_hit = 1 if (our_ids and other_ids and our_ids & other_ids) else 0
        # Mix/mono correlation is often weak; phone or extension+time is the key.
        corr = max(
            best_lag_correlation(primary, caller_al, sample_rate=rate),
            best_lag_correlation(primary, agent_al, sample_rate=rate),
        )
        key = (id_hit, corr, -abs(delta), c_rms + a_rms)
        if best_key is None or key > best_key:
            best_key = key
            best = {
                "call_id": folder.name,
                "offset_s": delta,
                "legs": [
                    {"kind": "caller", "path": caller_path},
                    {"kind": "agent", "path": agent_path},
                ],
                "mixed_path": keepers[0][1],
                "local_kind": keepers[0][0],
            }
    # Require an identity match or at least a modest audio link so random
    # overlapping calls are not glued together.
    if best is None or best_key is None:
        return None
    if best_key[0] < 1 and best_key[1] < 0.08:
        return None
    return best


def materialize_bridged_dual_legs(call_id: str, dual: dict[str, Any]) -> dict[str, str]:
    """Copy sibling dual legs onto this call's timeline for playback + ASR."""
    base = catalog_dir(call_id)
    offset = float(dual.get("offset_s") or 0.0)
    audio: dict[str, str] = {}
    for leg in dual.get("legs") or []:
        kind = str(leg.get("kind") or "")
        path = Path(leg.get("path") or "")
        if kind not in {"caller", "agent"} or not path.exists():
            continue
        samples, rate = read_wav_f32(path)
        aligned = align_to_reference(samples, offset_s=offset, sample_rate=rate or 16_000)
        pcm = np.clip(np.rint(aligned), -32768, 32767).astype("<i2").tobytes()
        out = write_wav_pcm16(base / f"{kind}.wav", pcm, sample_rate=rate or 16_000)
        audio[kind] = str(out)
    mixed = audio_path(call_id, "mixed")
    if mixed is not None and mixed.exists():
        audio["mixed"] = str(mixed)
    elif dual.get("mixed_path"):
        mixed_src = Path(dual["mixed_path"])
        if mixed_src.exists():
            audio["mixed"] = str(mixed_src)
    return audio


def assign_speakers_by_energy(
    words: list[dict[str, Any]],
    legs: dict[str, np.ndarray],
    *,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Point each word at the leg that is actually loud at that moment."""
    if not legs:
        return words
    assigned: list[dict[str, Any]] = []
    for word in words:
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        i0 = max(0, int(t0 * sample_rate))
        i1 = max(i0 + 1, int(t1 * sample_rate))
        source = str(word.get("speaker") or "")
        best_leg = source
        best_rms = -1.0
        source_rms = -1.0
        heard = False
        for leg, samples in legs.items():
            if i0 >= samples.size:
                continue
            chunk = samples[i0:min(i1, samples.size)]
            if chunk.size == 0:
                continue
            heard = True
            rms = float(np.sqrt(np.mean(chunk**2)))
            if leg == source:
                source_rms = rms
            if rms > best_rms:
                best_rms = rms
                best_leg = leg
        if not heard:
            continue
        # Keep a word on the leg that recognized it while that leg is speaking.
        # Move it only when this leg is quiet and the other leg is the one talking.
        if source_rms >= 120 or best_rms < max(source_rms, 0.0) * 3:
            best_leg = source or best_leg
        assigned.append({**word, "speaker": best_leg})
    return assigned


def prefer_clearer_overlap(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """When both legs talk over the same instant, keep the clearer word."""
    ordered = sorted(
        words,
        key=lambda word: (float(word.get("t0") or 0.0), str(word.get("speaker") or "")),
    )
    drop: set[int] = set()
    for index, word in enumerate(ordered):
        if index in drop:
            continue
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        if t1 <= t0:
            t1 = t0 + 0.05
        probability = float(word.get("probability") or 0.0)
        for other_index in range(index + 1, len(ordered)):
            if other_index in drop:
                continue
            other = ordered[other_index]
            other_t0 = float(other.get("t0") or 0.0)
            if other_t0 >= t1:
                break
            if other.get("speaker") == word.get("speaker"):
                continue
            other_t1 = float(other.get("t1") or other_t0)
            if min(t1, other_t1) - max(t0, other_t0) <= 0.02:
                continue
            other_probability = float(other.get("probability") or 0.0)
            if other_probability > probability:
                drop.add(index)
                break
            drop.add(other_index)
    return [word for index, word in enumerate(ordered) if index not in drop]


def collapse_stutter_text(text: str) -> str:
    """Drop exact adjacent duplicate tokens and a repeated trailing fragment."""
    raw = (text or "").strip()
    if not raw:
        return ""
    tokens = raw.split()
    kept: list[str] = []
    for token in tokens:
        bare = token.strip(".,?!;:\"'()[]")
        prev_bare = kept[-1].strip(".,?!;:\"'()[]") if kept else ""
        if kept and bare and bare == prev_bare:
            continue
        kept.append(token)
    # Trailing fragment that repeats the end of the previous phrase:
    # "מה נשמע? נשמע?" → "מה נשמע?"
    if len(kept) >= 2:
        last = kept[-1].strip(".,?!;:\"'()[]")
        prev = kept[-2].strip(".,?!;:\"'()[]")
        if last and (prev.endswith(last) or last == prev):
            kept.pop()
    collapsed: list[str] = []
    i = 0
    while i < len(kept):
        # Two-token stutter: "ניסיתי לחזור ניסיתי לחזור"
        if i + 3 < len(kept):
            a = kept[i].strip(".,?!;:\"'()[]")
            b = kept[i + 1].strip(".,?!;:\"'()[]")
            c = kept[i + 2].strip(".,?!;:\"'()[]")
            d = kept[i + 3].strip(".,?!;:\"'()[]")
            if a and a == c and b == d:
                collapsed.append(kept[i])
                collapsed.append(kept[i + 1])
                i += 4
                continue
        collapsed.append(kept[i])
        i += 1
    return " ".join(collapsed).strip()


def group_words_into_turns(
    words: list[dict[str, Any]], *, gap_s: float = 1.0
) -> list[dict[str, Any]]:
    """Start a new turn when the speaker changes or the pause is long."""
    ordered = sorted(words, key=lambda word: (float(word.get("t0") or 0.0), str(word.get("speaker") or "")))
    turns: list[dict[str, Any]] = []
    for word in ordered:
        text = (word.get("text") or "").strip()
        if not text:
            continue
        speaker = str(word.get("speaker") or "mixed")
        if speaker == "mixed":
            # Dual-leg output should only use caller/agent labels.
            speaker = str(word.get("source_speaker") or "agent")
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        if (
            turns
            and turns[-1]["speaker"] == speaker
            and t0 - float(turns[-1]["t1"]) <= gap_s
        ):
            turns[-1]["text"] = collapse_stutter_text(
                f"{turns[-1]['text']} {text}"
            )
            turns[-1]["t1"] = max(float(turns[-1]["t1"]), t1)
            continue
        turns.append(
            {
                "speaker": speaker,
                "text": collapse_stutter_text(text),
                "t0": t0,
                "t1": t1,
            }
        )
    return turns
