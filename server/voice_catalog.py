"""Local voice catalog for PBX calls (audio stays here, not on the PBX)."""

from __future__ import annotations

import json
import logging
import re
import threading
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from server.config import ROOT

logger = logging.getLogger(__name__)

# Local staging root for live PCM capture (may differ from archived storage).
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


def manifest_linkedid(man: dict[str, Any] | None) -> str:
    man = man or {}
    return str(man.get("linkedid") or man.get("Linkedid") or "").strip()


def bridge_catalogs_related(
    our_man: dict[str, Any] | None,
    other_man: dict[str, Any] | None,
) -> bool:
    """True only with Linkedid equality or shared phone/extension identity.

    Time proximity alone is never enough — that glued unrelated concurrent
    desk calls when one MixMonitor leg was empty.
    """
    our_lid = manifest_linkedid(our_man)
    other_lid = manifest_linkedid(other_man)
    if our_lid and other_lid and our_lid == other_lid:
        return True
    our_ids = bridge_identity_tokens(our_man)
    other_ids = bridge_identity_tokens(other_man)
    return bool(our_ids and other_ids and (our_ids & other_ids))


def missing_side_leg(call_id: str, kind: str = "caller") -> bool:
    """True when a MixMonitor side file never received meaningful audio."""
    if kind not in {"caller", "agent", "mixed"}:
        return True
    base = catalog_dir(call_id)
    pcm = base / f"{kind}.pcm"
    wav = audio_path(call_id, kind)
    pcm_empty = (not pcm.exists()) or pcm.stat().st_size < 1000
    wav_empty = wav is None or (not wav.exists()) or wav.stat().st_size < 1000
    return pcm_empty and wav_empty


def empty_recorded_side_leg(call_id: str, kind: str = "caller") -> bool:
    """True when MixMonitor created a side PCM that stayed empty/tiny.

    Distinct from a mix-only catalog that never had a caller file at all —
    those may still dual-bridge via Linkedid/identity.
    """
    if kind not in {"caller", "agent", "mixed"}:
        return False
    pcm = catalog_dir(call_id) / f"{kind}.pcm"
    if not pcm.exists():
        return False
    return pcm.stat().st_size < 1000


def catalog_dir(call_id: str) -> Path:
    """Resolved call folder (archived storage_path or local staging)."""
    from server.storage import resolve_call_dir

    return resolve_call_dir(call_id, create=True)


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


_SEGMENTS_LOCK = threading.RLock()


def save_segments(call_id: str, segments: list[dict[str, Any]]) -> Path:
    path = catalog_dir(call_id) / "segments.json"
    payload = {
        "call_id": call_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "segments": segments,
    }
    with _SEGMENTS_LOCK:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_segments_if_unchanged(
    call_id: str, expected: list[dict[str, Any]], segments: list[dict[str, Any]]
) -> bool:
    """Save only when nobody wrote this call's segments since ``expected`` was read."""
    with _SEGMENTS_LOCK:
        if load_segments(call_id) != expected:
            return False
        save_segments(call_id, segments)
        return True


def load_segments(call_id: str) -> list[dict[str, Any]]:
    from server.storage import resolve_call_dir

    path = resolve_call_dir(call_id, create=False) / "segments.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("segments") or [])
    except Exception:
        logger.exception("failed reading segments for %s", call_id)
        return []


# A review turn stays short enough to hear and correct. Longer speech is
# cut on sentence, clause, then word boundaries, with time shared by length.
LONG_SEGMENT_SECONDS = 8.0
LONG_SEGMENT_CHARS = 140


def split_long_segments(segments: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Split long transcript segments so each piece can be played and corrected."""
    out: list[dict[str, Any]] = []
    for seg in segments or []:
        out.extend(split_long_segment(seg))
    return out


def without_reviewed_loose(segments: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """A turn saved from the editor has been reviewed, so it keeps no spelling suggestions."""
    out: list[dict[str, Any]] = []
    for seg in segments or []:
        if str(seg.get("source") or "") == "correction" and seg.get("loose"):
            copied = {key: value for key, value in seg.items() if key != "loose"}
            out.append(copied)
        else:
            out.append(seg)
    return out


def ensure_split_segments(call_id: str) -> list[dict[str, Any]]:
    """Persist a split when a saved call still has a long segment."""
    segments = load_segments(call_id)
    split = cover_segment_windows(split_long_segments(segments))
    if _segment_split_key(split) != _segment_split_key(segments):
        save_segments(call_id, split)
    return without_reviewed_loose(split)


def _assign_words_to_chunks(
    chunks: list[str], words: list[dict[str, Any]]
) -> list[list[dict[str, Any]]] | None:
    """Give each chunk the next matching words, in order. None if the match is too weak."""
    from server.sentence_scores import alignment_key, compact_asr_words, keys_match

    remaining = compact_asr_words(words)
    if not remaining:
        return None
    assigned: list[list[dict[str, Any]]] = []
    matched_keys = 0
    wanted_keys = 0
    for chunk in chunks:
        keys = [alignment_key(token) for token in chunk.split() if alignment_key(token)]
        wanted_keys += len(keys)
        taken: list[dict[str, Any]] = []
        unused = list(remaining)
        for key in keys:
            found = None
            for index, word in enumerate(unused):
                if keys_match(str(word.get("text") or ""), key):
                    found = index
                    break
            if found is None:
                continue
            taken.append(unused.pop(found))
            matched_keys += 1
        assigned.append(taken)
        remaining = unused
    if wanted_keys == 0 or matched_keys < max(1, int(wanted_keys * 0.6)):
        return None
    if remaining and assigned:
        assigned[-1].extend(remaining)
    return assigned


def _chunk_word_bounds(words: list[dict[str, Any]]) -> tuple[float, float] | None:
    timed = [word for word in words if word.get("t0") is not None]
    if not timed:
        return None
    start = min(float(word.get("t0") or 0.0) for word in timed)
    end = max(float(word.get("t1") or word.get("t0") or 0.0) for word in timed)
    if end < start:
        end = start
    return start, end


def _split_cuts(
    chunks: list[str],
    *,
    t0: float,
    t1: float,
    assigned: list[list[dict[str, Any]]] | None,
) -> list[float]:
    """Cut times for each chunk. Word times win; character share is the fallback."""
    duration = max(0.0, t1 - t0)
    weights = [max(len(chunk), 1) for chunk in chunks]
    total = sum(weights) or 1
    cuts = [t0]
    consumed = 0
    for index in range(len(chunks) - 1):
        consumed += weights[index]
        remain = len(chunks) - index - 1
        char_end = t0 + duration * (consumed / total)
        end = char_end
        if assigned is not None:
            left = _chunk_word_bounds(assigned[index])
            right = _chunk_word_bounds(assigned[index + 1])
            if left and right:
                left_end = left[1]
                right_start = right[0]
                if right_start >= left_end:
                    end = (left_end + right_start) / 2.0
                else:
                    end = left_end
            elif left:
                end = left[1]
            elif right:
                end = right[0]
        end = min(max(end, cuts[-1] + 0.15), t1 - 0.15 * remain)
        cuts.append(end)
    cuts.append(t1)
    return cuts


def split_long_segment(seg: dict[str, Any]) -> list[dict[str, Any]]:
    text = " ".join(str(seg.get("text") or "").split())
    t0 = float(seg.get("t0") or 0.0)
    t1 = float(seg.get("t1") or t0)
    if t1 < t0:
        t1 = t0
    duration = t1 - t0
    if not text or (duration <= LONG_SEGMENT_SECONDS and len(text) <= LONG_SEGMENT_CHARS):
        return [seg]
    chunks = _review_chunks(text, duration)
    if len(chunks) < 2:
        return [seg]
    assigned = _assign_words_to_chunks(chunks, list(seg.get("asr_words") or []))
    cuts = _split_cuts(chunks, t0=t0, t1=t1, assigned=assigned)
    pieces: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        piece = dict(seg)
        piece["text"] = chunk
        piece["t0"] = round(cuts[index], 2)
        piece["t1"] = round(max(cuts[index + 1], cuts[index] + 0.05), 2)
        if assigned is not None:
            piece["asr_words"] = assigned[index]
        marks = _loose_for_chunk(seg.get("loose"), chunk)
        if marks:
            piece["loose"] = marks
        else:
            piece.pop("loose", None)
        from server.sentence_scores import refresh_segment_asr

        piece = refresh_segment_asr(piece)
        if piece.get("consistency") is not None and marks:
            piece["consistency"] = min(float(piece.get("consistency") or 1.0), 0.48)
        pieces.append(piece)
    if pieces:
        pieces[-1]["t1"] = round(t1, 2)
        from server.sentence_scores import refresh_segment_asr

        pieces[-1] = refresh_segment_asr(pieces[-1])
    # A clause can be short in characters and still run past the review window,
    # because the first cut shares time by length of the parent sentence.
    refined: list[dict[str, Any]] = []
    for piece in pieces:
        piece_text = " ".join(str(piece.get("text") or "").split())
        piece_dur = float(piece.get("t1") or 0.0) - float(piece.get("t0") or 0.0)
        if piece_text != text and (
            piece_dur > LONG_SEGMENT_SECONDS or len(piece_text) > LONG_SEGMENT_CHARS
        ):
            refined.extend(split_long_segment(piece))
        else:
            refined.append(piece)
    return refined


def cover_segment_windows(segments: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Extend an uncorrected clip so it contains the words written on that sentence."""
    from server.sentence_scores import refresh_segment_asr, slice_asr_words

    out = [dict(seg) for seg in segments or []]

    def next_same_speaker(index: int) -> dict[str, Any] | None:
        speaker = str(out[index].get("speaker") or "")
        for later in out[index + 1 :]:
            if str(later.get("speaker") or "") == speaker:
                return later
        return None

    def window_words(seg: dict[str, Any]) -> list[dict[str, Any]]:
        t0 = float(seg.get("t0") or 0.0)
        t1 = float(seg.get("t1") or t0)
        matched = slice_asr_words(
            seg.get("asr_words"),
            t0=t0,
            t1=t1,
            text=str(seg.get("text") or ""),
        )
        from server.sentence_scores import _word_near_window

        return [
            word
            for word in matched
            if _word_near_window(word, t0, t1, slack=1.8)
        ]

    for index, seg in enumerate(out):
        if str(seg.get("source") or "") == "correction":
            continue
        t0 = float(seg.get("t0") or 0.0)
        t1 = float(seg.get("t1") or t0)
        bounds = _chunk_word_bounds(window_words(seg))
        if not bounds:
            continue
        word_t1 = bounds[1]
        nxt = next_same_speaker(index)
        if nxt is not None:
            next_bounds = _chunk_word_bounds(window_words(nxt))
            # A stretched last word must not swallow the next sentence.
            if next_bounds and next_bounds[0] >= t1 - 0.05:
                word_t1 = min(word_t1, next_bounds[0])
        # Only grow the end. Pulling the start backward follows a repeated
        # word that belongs to the previous sentence.
        if word_t1 > t1 + 0.05:
            seg["t1"] = round(word_t1, 2)
    for index, seg in enumerate(out):
        nxt = next_same_speaker(index)
        if nxt is None or str(nxt.get("source") or "") == "correction":
            continue
        end = float(seg.get("t1") or 0.0)
        next_start = float(nxt.get("t0") or 0.0)
        if end <= next_start + 0.01:
            continue
        next_bounds = _chunk_word_bounds(window_words(nxt))
        limit = next_bounds[0] if next_bounds else end
        next_end = float(nxt.get("t1") or next_start)
        nxt["t0"] = round(min(max(next_start, min(end, limit)), next_end - 0.05), 2)
    refreshed: list[dict[str, Any]] = []
    for seg in out:
        if str(seg.get("source") or "") == "correction":
            refreshed.append(seg)
            continue
        refreshed.append(refresh_segment_asr(seg))
    return refreshed


def _segment_split_key(segments: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (
            str(seg.get("speaker") or ""),
            str(seg.get("text") or ""),
            round(float(seg.get("t0") or 0.0), 2),
            round(float(seg.get("t1") or 0.0), 2),
        )
        for seg in segments
    ]


def _review_chunks(text: str, duration: float) -> list[str]:
    chunks: list[str] = []
    for sentence in _split_keep(text, r"(?<=[.!?])\s+"):
        if not _chunk_too_long(sentence, text, duration):
            chunks.append(sentence)
            continue
        clauses = _split_keep(sentence, r"(?<=[,،;:])\s+")
        for clause in clauses:
            if _chunk_too_long(clause, text, duration):
                chunks.extend(_word_chunks(clause, text, duration))
            else:
                chunks.append(clause)
    return chunks or [text]


def _split_keep(text: str, pattern: str) -> list[str]:
    return [part.strip() for part in re.split(pattern, text) if part and part.strip()]


def _chunk_too_long(chunk: str, full: str, duration: float) -> bool:
    share = duration * (len(chunk) / max(len(full), 1))
    return share > LONG_SEGMENT_SECONDS or len(chunk) > LONG_SEGMENT_CHARS


def _word_chunks(text: str, full: str, duration: float) -> list[str]:
    words = text.split()
    if len(words) < 2:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join([*current, word])
        if current and _chunk_too_long(trial, full, duration):
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _loose_for_chunk(loose: Any, chunk: str) -> list[Any]:
    if not isinstance(loose, list):
        return []
    kept: list[Any] = []
    for mark in loose:
        token = mark if isinstance(mark, str) else str((mark or {}).get("text") or "")
        token = token.strip()
        if token and token in chunk:
            kept.append(mark)
    return kept


def save_manifest(call_id: str, manifest: dict[str, Any]) -> Path:
    path = catalog_dir(call_id) / "manifest.json"
    manifest = {
        **manifest,
        "call_id": call_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def duplicate_keeper(call_id: str) -> str:
    """The call id this catalog was collapsed into, without creating a folder."""
    from server.storage import resolve_call_dir

    path = resolve_call_dir(call_id, create=False) / "manifest.json"
    if not path.exists():
        # Legacy staging lookup without creating a new archive folder.
        legacy = CATALOG_ROOT / "".join(
            ch if ch.isalnum() or ch in "._-" else "-" for ch in call_id
        )
        path = legacy / "manifest.json"
    if not path.exists():
        return ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str(data.get("duplicate_of") or "").strip()


def load_manifest(call_id: str) -> dict[str, Any]:
    from server.storage import resolve_call_dir

    path = resolve_call_dir(call_id, create=False) / "manifest.json"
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
    from server.storage import get_call_storage_path, resolve_call_dir

    folders: dict[str, Path] = {}
    if CATALOG_ROOT.exists():
        for path in CATALOG_ROOT.iterdir():
            if path.is_dir():
                folders[path.name] = path
    try:
        from server.db import connect

        with connect() as conn:
            rows_db = conn.execute(
                "SELECT id, storage_path FROM calls WHERE storage_path != ''"
            ).fetchall()
        for row in rows_db:
            cid = str(row["id"])
            stored = Path(str(row["storage_path"] or ""))
            if stored.is_dir():
                folders[cid] = stored
    except Exception:
        logger.debug("list_catalog_calls storage scan failed", exc_info=True)

    ranked = sorted(
        folders.items(),
        key=lambda item: item[1].stat().st_mtime if item[1].exists() else 0,
        reverse=True,
    )
    rows: list[dict[str, Any]] = []
    for call_id, folder in ranked:
        man = load_manifest(call_id)
        if man.get("duplicate_of"):
            continue
        segs = load_segments(call_id)
        rows.append(
            {
                "call_id": call_id,
                "manifest": man,
                "segments_count": len(segs),
                "has_audio": bool((man.get("audio") or {})),
                "storage_path": get_call_storage_path(call_id)
                or str(resolve_call_dir(call_id, create=False)),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def audio_path(call_id: str, kind: str = "mixed") -> Optional[Path]:
    from server.storage import resolve_call_dir

    path = resolve_call_dir(call_id, create=False) / f"{kind}.wav"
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
    # A near-silent track has no voice to match. Its loudest window is noise,
    # and that noise can score as a false echo of the real recording.
    window_rms = float(np.sqrt(float(np.dot(piece, piece)) / piece.size))
    if window_rms < 120.0:
        return 0.0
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


def _signal_rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    values = np.asarray(samples, dtype=np.float64)
    return float(np.sqrt(float(np.dot(values, values)) / values.size))


def leg_carries_conversation(leg: np.ndarray, mixed: np.ndarray) -> bool:
    """True when this mono file holds audible speech from the call.

    A MixMonitor side that stayed near silence is not a speaker track. The
    mixed file is the recording to transcribe in that case.
    """
    mix_level = _signal_rms(mixed)
    leg_level = _signal_rms(leg)
    if mix_level < 80.0:
        return leg_level >= 80.0
    if leg_level >= _LEG_USEFUL_RMS_RATIO * mix_level:
        return True
    return mix_residual_ratio(leg, mixed) < _MIX_COPY_RESIDUAL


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


# A file is the mix itself when subtracting it leaves little of the mix.
# A real MixMonitor side is only one voice inside the mix, so the residual
# stays high even though that voice's loudest moment matches the mix.
_MIX_COPY_RESIDUAL = 0.45
# A mono file quieter than this fraction of the mix is not the conversation.
_LEG_USEFUL_RMS_RATIO = 0.12


def mix_residual_ratio(
    leg: np.ndarray,
    mixed: np.ndarray,
    *,
    sample_rate: int = 16_000,
    max_lag_s: float = 0.05,
) -> float:
    """Energy left in the mix after subtracting this file, 0–1.

    Near 0: this file is the mix (a copy). Near 1: it is a different signal,
    or only one of the voices the mix contains.
    """
    n = min(int(leg.size), int(mixed.size))
    if n < sample_rate // 4:
        return 1.0
    step = max(1, int(sample_rate) // 2000)
    left = np.asarray(leg[:n:step], dtype=np.float64)
    right = np.asarray(mixed[:n:step], dtype=np.float64)
    rate = sample_rate / step
    max_lag = max(1, int(max_lag_s * rate))
    best = 1.0
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            piece = left[lag:]
            other = right[: right.size - lag]
        elif lag < 0:
            piece = left[: left.size + lag]
            other = right[-lag:]
        else:
            piece = left
            other = right
        count = min(piece.size, other.size)
        if count < 50:
            continue
        x = piece[:count]
        y = other[:count]
        energy = float(np.dot(y, y))
        if energy < 1e-6:
            continue
        scale = float(np.dot(x, y) / (float(np.dot(x, x)) + 1e-9))
        resid = y - scale * x
        ratio = float(np.sqrt(float(np.dot(resid, resid)) / energy))
        if ratio < best:
            best = ratio
    return best


def leg_omits_other_voice(
    leg: np.ndarray,
    other: np.ndarray,
    mixed: np.ndarray,
    *,
    sample_rate: int = 16_000,
) -> bool:
    """True when `other` is speaking in the mix and this file is silent there.

    A pasted copy of the mix contains that other voice. A real MixMonitor
    side does not. The loud customer can still leave a residual under
    `_MIX_COPY_RESIDUAL`, because the quieter person is only a fraction of
    the mix energy. Silence during the other person's turns is what shows
    the file is one side, not the mix.
    """
    n = min(int(leg.size), int(other.size), int(mixed.size))
    step = max(1, int(0.4 * sample_rate))
    if n < step * 4:
        return False
    leg64 = np.asarray(leg[:n], dtype=np.float64)
    other64 = np.asarray(other[:n], dtype=np.float64)
    mix64 = np.asarray(mixed[:n], dtype=np.float64)
    hits = 0
    for index in range(0, n - step, step):
        leg_rms = float(np.sqrt(np.mean(np.square(leg64[index : index + step]))))
        other_rms = float(np.sqrt(np.mean(np.square(other64[index : index + step]))))
        mix_rms = float(np.sqrt(np.mean(np.square(mix64[index : index + step]))))
        if other_rms >= 400.0 and leg_rms < 40.0 and mix_rms >= 250.0:
            hits += 1
            if hits >= 3:
                return True
    return False


def _parse_started(value: Any) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def bridge_identity_score(man: dict[str, Any] | None) -> int:
    """Prefer the leg that knows both extensions and a real Asterisk uniqueid."""
    man = man or {}
    score = 0
    if str(man.get("caller") or "").strip():
        score += 2
    if str(man.get("connected_line") or "").strip():
        score += 2
    uniqueid = str(man.get("uniqueid") or "")
    if "." in uniqueid and uniqueid[:1].isdigit():
        score += 1
    return score


def _internal_desk_token(value: str) -> str:
    digits = re.sub(r"\D+", "", value or "")
    if digits.isdigit() and 2 <= len(digits) <= 5:
        return digits
    return ""


def find_same_mix(call_id: str, *, window_s: float = 3.0) -> Optional[str]:
    """Another catalog whose mixed file is this same conversation.

    Falls back to matching desk extensions in the same time window when one
    leg's WAV is not ready yet (common hangup race between the two MixMonitors).
    """
    man = load_manifest(call_id)
    started = _parse_started(man.get("started_at"))
    if started is None or not CATALOG_ROOT.exists():
        return None
    path = audio_path(call_id, "mixed")
    primary = None
    rate = 16_000
    if path is not None:
        primary, rate = read_wav_f32(path)
        if primary.size < rate // 4:
            primary = None
    our_ids = bridge_identity_tokens(man)
    our_channel_ext = _internal_desk_token(
        extension_from_channel(str(man.get("channel") or ""))
    )
    best: Optional[str] = None
    best_score = -1
    for folder in CATALOG_ROOT.iterdir():
        if not folder.is_dir() or folder.name == call_id:
            continue
        if not (folder / "manifest.json").exists():
            continue
        other = load_manifest(folder.name)
        if other.get("duplicate_of"):
            continue
        other_started = _parse_started(other.get("started_at"))
        if other_started is None:
            continue
        if abs((other_started - started).total_seconds()) > window_s:
            continue
        matched = False
        other_path = audio_path(folder.name, "mixed")
        if primary is not None and other_path is not None:
            samples, _other_rate = read_wav_f32(other_path)
            if signals_match(primary, samples, sample_rate=rate):
                matched = True
        if not matched:
            # Metadata fallback only with Linkedid or shared identity proof —
            # never "same desk, nearby time" alone (glues concurrent external calls).
            other_channel_ext = _internal_desk_token(
                extension_from_channel(str(other.get("channel") or ""))
            )
            if our_channel_ext and other_channel_ext and our_channel_ext == other_channel_ext:
                matched = False
            elif bridge_catalogs_related(man, other):
                matched = True
        if not matched:
            continue
        score = bridge_identity_score(other)
        if best is None or score > best_score:
            best = folder.name
            best_score = score
    return best


def collapse_saved_bridge(call_id: str) -> Optional[dict[str, str]]:
    """Keep one catalog when both extensions recorded the same internal call.

    Returns {"keep", "drop"} or None when this recording is the only copy.
    The dropped catalog stays on disk and is marked duplicate_of the keeper.
    """
    man = load_manifest(call_id)
    marked = str(man.get("duplicate_of") or "").strip()
    if marked:
        return {"keep": marked, "drop": call_id}
    other = find_same_mix(call_id)
    if not other:
        return None
    ours = bridge_identity_score(man)
    theirs = bridge_identity_score(load_manifest(other))
    our_started = _parse_started(man.get("started_at"))
    their_started = _parse_started((load_manifest(other) or {}).get("started_at"))
    keep_us = ours > theirs or (
        ours == theirs
        and (our_started or datetime.max) <= (their_started or datetime.max)
    )
    keep, drop = (call_id, other) if keep_us else (other, call_id)
    dropped = load_manifest(drop)
    dropped["duplicate_of"] = keep
    save_manifest(drop, dropped)
    logger.info("internal bridge %s is the same call as %s", drop, keep)
    return {"keep": keep, "drop": drop}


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
    # Prefer a mono leg over mixed only when that leg actually has the call.
    # A near-silent receive/transmit file must not replace the recording.
    if len(keepers) > 1 and any(k == "mixed" for k, _ in keepers):
        real = [(k, p) for k, p in keepers if k != "mixed"]
        mixed_keepers = [(k, p) for k, p in keepers if k == "mixed"]
        if real and mixed_keepers:
            mixed_audio, _mixed_rate = read_wav_f32(mixed_keepers[0][1])
            useful: list[tuple[str, Path]] = []
            quiet: list[tuple[str, Path]] = []
            for kind, path in real:
                samples, _rate = read_wav_f32(path)
                if leg_carries_conversation(samples, mixed_audio):
                    useful.append((kind, path))
                else:
                    quiet.append((kind, path))
            if useful:
                keepers = useful
                echoes.extend(mixed_keepers)
                echoes.extend(quiet)
            else:
                keepers = mixed_keepers
                echoes.extend(real)
                logger.info(
                    "partition_legs %s: mono legs are silent; using mixed",
                    call_id,
                )

    # MixMonitor sometimes writes the full mix into caller or agent. That fake
    # "mono" is nearly identical to mixed and breaks turn splitting. Demote it
    # and keep mixed as the other speaker channel when one clean mono remains.
    mixed_path = audio_path(call_id, "mixed")
    if mixed_path is not None and mixed_path.exists() and keepers:
        mixed_samples, mixed_rate = read_wav_f32(mixed_path)
        clean: list[tuple[str, Path]] = []
        demoted: list[tuple[str, Path]] = []
        mono_audio: dict[str, np.ndarray] = {}
        prepared: list[tuple[str, Path, np.ndarray]] = []
        for kind, path in keepers:
            if kind == "mixed":
                prepared.append((kind, path, np.zeros(0, dtype=np.float32)))
                continue
            samples, _rate = read_wav_f32(path)
            mono_audio[kind] = samples
            prepared.append((kind, path, samples))
        for kind, path, samples in prepared:
            if kind == "mixed":
                clean.append((kind, path))
                continue
            # A loud window of a real side correlates ~1 with the mix, because
            # the mix contains that voice. That is not a copy. Demote only when
            # subtracting the file leaves the mix almost silent. A dominant
            # real side also leaves a low residual; keep it when it goes
            # silent while the other side is the one in the mix.
            residual = mix_residual_ratio(
                samples, mixed_samples, sample_rate=mixed_rate
            )
            omits_other = any(
                leg_omits_other_voice(
                    samples, other, mixed_samples, sample_rate=mixed_rate
                )
                for name, other in mono_audio.items()
                if name != kind and other.size
            )
            if residual < _MIX_COPY_RESIDUAL and not omits_other:
                demoted.append((kind, path))
            else:
                clean.append((kind, path))
        if demoted and clean and not any(k == "mixed" for k, _ in clean):
            # One real mono + the mix (standing in for the missing other side).
            other = "caller" if clean[0][0] == "agent" else "agent"
            keepers = [*clean, (other, mixed_path)]
            echoes.extend(demoted)
            logger.info(
                "partition_legs %s: demoted near-mix %s; dual=%s",
                call_id,
                ",".join(k for k, _ in demoted),
                ",".join(k for k, _ in keepers),
            )
        elif demoted and not clean:
            keepers = [("mixed", mixed_path)]
            echoes.extend(demoted)
            logger.info(
                "partition_legs %s: only near-mix legs; using mixed alone",
                call_id,
            )
    return keepers, echoes


def bridge_partner(call_id: str) -> Optional[dict[str, Any]]:
    """The other direction of the same bridge, when this catalog has only one.

    Returns the sibling leg that is not a copy of our audio, with the offset
    that places its timestamps on our timeline.

    Requires Linkedid equality or shared phone/extension identity. Never picks
    the "most dissimilar" overlapping call — that mixed concurrent desk calls.
    """
    keepers, _echoes = partition_legs(call_id)
    if len(keepers) != 1 or not CATALOG_ROOT.exists():
        return None
    man = load_manifest(call_id) or {}
    # MixMonitor wrote a zero-byte caller.pcm — never hunt foreign catalogs.
    if man.get("missing_caller_leg") or empty_recorded_side_leg(call_id, "caller"):
        return None
    started = _parse_started(man.get("started_at"))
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
        other_man = load_manifest(folder.name) or {}
        if not bridge_catalogs_related(man, other_man):
            continue
        other_started = _parse_started(other_man.get("started_at"))
        if other_started is None:
            continue
        delta = (other_started - started).total_seconds()
        if abs(delta) > 45:
            continue
        for kind, path in iter_audio_legs(folder.name):
            # A sibling mix still contains both people. It is not the other voice.
            if kind == "mixed":
                continue
            samples, _other_rate = read_wav_f32(path)
            aligned = align_to_reference(samples, offset_s=delta, sample_rate=rate)
            if aligned.size < rate or signals_match(primary, aligned, sample_rate=rate):
                continue
            window = aligned[: min(aligned.size, rate * 30)]
            rms = float(np.sqrt(np.mean(np.square(window))))
            if rms < 40:
                continue
            # Among proven siblings, prefer the leg that is not our own voice.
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
    best: Optional[dict[str, Any]] = None
    best_key: Optional[tuple] = None
    for folder in CATALOG_ROOT.iterdir():
        if not folder.is_dir() or folder.name == call_id:
            continue
        if not (folder / "manifest.json").exists():
            continue
        other_man = load_manifest(folder.name) or {}
        if not bridge_catalogs_related(man, other_man):
            continue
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
        lid_hit = 1 if (
            manifest_linkedid(man)
            and manifest_linkedid(man) == manifest_linkedid(other_man)
        ) else 0
        corr = max(
            best_lag_correlation(primary, caller_al, sample_rate=rate),
            best_lag_correlation(primary, agent_al, sample_rate=rate),
        )
        key = (lid_hit, corr, -abs(delta), c_rms + a_rms)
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
    if best is None or best_key is None:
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
        probability = float(word.get("probability") or 0.0)
        # Keep a word on the leg that recognized it while that leg is speaking.
        # Move it only when this leg is quiet and the other leg is the one talking.
        if source_rms >= 120 or best_rms < max(source_rms, 0.0) * 3:
            best_leg = source or best_leg
        elif 0 < probability < 0.55:
            # Quiet-leg low-confidence token is usually bleed/hallucination.
            # Drop it instead of gluing it onto the other speaker's sentence.
            continue
        assigned.append({**word, "speaker": best_leg})
    return assigned


def _reliable_f0(samples: np.ndarray, t0: float, t1: float, sample_rate: int) -> float | None:
    """Pitch in Hz, folded down when the tracker locked onto a harmonic."""
    pitched = _median_f0(samples, t0, t1, sample_rate)
    if not pitched:
        return None
    while pitched > 280:
        pitched /= 2.0
    if pitched < 75 or pitched > 320:
        return None
    return pitched


def single_recording_speaker(kind: str, *, desk: bool) -> str | None:
    """Who spoke when MixMonitor kept only one side.

    A desk file, or the mix that is just that desk, is the agent. An outside
    file is the caller. An unlabeled mix still needs a pitch split.
    """
    side = (kind or "").strip().lower()
    if side in {"caller", "agent"}:
        return side
    if side == "mixed" and desk:
        return "agent"
    return None


def assign_speakers_by_signature(
    words: list[dict[str, Any]],
    samples: np.ndarray,
    *,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Split a single mixed recording by each speaker's voice signature.

    The signature is the speaker's pitch. Two stable voices become caller and
    agent. One voice, or two voices that are not distinct, is left unchanged.
    The voice that speaks first keeps the agent label when the phrases do not
    already say which side is the desk.
    """
    if not words or samples.size < sample_rate:
        return words
    speakers = {str(word.get("speaker") or "") for word in words}
    if speakers & {"caller", "agent"} and len(speakers & {"caller", "agent"}) > 1:
        return words

    hop = 0.12
    times: list[float] = []
    pitches: list[float] = []
    t = 0.0
    duration = samples.size / sample_rate
    while t < duration - 0.28:
        if _span_rms(samples, t, t + 0.28, sample_rate) >= 700:
            pitched = _reliable_f0(samples, t, t + 0.32, sample_rate)
            if pitched:
                times.append(t)
                pitches.append(pitched)
        t += hop
    if len(pitches) < 8:
        return words

    logf = np.log(np.asarray(pitches, dtype=np.float64))
    centers = np.array([float(np.percentile(logf, 30)), float(np.percentile(logf, 70))])
    labels = np.zeros(logf.shape[0], dtype=np.int64)
    for _ in range(16):
        labels = np.abs(logf[:, None] - centers[None, :]).argmin(axis=1)
        for cluster in (0, 1):
            if np.any(labels == cluster):
                centers[cluster] = float(logf[labels == cluster].mean())
    # One person's question-vs-statement swing stays under this. Two people
    # sit further apart.
    if float(np.exp(abs(float(centers[0] - centers[1])))) < 1.45:
        return words
    if int((labels == 0).sum()) < 3 or int((labels == 1).sum()) < 3:
        return words

    smoothed = labels.tolist()
    index = 0
    while index < len(smoothed):
        end = index + 1
        while end < len(smoothed) and smoothed[end] == smoothed[index]:
            end += 1
        if times[end - 1] - times[index] < 0.5 and index > 0:
            smoothed[index:end] = [smoothed[index - 1]] * (end - index)
        index = end

    def label_at(t0: float, t1: float) -> tuple[int | None, bool]:
        hits = [
            smoothed[i]
            for i, stamp in enumerate(times)
            if t0 - 0.06 <= stamp <= t1 + 0.06
        ]
        if not hits:
            nearest = min(range(len(times)), key=lambda i: abs(times[i] - ((t0 + t1) / 2)))
            if abs(times[nearest] - ((t0 + t1) / 2)) > 0.45:
                return None, False
            return int(smoothed[nearest]), False
        return int(np.bincount(np.asarray(hits, dtype=np.int64)).argmax()), True

    def voice_of_pitch(pitched: float) -> tuple[int, bool]:
        dist = [abs(float(np.log(pitched)) - float(center)) for center in centers]
        winner = 0 if dist[0] <= dist[1] else 1
        other = 1 - winner
        sure = dist[other] >= dist[winner] + 0.10 and dist[other] >= dist[winner] * 1.7
        return winner, sure

    labeled: list[dict[str, Any]] = []
    for word in words:
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        pitched = _reliable_f0(samples, t0, max(t1, t0 + 0.12), sample_rate)
        if pitched:
            cluster, sure = voice_of_pitch(pitched)
            if not sure:
                frame_cluster, _frame_sure = label_at(t0, t1)
                if frame_cluster is not None:
                    cluster = frame_cluster
                sure = False
        else:
            cluster, sure = label_at(t0, t1)
        labeled.append({**word, "_voice": cluster, "_sure": sure})

    # A one-word blip between two words of the other voice stays with them,
    # unless its own pitch already picked the other voice.
    for index, word in enumerate(labeled):
        if index == 0 or index + 1 == len(labeled):
            continue
        prev_id = labeled[index - 1].get("_voice")
        next_id = labeled[index + 1].get("_voice")
        if prev_id is None or prev_id != next_id or word.get("_voice") == prev_id:
            continue
        if word.get("_sure"):
            continue
        if float(word.get("t1") or 0.0) - float(word.get("t0") or 0.0) <= 0.55:
            word["_voice"] = prev_id

    last_voice = None
    for word in labeled:
        if word.get("_voice") is None and last_voice is not None:
            word["_voice"] = last_voice
        elif word.get("_voice") is not None:
            last_voice = word["_voice"]
    next_voice = None
    for word in reversed(labeled):
        if word.get("_voice") is None and next_voice is not None:
            word["_voice"] = next_voice
        elif word.get("_voice") is not None:
            next_voice = word["_voice"]
    # A gap under 0.35s is still one breath. Pitch confidence does not make
    # "השם" and "משפחה שלך זה מימון?" two people. The longer stretch of the
    # run keeps its voice.
    index = 0
    while index < len(labeled):
        end = index
        while end + 1 < len(labeled):
            gap = float(labeled[end + 1].get("t0") or 0.0) - float(labeled[end].get("t1") or 0.0)
            if gap >= 0.35:
                break
            end += 1
        if end > index:
            duration_by_voice: dict[int, float] = {}
            for word in labeled[index : end + 1]:
                voice = word.get("_voice")
                if voice is None:
                    continue
                duration_by_voice[voice] = duration_by_voice.get(voice, 0.0) + (
                    float(word.get("t1") or 0.0) - float(word.get("t0") or 0.0)
                )
            if len(duration_by_voice) > 1:
                winner = max(duration_by_voice, key=duration_by_voice.get)
                for word in labeled[index : end + 1]:
                    if word.get("_voice") is not None:
                        word["_voice"] = winner
        index = end + 1

    # A one-word pitch spike inside a phrase stays with that phrase. A reply
    # after a pause, or after a question, keeps the voice it actually has.
    for index in range(1, len(labeled) - 1):
        word = labeled[index]
        prev = labeled[index - 1]
        nxt = labeled[index + 1]
        if word.get("_voice") is None or word.get("_voice") == prev.get("_voice"):
            continue
        if prev.get("_voice") is None or prev.get("_voice") != nxt.get("_voice"):
            continue
        gap_before = float(word.get("t0") or 0.0) - float(prev.get("t1") or 0.0)
        prev_text = str(prev.get("text") or "").rstrip()
        if gap_before >= 0.28 or (gap_before >= 0.12 and prev_text.endswith("?")):
            continue
        word["_voice"] = prev["_voice"]
        word["_sure"] = False

    from server.asr_enhance import role_score_agent, role_score_customer

    texts: dict[int, str] = {0: "", 1: ""}
    for word in labeled:
        cluster = word.get("_voice")
        if cluster not in texts:
            continue
        token = str(word.get("text") or "").strip()
        if token:
            texts[cluster] = f"{texts[cluster]} {token}".strip()
    score = {
        cluster: role_score_agent(text) - role_score_customer(text)
        for cluster, text in texts.items()
    }
    if score[0] != score[1]:
        agent_id = 0 if score[0] > score[1] else 1
    else:
        agent_id = next(
            (int(word["_voice"]) for word in labeled if word.get("_voice") in (0, 1)),
            0,
        )
    names = {agent_id: "agent", 1 - agent_id: "caller"}
    assigned: list[dict[str, Any]] = []
    for word in labeled:
        cluster = word.get("_voice")
        speaker = names.get(cluster, word.get("speaker") or "mixed")
        cleaned = {
            key: value for key, value in word.items() if key not in {"_voice", "_sure"}
        }
        assigned.append({**cleaned, "speaker": speaker})
    return assigned


def _bare_token(text: str) -> str:
    return (text or "").strip().strip(".,?!;:\"'()[]«»").lower()


def prefer_clearer_overlap(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop cross-leg echo/bleed — not real barge-in from the other speaker.

    Dual mono legs often talk at the same time. A glancing time overlap must
    not erase the opening of the next speaker's sentence (the recurring
    ~1–1.5s lead-in loss). Only suppress a word when it looks like echo of the
    other leg (similar text / mostly covered) or is very low-confidence under
    a stronger competing word.
    """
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
        duration = max(0.05, t1 - t0)
        probability = float(word.get("probability") or 0.0)
        bare = _bare_token(str(word.get("text") or ""))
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
            if other_t1 <= other_t0:
                other_t1 = other_t0 + 0.05
            overlap = min(t1, other_t1) - max(t0, other_t0)
            if overlap <= 0.04:
                continue
            other_duration = max(0.05, other_t1 - other_t0)
            other_probability = float(other.get("probability") or 0.0)
            other_bare = _bare_token(str(other.get("text") or ""))
            cover = overlap / min(duration, other_duration)
            # Same token on both legs is echo. Substring matches ("היה" inside
            # "שיהיה") are different words and must both stay.
            similar = bool(bare and other_bare and bare == other_bare)
            # Real overlapping speech from two people — keep both.
            if not similar and probability >= 0.35 and other_probability >= 0.35:
                continue
            # Weak / echo token under a stronger competitor that mostly covers it.
            if cover < 0.45 and not similar:
                continue
            if other_probability > probability:
                drop.add(index)
                break
            drop.add(other_index)
    return [word for index, word in enumerate(ordered) if index not in drop]


def _own_voice_bounds(
    samples: np.ndarray, t0: float, t1: float, sample_rate: int, *, floor: float = 450.0
) -> tuple[float, float]:
    """Pull a stretched timestamp onto the part where this leg is actually speaking.

    Whisper sometimes starts the first word of a sentence at 0 even though the
    voice only begins a couple of seconds later, after the other person.
    """
    if samples.size == 0 or t1 - t0 < 0.4:
        return t0, t1
    frame = max(1, int(0.08 * sample_rate))
    i0 = max(0, int(t0 * sample_rate))
    i1 = min(samples.size, int(max(t1, t0) * sample_rate))
    loud_at: list[float] = []
    for i in range(i0, max(i0, i1 - frame // 2), frame):
        chunk = samples[i : i + frame]
        if chunk.size == 0:
            break
        if float(np.sqrt(np.mean(np.square(chunk)))) >= floor:
            loud_at.append(i / sample_rate)
    if not loud_at:
        return t0, t1
    start = loud_at[0]
    end = min(t1, loud_at[-1] + frame / sample_rate)
    if start > t0 + 0.2:
        t0 = start
    if end < t1 - 0.2:
        t1 = max(t0 + 0.05, end)
    return t0, t1


def _span_rms(samples: np.ndarray, t0: float, t1: float, sample_rate: int) -> float:
    if samples.size == 0:
        return 0.0
    i0 = max(0, int(t0 * sample_rate))
    i1 = min(samples.size, max(i0 + 1, int(max(t1, t0 + 0.05) * sample_rate)))
    chunk = samples[i0:i1]
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk))))


def _median_f0(
    samples: np.ndarray, t0: float, t1: float, sample_rate: int
) -> float | None:
    """Median pitch (Hz) of voiced frames in the span, or None if unclear."""
    i0 = max(0, int(t0 * sample_rate))
    i1 = min(samples.size, int(max(t1, t0 + 0.05) * sample_rate))
    chunk = samples[i0:i1]
    win = int(0.04 * sample_rate)
    hop = int(0.02 * sample_rate)
    if chunk.size < win or hop <= 0:
        return None
    minlag = max(1, int(sample_rate / 350))
    maxlag = max(minlag + 1, int(sample_rate / 70))
    pitches: list[float] = []
    for i in range(0, chunk.size - win, hop):
        frame = chunk[i : i + win]
        if float(np.sqrt(np.mean(np.square(frame)))) < 450:
            continue
        frame = frame - float(frame.mean())
        corr = np.correlate(frame, frame, mode="full")[win - 1 :]
        if corr.size <= maxlag or corr[0] <= 0:
            continue
        seg = corr[minlag:maxlag]
        lag = minlag + int(np.argmax(seg))
        if corr[lag] / corr[0] < 0.35:
            continue
        pitches.append(sample_rate / lag)
    if len(pitches) < 3:
        return None
    return float(np.median(np.asarray(pitches)))


def drop_background_voices(
    words: list[dict[str, Any]],
    legs: dict[str, np.ndarray],
    *,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Drop side-talk and a clearly different voice on a leg.

    A word stays when its own channel is the loud one, or it continues a turn
    that started while this speaker was dominant. Speech that only shows up
    under the other person, or whose pitch is far from this leg's main voice,
    is room/background and is removed.
    """
    if not words or len(legs) < 2:
        return words
    ordered = sorted(
        words,
        key=lambda word: (float(word.get("t0") or 0.0), str(word.get("speaker") or "")),
    )
    speakers = [name for name in legs if name in {"caller", "agent"}]
    if len(speakers) < 2:
        return words

    primary_f0: dict[str, float] = {}
    for speaker in speakers:
        other = next(name for name in speakers if name != speaker)
        exclusive: list[float] = []
        # Sample the leg every 0.4s and keep pitch where this side is clearly alone.
        audio = legs[speaker]
        duration = audio.size / sample_rate
        t = 0.0
        while t < duration:
            mine = _span_rms(audio, t, t + 0.4, sample_rate)
            theirs = _span_rms(legs[other], t, t + 0.4, sample_rate)
            if mine >= 700 and mine > theirs * 2.2:
                pitched = _median_f0(audio, t, t + 0.4, sample_rate)
                if pitched:
                    exclusive.append(pitched)
            t += 0.4
        if len(exclusive) >= 3:
            primary_f0[speaker] = float(np.median(np.asarray(exclusive)))

    snapped: list[dict[str, Any]] = []
    for word in ordered:
        speaker = str(word.get("speaker") or "")
        audio = legs.get(speaker)
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        if audio is not None:
            t0, t1 = _own_voice_bounds(audio, t0, t1, sample_rate)
        snapped.append({**word, "t0": t0, "t1": t1})

    flagged: set[int] = set()
    for index, word in enumerate(snapped):
        speaker = str(word.get("speaker") or "")
        if speaker not in legs:
            continue
        other = next((name for name in speakers if name != speaker), "")
        if not other:
            continue
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        mine = _span_rms(legs[speaker], t0, t1, sample_rate)
        theirs = _span_rms(legs[other], t0, t1, sample_rate)
        # Both legs actually speaking is a barge-in, not background. Keep it so
        # the same stretch can sit on the sentence already running and on the
        # sentence that starts.
        both_speaking = mine >= 450 and theirs >= 450
        under_other = (not both_speaking) and theirs > 280 and mine < theirs * 0.72
        pitched = _median_f0(legs[speaker], t0, t1, sample_rate)
        ref = primary_f0.get(speaker)
        # The pitch tracker sometimes locks onto the octave above the voice.
        # That harmonic is the same speaker, so compare it after folding.
        if pitched and ref and pitched > ref * 1.6:
            folded = pitched / 2.0
            if ref * 0.72 <= folded <= ref * 1.40:
                pitched = folded
        different_voice = bool(
            pitched and ref and (pitched < ref * 0.72 or pitched > ref * 1.40)
        )
        # A word that is loud on its own channel, and louder than the other
        # channel, is this speaker. Pitch alone must not delete it.
        own_channel_dominates = mine >= 700 and mine > theirs * 2.2
        if own_channel_dominates:
            different_voice = False
        if under_other or different_voice:
            flagged.add(index)

    # Drop only a word that is itself background. A later word on the same
    # leg stays when that word is this speaker's own voice. A word that
    # continues a turn we already kept also stays (overlap at the end of a
    # real sentence).
    drop: set[int] = set()
    last_kept_t1: dict[str, float] = {}
    for index, word in enumerate(snapped):
        speaker = str(word.get("speaker") or "")
        t0 = float(word.get("t0") or 0.0)
        t1 = float(word.get("t1") or t0)
        prev_t1 = last_kept_t1.get(speaker)
        continues = prev_t1 is not None and 0 <= t0 - prev_t1 <= 0.9
        if index in flagged and not continues:
            drop.add(index)
            continue
        last_kept_t1[speaker] = t1
    kept = [word for index, word in enumerate(snapped) if index not in drop]
    kept.sort(key=lambda word: (float(word.get("t0") or 0.0), str(word.get("speaker") or "")))
    return kept


# A laugh is ה/ח repeated (הההה, חחחח, אהההה, "חה חה"), not a normal word.
_LAUGH_RUN = re.compile(
    r"(?<![\u0590-\u05FF])א?(?:[הח](?:\s*[הח]){3,})(?![\u0590-\u05FF])"
)
_LAUGH_TOKEN = re.compile(r"(?<![\u0590-\u05FF])(?:חה|הה|הא|חח)(?![\u0590-\u05FF])")


def collapse_laughter(text: str) -> str:
    """Replace a transcribed laugh (הההה… / חה) with (צחוק)."""
    raw = text or ""
    if not raw:
        return ""
    out = _LAUGH_RUN.sub("(צחוק)", raw)
    out = _LAUGH_TOKEN.sub("(צחוק)", out)
    out = re.sub(r"(?:\(צחוק\)[\s,.;:]*){2,}", "(צחוק) ", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def drop_unvoiced_laughter(
    text: str,
    samples: Any,
    t0: float,
    t1: float,
    *,
    sample_rate: int = 16_000,
) -> str:
    """Remove a laughter label when that stretch of audio has no voiced sound.

    Whisper writes a short burst of noise as "חחח", and that text is then
    shown as (צחוק). A burst with no pitch is not a laugh, so the label is
    removed. Laughter that has a voice pitch stays.
    """
    raw = text or ""
    if "(צחוק)" not in raw and not _LAUGH_RUN.search(raw) and not _LAUGH_TOKEN.search(raw):
        return raw
    if samples is None:
        return raw
    audio = np.asarray(samples)
    if audio.size == 0:
        return raw
    if _median_f0(audio, float(t0), float(t1), sample_rate) is not None:
        return raw
    cleaned = raw.replace("(צחוק)", " ")
    cleaned = _LAUGH_RUN.sub(" ", cleaned)
    cleaned = _LAUGH_TOKEN.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = cleaned.strip(" .,;:")
    if not any("א" <= char <= "ת" or char.isalnum() for char in cleaned):
        return ""
    return cleaned


def collapse_stutter_text(text: str) -> str:
    """Drop exact adjacent duplicate tokens and a repeated trailing fragment."""
    raw = collapse_laughter(text)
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


_PHRASE_CHAR = re.compile(r"[^\u0590-\u05FF0-9A-Za-z]+")


def _phrase_tokens(text: str) -> list[str]:
    return [tok for tok in (_PHRASE_CHAR.sub("", part) for part in (text or "").split()) if tok]


def _cut_phrase(text: str, phrase: str) -> Optional[tuple[str, str]]:
    """Split `text` around one contiguous copy of `phrase`. None if it is not there."""
    raw = (text or "").split()
    bare = [_PHRASE_CHAR.sub("", tok) for tok in raw]
    needle = _phrase_tokens(phrase)
    if len(needle) < 2:
        return None
    for start in range(len(bare) - len(needle) + 1):
        if bare[start : start + len(needle)] != needle:
            continue
        before = " ".join(raw[:start]).strip()
        after = " ".join(raw[start + len(needle) :]).strip()
        return before, after
    return None


def split_quiet_echoes(
    turns: list[dict[str, Any]],
    legs: dict[str, np.ndarray],
    *,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Take a phrase off a turn when the other person said it alone.

    A long decode keeps writing through a pause and copies the other channel's
    sentence into this one. If this channel is silent for that line and the
    other channel is the one talking, the phrase already has its own row.
    """
    if len(turns) < 2 or len(legs) < 2:
        return turns
    originals = [dict(turn) for turn in turns]
    produced: list[dict[str, Any]] = []
    for index, turn in enumerate(originals):
        speaker = str(turn.get("speaker") or "")
        own = legs.get(speaker)
        pieces = [dict(turn)]
        if own is None or own.size == 0:
            produced.extend(pieces)
            continue
        for other_index, other in enumerate(originals):
            if other_index == index:
                continue
            if str(other.get("speaker") or "") == speaker:
                continue
            other_audio = legs.get(str(other.get("speaker") or ""))
            if other_audio is None or other_audio.size == 0:
                continue
            nxt: list[dict[str, Any]] = []
            for piece in pieces:
                nxt.extend(
                    _split_one_quiet_echo(
                        piece, other, own, other_audio, sample_rate
                    )
                )
            pieces = nxt
        produced.extend(pieces)
    produced = [piece for piece in produced if (piece.get("text") or "").strip()]
    produced.sort(
        key=lambda piece: (float(piece.get("t0") or 0.0), str(piece.get("speaker") or ""))
    )
    return produced


def _split_one_quiet_echo(
    piece: dict[str, Any],
    other: dict[str, Any],
    own: np.ndarray,
    other_audio: np.ndarray,
    sample_rate: int,
) -> list[dict[str, Any]]:
    t0 = float(piece.get("t0") or 0.0)
    t1 = float(piece.get("t1") or t0)
    o0 = float(other.get("t0") or 0.0)
    o1 = float(other.get("t1") or o0)
    other_dur = max(0.05, o1 - o0)
    overlap = min(t1, o1) - max(t0, o0)
    if overlap < 0.35 or overlap / other_dur < 0.7:
        return [piece]
    mine = _span_rms(own, o0, o1, sample_rate)
    theirs = _span_rms(other_audio, o0, o1, sample_rate)
    if not (mine < 180 and theirs >= 400 and theirs > mine * 4):
        return [piece]
    cut = _cut_phrase(str(piece.get("text") or ""), str(other.get("text") or ""))
    if cut is None:
        return [piece]
    before, after = cut
    out: list[dict[str, Any]] = []
    if before:
        out.append({**piece, "text": before, "t1": min(t1, o0)})
    if after:
        out.append({**piece, "text": after, "t0": max(t0, o1)})
    for item in out:
        if float(item.get("t1") or 0.0) <= float(item.get("t0") or 0.0):
            item["t1"] = float(item.get("t0") or 0.0) + 0.2
    return out or [piece]


def share_voice_over_voice(
    turns: list[dict[str, Any]],
    legs: dict[str, np.ndarray],
    *,
    sample_rate: int = 16_000,
    max_s: float = 1.6,
) -> list[dict[str, Any]]:
    """Give a voice-over-voice stretch to both neighboring sentences.

    The person already talking keeps the overlap on the sentence in progress.
    The person who comes in gets that same stretch as the start of the next
    sentence. A quiet leg under the other voice is left alone.
    """
    if len(turns) < 2 or len(legs) < 2:
        return turns
    ordered = sorted(turns, key=lambda turn: float(turn.get("t0") or 0.0))

    def contiguous(audio: np.ndarray, start: float, end: float, step: float) -> float:
        """Walk from `start` toward `end` while this leg is speaking."""
        cursor = start
        limit = end if step > 0 else end
        while (cursor + step <= limit + 1e-6) if step > 0 else (cursor + step >= limit - 1e-6):
            a, b = (cursor, cursor + step) if step > 0 else (cursor + step, cursor)
            if _span_rms(audio, a, b, sample_rate) < 450:
                break
            cursor += step
        return cursor

    for index, turn in enumerate(ordered):
        speaker = str(turn.get("speaker") or "")
        audio = legs.get(speaker)
        if audio is None or audio.size == 0:
            continue
        other_name = next((name for name in legs if name != speaker), "")
        other_audio = legs.get(other_name)
        if other_audio is None:
            continue
        t0 = float(turn.get("t0") or 0.0)
        t1 = float(turn.get("t1") or t0)
        prev_same_end = 0.0
        for earlier in ordered[:index]:
            if str(earlier.get("speaker") or "") == speaker:
                prev_same_end = max(prev_same_end, float(earlier.get("t1") or 0.0))
        next_same_start = t1 + max_s
        for later in ordered[index + 1 :]:
            if str(later.get("speaker") or "") == speaker:
                next_same_start = float(later.get("t0") or next_same_start)
                break
        pulled = contiguous(audio, t0, max(prev_same_end, t0 - max_s), -0.08)
        pulled = max(pulled, prev_same_end)
        if pulled < t0 - 0.12 and _span_rms(other_audio, pulled, t0, sample_rate) >= 280:
            turn["t0"] = pulled
            t0 = pulled
        pushed = contiguous(audio, t1, min(next_same_start, t1 + max_s), 0.08)
        pushed = min(pushed, next_same_start)
        if pushed > t1 + 0.12 and _span_rms(other_audio, t1, pushed, sample_rate) >= 280:
            turn["t1"] = pushed
    return ordered


def group_words_into_turns(
    words: list[dict[str, Any]], *, gap_s: float = 1.45, keep_repeats: bool = False
) -> list[dict[str, Any]]:
    """Group words into sentences, keeping an overlap on both speakers.

    Words of the person already talking stay on that sentence. Words of the
    person who starts on top of them open the next sentence, over the same time.
    """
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
        # Continue the same sentence across a short pause. A pause that already
        # holds the other speaker's turn is a new sentence: otherwise one bubble
        # plays both people.
        prev_same = next(
            (turn for turn in reversed(turns) if turn["speaker"] == speaker),
            None,
        )
        gap_start = float(prev_same["t1"]) if prev_same is not None else t0
        other_took_the_pause = False
        for turn in turns:
            if turn["speaker"] == speaker:
                continue
            other_lo = float(turn["t0"])
            other_hi = float(turn["t1"])
            inside = min(other_hi, t0) - max(other_lo, gap_start)
            other_dur = max(0.05, other_hi - other_lo)
            # The other person spoke in the pause itself. Overlap that starts
            # during the previous word is a barge-in and stays one sentence.
            if inside > 0.2 and inside >= other_dur * 0.6:
                other_took_the_pause = True
                break
        asr_word = {
            "text": text,
            "probability": float(word.get("probability") or 0.0),
            "t0": t0,
            "t1": t1,
        }
        if (
            prev_same is not None
            and t0 - gap_start <= gap_s
            and not other_took_the_pause
        ):
            joined = f"{prev_same['text']} {text}"
            if not keep_repeats:
                prev_same["text"] = collapse_stutter_text(joined)
            elif t0 < gap_start - 0.02 and _phrase_tokens(text) == _phrase_tokens(prev_same["text"])[-1:]:
                pass  # The same word decoded twice from overlapping audio.
            else:
                prev_same["text"] = collapse_laughter(joined)
            prev_same["t1"] = max(float(prev_same["t1"]), t1)
            prev_same.setdefault("asr_words", []).append(asr_word)
            continue
        turns.append(
            {
                "speaker": speaker,
                "text": collapse_stutter_text(text),
                "t0": t0,
                "t1": t1,
                "asr_words": [asr_word],
            }
        )
    from server.sentence_scores import asr_fields_from_words

    for turn in turns:
        turn.update(asr_fields_from_words(turn.get("asr_words")))
    return turns
