"""Per-sentence ASR confidence and context-consistency scores."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_ALIGN_RE = re.compile(r"[^\u0590-\u05FF\u0400-\u04FF0-9A-Za-z]+")


def alignment_key(text: str) -> str:
    return _ALIGN_RE.sub("", str(text or "")).lower()


def keys_match(left: str, right: str) -> bool:
    a = alignment_key(left)
    b = alignment_key(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) >= 3 and (a in b or b in a):
        return True
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1] <= 1


def compact_asr_word(word: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(word, dict):
        return None
    text = str(word.get("text") or word.get("word") or "").strip()
    if not text:
        return None
    item: dict[str, Any] = {
        "text": text,
        "probability": float(word.get("probability") or 0.0),
    }
    if word.get("t0") is not None:
        item["t0"] = float(word.get("t0") or 0.0)
    if word.get("t1") is not None:
        item["t1"] = float(word.get("t1") or item.get("t0") or 0.0)
    return item


def compact_asr_words(words: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for word in words or []:
        item = compact_asr_word(word if isinstance(word, dict) else None)
        if item:
            out.append(item)
    return out


def asr_stats(words: Iterable[dict[str, Any]] | None) -> dict[str, float] | None:
    probs = [
        float(word.get("probability") or 0.0)
        for word in compact_asr_words(words)
    ]
    if not probs:
        return None
    return {
        "asr_confidence": min(probs),
        "asr_confidence_mean": sum(probs) / len(probs),
    }


def asr_fields_from_words(words: Iterable[dict[str, Any]] | None) -> dict[str, Any]:
    compact = compact_asr_words(words)
    stats = asr_stats(compact)
    if not stats:
        return {}
    return {**stats, "asr_words": compact}


def _word_midpoint(word: dict[str, Any]) -> float | None:
    if word.get("t0") is None:
        return None
    start = float(word.get("t0") or 0.0)
    end = float(word.get("t1") or start)
    return (start + end) / 2.0


def _word_near_window(
    word: dict[str, Any],
    t0: float | None,
    t1: float | None,
    *,
    slack: float,
) -> bool:
    if t0 is None or t1 is None:
        return True
    mid = _word_midpoint(word)
    if mid is None:
        return True
    return (float(t0) - slack) <= mid <= (float(t1) + slack)


def slice_asr_words(
    words: Iterable[dict[str, Any]] | None,
    *,
    t0: float | None = None,
    t1: float | None = None,
    text: str = "",
) -> list[dict[str, Any]]:
    compact = compact_asr_words(words)
    if not compact:
        return []
    chunk_keys = [alignment_key(token) for token in str(text or "").split() if alignment_key(token)]
    if chunk_keys:
        unused = list(compact)
        matched: list[dict[str, Any]] = []
        for key in chunk_keys:
            near_index = None
            far_index = None
            for index, word in enumerate(unused):
                if not keys_match(str(word.get("text") or ""), key):
                    continue
                # A repeated short word from an earlier sentence must not win
                # just because the spelling matches.
                if _word_near_window(word, t0, t1, slack=1.8):
                    near_index = index
                    break
                if far_index is None:
                    far_index = index
            chosen = near_index if near_index is not None else None
            if chosen is None and (t0 is None or t1 is None):
                chosen = far_index
            if chosen is None:
                continue
            matched.append(unused.pop(chosen))
        if matched:
            return matched
    timed = [word for word in compact if word.get("t0") is not None]
    if timed and t0 is not None and t1 is not None:
        lo = float(t0) - 0.08
        hi = float(t1) + 0.08
        kept = []
        for word in compact:
            if word.get("t0") is None:
                kept.append(word)
                continue
            mid = _word_midpoint(word)
            if mid is not None and lo <= mid <= hi:
                kept.append(word)
        if kept:
            return kept
    return compact


def refresh_segment_asr(seg: dict[str, Any]) -> dict[str, Any]:
    words = slice_asr_words(
        seg.get("asr_words"),
        t0=float(seg.get("t0") or 0.0) if seg.get("t0") is not None else None,
        t1=float(seg.get("t1") or 0.0) if seg.get("t1") is not None else None,
        text=str(seg.get("text") or ""),
    )
    copied = dict(seg)
    if words:
        copied["asr_words"] = words
        stats = asr_stats(words)
        if stats:
            copied.update(stats)
    return copied


# The sentence meter is the weakest word. Mark that word once it is clearly
# below the rest of the sentence, and offer a spelling suggestion when one fits.
ASR_WEAK_CEILING = 0.85
_ASR_SUGGEST_LIMIT = 8


def asr_weak_tokens(seg: dict[str, Any]) -> list[dict[str, Any]]:
    """Words whose Whisper probability sets the sentence ASR meter."""
    words = compact_asr_words(seg.get("asr_words"))
    if not words:
        return []
    probs = [float(word.get("probability") or 0.0) for word in words]
    floor = min(probs)
    if floor >= ASR_WEAK_CEILING:
        return []
    others = [prob for prob in probs if prob > floor + 0.03]
    if others and floor >= (sum(others) / len(others)) - 0.06:
        return []
    marks: list[dict[str, Any]] = []
    tokens = str(seg.get("text") or "").split()
    cursor = 0
    key_counts: dict[str, int] = {}
    for word in words:
        probability = float(word.get("probability") or 0.0)
        text = str(word.get("text") or "").strip()
        key = alignment_key(text)
        if not text or not key:
            continue
        found = None
        for index in range(cursor, len(tokens)):
            if alignment_key(tokens[index]) == key:
                found = index
                break
        if found is None:
            continue
        occurrence = key_counts.get(key, 0)
        key_counts[key] = occurrence + 1
        cursor = found + 1
        if probability > floor + 0.03 and probability >= 0.55:
            continue
        marks.append(
            {
                "text": tokens[found],
                "probability": round(probability, 3),
                "occurrence": occurrence,
            }
        )
    return marks


def _close_asr_suggestion(heard: str, candidate: str) -> bool:
    """Keep a suggestion only when it is one letter away from the heard word."""
    left = alignment_key(heard)
    right = alignment_key(candidate)
    if not left or not right or left == right:
        return False
    if abs(len(left) - len(right)) > 1:
        return False
    prev = list(range(len(right) + 1))
    for i, ca in enumerate(left, start=1):
        curr = [i]
        for j, cb in enumerate(right, start=1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1] <= 1


def _stored_weak_key(seg: dict[str, Any]) -> list[tuple[str, float]]:
    stored = []
    for mark in seg.get("asr_weak") or []:
        if not isinstance(mark, dict):
            continue
        text = str(mark.get("text") or "").strip()
        if not text:
            continue
        stored.append((text, round(float(mark.get("probability") or 0.0), 3)))
    return stored


def weak_marks_current(seg: dict[str, Any]) -> bool:
    if int(seg.get("asr_weak_v") or 0) != 3:
        return not asr_weak_tokens(seg) and not (seg.get("asr_weak") or [])
    fresh = [
        (mark["text"], mark["probability"], int(mark.get("occurrence") or 0))
        for mark in asr_weak_tokens(seg)
    ]
    stored = []
    for mark in seg.get("asr_weak") or []:
        if not isinstance(mark, dict):
            continue
        text = str(mark.get("text") or "").strip()
        if not text:
            continue
        stored.append(
            (
                text,
                round(float(mark.get("probability") or 0.0), 3),
                int(mark.get("occurrence") or 0),
            )
        )
    return fresh == stored


def attach_asr_weak_marks(
    segments: list[dict[str, Any]],
    *,
    lexicon: Iterable[str] | None = None,
    use_model: bool = True,
    suggest_fn: Callable[..., list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Name the words that pull a sentence ASR meter down, with suggestions when they fit."""
    from server.asr_enhance import _FUNCTION_WORDS, _call_candidates, _segment_context, suggest_heard_span

    call_words = _call_candidates(segments)
    suggestions_left = _ASR_SUGGEST_LIMIT
    out: list[dict[str, Any]] = []
    for index, seg in enumerate(segments or []):
        copied = dict(seg)
        marks = asr_weak_tokens(copied)
        if not marks:
            copied.pop("asr_weak", None)
            copied["asr_weak_v"] = 3
            out.append(copied)
            continue
        if weak_marks_current(copied):
            out.append(copied)
            continue
        sentence, turn, call = _segment_context(segments, index)
        loose_by_text = {}
        for raw in copied.get("loose") or []:
            if isinstance(raw, dict) and raw.get("text"):
                loose_by_text[alignment_key(str(raw.get("text") or ""))] = raw
        updated: list[dict[str, Any]] = []
        for mark in marks:
            stored = dict(mark)
            heard = str(mark.get("text") or "")
            letters = alignment_key(heard)
            ranked: list[str] = []
            loose = loose_by_text.get(letters) or {}
            for choice in [loose.get("alt"), *(loose.get("alts") or [])]:
                text = str(choice or "").strip()
                if text and text not in ranked and alignment_key(text) != letters:
                    ranked.append(text)
            # Short function words and fillers are uncertain, but a spelling
            # guess for them is usually noise. Longer content words can take
            # a consonant-compatible suggestion.
            if (
                not ranked
                and len(letters) >= 3
                and letters not in _FUNCTION_WORDS
                and suggestions_left > 0
            ):
                suggestions_left -= 1
                if suggest_fn is not None:
                    ranked = [str(item).strip() for item in (suggest_fn(heard, sentence) or []) if str(item).strip()]
                else:
                    ranked = suggest_heard_span(
                        heard,
                        sentence=sentence,
                        turn=turn,
                        call=call,
                        lexicon=lexicon,
                        call_words=call_words,
                        use_model=False,
                    )
            ranked = [
                item
                for item in ranked
                if alignment_key(item) not in _FUNCTION_WORDS and _close_asr_suggestion(heard, item)
            ][:4]
            if ranked:
                stored["alt"] = ranked[0]
                stored["alts"] = ranked
            updated.append(stored)
        copied["asr_weak"] = updated
        copied["asr_weak_v"] = 3
        out.append(copied)
    return out


def apply_edited_asr(seg: dict[str, Any]) -> dict[str, Any]:
    """Score a saved correction from the original Whisper words that still match."""
    copied = dict(seg)
    words = compact_asr_words(seg.get("asr_words"))
    if not words:
        copied["asr_manual"] = bool(str(seg.get("text") or "").strip())
        return copied
    remaining = remaining_asr_confidence(
        str(seg.get("text") or ""),
        words,
        original_confidence=(
            float(seg["asr_confidence"]) if seg.get("asr_confidence") is not None else None
        ),
        original_mean=(
            float(seg["asr_confidence_mean"])
            if seg.get("asr_confidence_mean") is not None
            else None
        ),
    )
    copied["asr_words"] = words
    copied["asr_manual"] = bool(remaining.get("asr_manual"))
    if remaining.get("asr_confidence") is not None:
        copied["asr_confidence"] = remaining["asr_confidence"]
    if remaining.get("asr_confidence_mean") is not None:
        copied["asr_confidence_mean"] = remaining["asr_confidence_mean"]
    return copied


def score_segments_after_correction(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for seg in segments or []:
        if str(seg.get("source") or "") == "correction":
            scored.append(apply_edited_asr(seg))
        elif seg.get("asr_words"):
            scored.append(refresh_segment_asr(seg))
        else:
            scored.append(dict(seg))
    return scored


def remaining_asr_confidence(
    draft: str,
    asr_words: Iterable[dict[str, Any]] | None,
    *,
    original_confidence: float | None = None,
    original_mean: float | None = None,
) -> dict[str, Any]:
    """Keep Whisper certainty for tokens that survived a manual edit."""
    original = compact_asr_words(asr_words)
    draft_keys = [alignment_key(token) for token in str(draft or "").split() if alignment_key(token)]
    unused = list(original)
    kept: list[dict[str, Any]] = []
    for key in draft_keys:
        for index, word in enumerate(unused):
            if keys_match(str(word.get("text") or ""), key):
                kept.append(word)
                unused.pop(index)
                break
    if kept:
        stats = asr_stats(kept) or {}
        return {
            **stats,
            "asr_manual": False,
            "asr_remaining": len(kept),
        }
    if original and draft_keys:
        return {
            "asr_confidence": original_confidence,
            "asr_confidence_mean": original_mean,
            "asr_manual": True,
            "asr_remaining": 0,
        }
    stats = asr_stats(original)
    if stats:
        return {**stats, "asr_manual": False, "asr_remaining": len(original)}
    return {
        "asr_confidence": original_confidence,
        "asr_confidence_mean": original_mean,
        "asr_manual": bool(original_confidence is None and draft_keys),
        "asr_remaining": 0,
    }


# A call below this consistency is not reliable enough to send to Tika.
CALL_CONSISTENCY_FLOOR = 0.60


def call_quality_scores(segments: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Average sentence consistency and ASR certainty for one call."""
    consistency: list[float] = []
    asr: list[float] = []
    for seg in segments or []:
        if not str(seg.get("text") or "").strip():
            continue
        if seg.get("consistency") is not None:
            consistency.append(float(seg["consistency"]))
        if seg.get("asr_confidence") is not None:
            asr.append(float(seg["asr_confidence"]))
    return {
        "consistency": (sum(consistency) / len(consistency)) if consistency else None,
        "asr_confidence": (sum(asr) / len(asr)) if asr else None,
        "scored_sentences": len(consistency),
    }


def call_quality_for_call(call_id: str) -> dict[str, Any]:
    from server.voice_catalog import load_segments

    return call_quality_scores(load_segments(call_id))


def consistency_allows_tika(consistency: float | None) -> bool:
    """Missing scores do not block Tika. A scored call below the floor does."""
    if consistency is None:
        return True
    return float(consistency) >= CALL_CONSISTENCY_FLOOR


def attach_consistency_scores(
    segments: list[dict[str, Any]],
    *,
    lexicon: Iterable[str] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    use_model: bool = True,
) -> list[dict[str, Any]]:
    from server.asr_enhance import sentence_consistency

    out: list[dict[str, Any]] = []
    for index, seg in enumerate(segments or []):
        copied = dict(seg)
        copied["consistency"] = sentence_consistency(
            str(seg.get("text") or ""),
            context_segments=segments,
            segment_index=index,
            loose=seg.get("loose"),
            lexicon=lexicon,
            score_fn=score_fn,
            use_model=use_model,
        )
        out.append(copied)
    return out


def _segment_missing_asr(seg: dict[str, Any]) -> bool:
    if seg.get("asr_backfill"):
        return False
    return seg.get("asr_confidence") is None and not compact_asr_words(seg.get("asr_words"))


def _segment_missing_consistency(seg: dict[str, Any]) -> bool:
    return seg.get("consistency") is None


def _words_for_span(
    words: list[dict[str, Any]],
    t0: float,
    t1: float,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    lo = float(t0) - 0.18
    hi = float(t1) + 0.18
    for word in words:
        mid = (float(word.get("t0") or 0.0) + float(word.get("t1") or 0.0)) / 2.0
        if lo <= mid <= hi:
            kept.append(word)
    return kept


_AUDIO_KINDS = ("caller", "agent", "mixed")


def _audio_kinds_needed(call_id: str, segments: list[dict[str, Any]]) -> list[str]:
    """The channels holding sentences that still miss an ASR score."""
    from server.voice_catalog import audio_path

    available = []
    for kind in _AUDIO_KINDS:
        path = audio_path(call_id, kind)
        if path is not None and path.exists() and path.stat().st_size >= 64:
            available.append(kind)
    if not available:
        return []
    fallback = "mixed" if "mixed" in available else available[0]
    wanted = set()
    for seg in segments or []:
        if _segment_missing_asr(seg):
            speaker = str(seg.get("speaker") or "mixed")
            wanted.add(speaker if speaker in available else fallback)
    return [kind for kind in available if kind in wanted]


def decode_saved_audio_words(
    call_id: str,
    *,
    language: str = "he",
    decode_fn: Callable[[Path], list[dict[str, Any]]] | None = None,
    kinds: Iterable[str] = _AUDIO_KINDS,
) -> dict[str, list[dict[str, Any]]]:
    """Decode saved legs for word probabilities. Does not rewrite transcript text."""
    from server.voice_catalog import audio_path

    decoded: dict[str, list[dict[str, Any]]] = {}
    for kind in kinds:
        path = audio_path(call_id, kind)
        if path is None or not path.exists() or path.stat().st_size < 64:
            continue
        try:
            if decode_fn is not None:
                words = decode_fn(path)
            else:
                words = _decode_file_words(path, language=language)
        except Exception:
            logger.warning("ASR confidence decode failed for %s %s", call_id, kind, exc_info=True)
            continue
        if words is None:
            # Training took the GPU. Leave the scores missing for a later try.
            return {}
        decoded[kind] = compact_asr_words(words)
    return decoded


# Long recordings are decoded in pieces so a live call can take the GPU between them.
_DECODE_PIECE_SECONDS = 60


def _decode_pieces(samples, rate: int = 16_000):
    """Yield (offset, piece), cutting each piece at a quiet moment near its end."""
    import numpy as np

    size = _DECODE_PIECE_SECONDS * rate
    frame = rate // 10
    start = 0
    while samples.size - start > size + 15 * rate:
        lo = start + size - 10 * rate
        window = samples[lo : start + size].reshape(-1, frame)
        quiet = int(np.argmin((window**2).mean(axis=1)))
        end = lo + quiet * frame + frame // 2
        yield start / rate, samples[start:end]
        start = end
    yield start / rate, samples[start:]


def _decode_file_words(path: Path, *, language: str = "he") -> list[dict[str, Any]] | None:
    """Word probabilities from base Whisper. None means training is running.

    The adapter pass and the text cleanup of ``transcribe_file`` are skipped:
    the probabilities come from this base pass alone.
    """
    from server.asr_enhance import build_initial_prompt, filter_whisper_segments
    from server.asr_train.inference import _as_float_audio
    from server.asr_train.train import training_busy
    from server.config import DEFAULT_LANGUAGE, MODEL, load_credentials
    from server.mlx_gpu import mlx_transcribe

    lang = language or DEFAULT_LANGUAGE
    prompt = build_initial_prompt(language=lang, known_terms=None)
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": load_credentials().get("model", MODEL),
        "language": lang if lang != "auto" else None,
        "verbose": None,
        "temperature": (0.0, 0.2, 0.4),
        "no_speech_threshold": 0.65,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -0.85,
        "condition_on_previous_text": False,
        "word_timestamps": True,
    }
    raw: list[dict[str, Any]] = []
    for offset, piece in _decode_pieces(_as_float_audio(path)):
        _wait_for_idle_line()
        if training_busy():
            logger.info("skipping ASR confidence backfill while training is running")
            return None
        result = mlx_transcribe(
            piece, **kwargs, **({"initial_prompt": prompt[:224]} if prompt else {})
        )
        for seg in result.get("segments") or []:
            raw.append({**seg, "offset": offset})
    words: list[dict[str, Any]] = []
    for seg in filter_whisper_segments(raw):
        for word in seg.get("words") or []:
            text = (word.get("word") or "").strip()
            if not text:
                continue
            words.append(
                {
                    "text": text,
                    "t0": seg["offset"] + float(word.get("start") or seg.get("start") or 0.0),
                    "t1": seg["offset"] + float(word.get("end") or seg.get("end") or 0.0),
                    "probability": float(word.get("probability") or 0.0),
                }
            )
    return words


def backfill_asr_confidence(
    call_id: str,
    segments: list[dict[str, Any]],
    *,
    language: str = "he",
    decode_fn: Callable[[Path], list[dict[str, Any]]] | None = None,
    words_by_speaker: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    if not any(_segment_missing_asr(seg) for seg in segments or []):
        return [refresh_segment_asr(seg) if seg.get("asr_words") else dict(seg) for seg in segments]
    decoded = words_by_speaker if words_by_speaker is not None else decode_saved_audio_words(
        call_id,
        language=language,
        decode_fn=decode_fn,
        kinds=_audio_kinds_needed(call_id, segments),
    )
    if not decoded:
        return [dict(seg) for seg in segments]
    out: list[dict[str, Any]] = []
    for seg in segments:
        copied = dict(seg)
        if not _segment_missing_asr(copied):
            out.append(refresh_segment_asr(copied) if copied.get("asr_words") else copied)
            continue
        speaker = str(copied.get("speaker") or "mixed")
        if speaker in decoded:
            pool = decoded[speaker]
        else:
            pool = decoded.get("mixed") or next(iter(decoded.values()), [])
        words = _words_for_span(
            pool,
            float(copied.get("t0") or 0.0),
            float(copied.get("t1") or copied.get("t0") or 0.0),
        )
        fields = asr_fields_from_words(words)
        copied.update(fields)
        copied["asr_backfill"] = True
        out.append(copied)
    return out


def _edited_asr_changed(seg: dict[str, Any], next_seg: dict[str, Any]) -> bool:
    return (
        next_seg.get("asr_confidence") != seg.get("asr_confidence")
        or next_seg.get("asr_confidence_mean") != seg.get("asr_confidence_mean")
        or bool(next_seg.get("asr_manual")) != bool(seg.get("asr_manual"))
    )


def ensure_sentence_scores(
    call_id: str,
    *,
    language: str = "he",
    decode_fn: Callable[[Path], list[dict[str, Any]]] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    use_model: bool = True,
    backfill_asr: bool = True,
) -> list[dict[str, Any]]:
    """Fill missing sentence scores on a saved call without changing transcript text."""
    from server.voice_catalog import (
        ensure_split_segments,
        load_segments,
        save_segments_if_unchanged,
        without_reviewed_loose,
    )

    decoded: dict[str, list[dict[str, Any]]] | None = None
    for _attempt in range(3):
        segments = ensure_split_segments(call_id)
        snapshot = load_segments(call_id)
        if [s.get("text") for s in snapshot] != [s.get("text") for s in segments]:
            continue
        if backfill_asr and decoded is None and any(_segment_missing_asr(s) for s in segments):
            decoded = decode_saved_audio_words(
                call_id,
                language=language,
                decode_fn=decode_fn,
                kinds=_audio_kinds_needed(call_id, segments),
            )
            if load_segments(call_id) != snapshot:
                continue
        words = decoded or {}
        # A sentence moved to a channel that was not decoded waits for the next run.
        if words and any(kind not in words for kind in _audio_kinds_needed(call_id, segments)):
            words = {}
        scored = _score_segments(call_id, segments, words, score_fn=score_fn, use_model=use_model)
        if scored is None:
            return segments
        if save_segments_if_unchanged(call_id, snapshot, scored):
            return without_reviewed_loose(load_segments(call_id) or scored)
    logger.info("segments of %s kept changing; sentence scores postponed", call_id)
    return ensure_split_segments(call_id)


def _score_segments(
    call_id: str,
    segments: list[dict[str, Any]],
    decoded: dict[str, list[dict[str, Any]]],
    *,
    score_fn: Callable[[str, str], dict] | None,
    use_model: bool,
) -> list[dict[str, Any]] | None:
    """Scored copy of ``segments``, or None when nothing changed."""
    from server.asr_enhance import attach_dialogue_marks, crm_lexicon, domain_lexicon
    from server.voice_catalog import load_manifest

    originals = [str(seg.get("text") or "") for seg in segments]
    changed = False
    if decoded:
        filled = backfill_asr_confidence(call_id, segments, words_by_speaker=decoded)
        if filled != segments:
            segments = filled
            changed = True
    rescored: list[dict[str, Any]] = []
    edited_changed = False
    for seg in segments:
        if str(seg.get("source") or "") != "correction":
            rescored.append(seg)
            continue
        next_seg = apply_edited_asr(seg)
        if _edited_asr_changed(seg, next_seg):
            edited_changed = True
        rescored.append(next_seg)
    if edited_changed:
        segments = rescored
        changed = True

    before_loose = [seg.get("loose") for seg in segments]
    segments = attach_dialogue_marks(segments)
    dialogue_changed = [seg.get("loose") for seg in segments] != before_loose
    if dialogue_changed:
        changed = True
    if dialogue_changed or any(_segment_missing_consistency(seg) for seg in segments):
        man = load_manifest(call_id) or {}
        phone = str(man.get("caller") or man.get("source_phone") or "").strip()
        lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
        segments = attach_consistency_scores(
            segments,
            lexicon=lexicon,
            score_fn=score_fn,
            use_model=use_model,
        )
        changed = True
    if any(not weak_marks_current(seg) for seg in segments):
        man = load_manifest(call_id) or {}
        phone = str(man.get("caller") or man.get("source_phone") or "").strip()
        lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
        segments = attach_asr_weak_marks(
            segments,
            lexicon=lexicon,
            use_model=use_model,
        )
        changed = True
    if not changed:
        return None
    for seg, text in zip(segments, originals):
        seg["text"] = text
    return segments


# One background worker scores calls, so opening a call never waits for Whisper.
_SCORE_RETRY_SECONDS = 600.0
_score_jobs_lock = threading.Lock()
_score_queue: list[str] = []
_score_active = ""
_score_worker: threading.Thread | None = None
_score_retry_at: dict[str, float] = {}


def _wait_for_idle_line() -> None:
    from server.server_restart import file_asr_busy, live_call_busy, score_is_busy

    while live_call_busy() or file_asr_busy() or score_is_busy():
        time.sleep(2.0)


def _needs_scores(call_id: str, segments: list[dict[str, Any]]) -> bool:
    from server.asr_enhance import attach_dialogue_marks

    if not segments:
        return False
    for seg in segments:
        if _segment_missing_consistency(seg) or not weak_marks_current(seg):
            return True
        if str(seg.get("source") or "") == "correction" and _edited_asr_changed(
            seg, apply_edited_asr(seg)
        ):
            return True
    marked = attach_dialogue_marks(segments)
    if [s.get("loose") for s in marked] != [s.get("loose") for s in segments]:
        return True
    return any(_segment_missing_asr(s) for s in segments) and bool(
        _audio_kinds_needed(call_id, segments)
    )


def _run_score_jobs() -> None:
    global _score_active, _score_worker
    while True:
        with _score_jobs_lock:
            if not _score_queue:
                _score_active = ""
                _score_worker = None
                return
            _score_active = call_id = _score_queue.pop(0)
        unfinished = True
        try:
            unfinished = _needs_scores(call_id, ensure_sentence_scores(call_id))
        except Exception:
            logger.exception("background sentence scoring failed for %s", call_id)
        with _score_jobs_lock:
            if unfinished:
                _score_retry_at[call_id] = time.monotonic() + _SCORE_RETRY_SECONDS
            _score_active = ""


def sentence_scores_pending(call_id: str) -> bool:
    with _score_jobs_lock:
        return call_id == _score_active or call_id in _score_queue


def schedule_sentence_scores(call_id: str, segments: list[dict[str, Any]]) -> bool:
    """Queue missing scores for one call. True while that work is queued or running."""
    global _score_worker
    if not sentence_scores_pending(call_id):
        if _score_retry_at.get(call_id, 0.0) > time.monotonic():
            return False
        if not _needs_scores(call_id, segments):
            return False
    with _score_jobs_lock:
        if call_id != _score_active:
            # The call opened last is the one somebody is looking at.
            if call_id in _score_queue:
                _score_queue.remove(call_id)
            _score_queue.insert(0, call_id)
        if _score_worker is None:
            _score_worker = threading.Thread(
                target=_run_score_jobs, name="sentence-scores", daemon=True
            )
            _score_worker.start()
    return True


def _match_segment_index(
    segments: list[dict[str, Any]],
    *,
    segment_index: int | None,
    speaker: str,
    t0: float,
    t1: float,
) -> int | None:
    if segment_index is not None and 0 <= int(segment_index) < len(segments):
        return int(segment_index)
    best = None
    best_overlap = 0.0
    for index, seg in enumerate(segments):
        if speaker and str(seg.get("speaker") or "") not in {"", speaker, "mixed"}:
            if str(seg.get("speaker") or "") != speaker:
                continue
        s0 = float(seg.get("t0") or 0.0)
        s1 = float(seg.get("t1") or s0)
        overlap = min(s1, t1) - max(s0, t0)
        if overlap > best_overlap:
            best_overlap = overlap
            best = index
    return best


def score_draft_sentence(
    call_id: str,
    *,
    text: str,
    speaker: str = "mixed",
    t0: float = 0.0,
    t1: float = 0.0,
    segment_index: int | None = None,
    lexicon: Iterable[str] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    use_model: bool = True,
) -> dict[str, Any]:
    """Score a draft turn. Saved transcript text is left unchanged."""
    from server.asr_enhance import crm_lexicon, domain_lexicon, sentence_consistency
    from server.voice_catalog import load_manifest, load_segments

    segments = load_segments(call_id)
    originals = [str(seg.get("text") or "") for seg in segments]
    index = _match_segment_index(
        segments,
        segment_index=segment_index,
        speaker=speaker,
        t0=float(t0),
        t1=float(t1 or t0),
    )
    draft_segments = [dict(seg) for seg in segments]
    target: dict[str, Any]
    if index is None:
        target = {
            "speaker": speaker,
            "text": text,
            "t0": float(t0),
            "t1": float(t1 or t0),
        }
        draft_segments.append(target)
        index = len(draft_segments) - 1
    else:
        target = dict(draft_segments[index])
        target["text"] = text
        draft_segments[index] = target
    if lexicon is None:
        man = load_manifest(call_id) or {}
        phone = str(man.get("caller") or man.get("source_phone") or "").strip()
        lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
    remaining_loose = []
    for mark in target.get("loose") or []:
        token = mark if isinstance(mark, str) else str((mark or {}).get("text") or "")
        token = token.strip()
        if token and token in str(text or ""):
            remaining_loose.append(mark)
    consistency = sentence_consistency(
        text,
        context_segments=draft_segments,
        segment_index=index,
        loose=remaining_loose,
        lexicon=lexicon,
        score_fn=score_fn,
        use_model=use_model,
    )
    asr = remaining_asr_confidence(
        text,
        target.get("asr_words"),
        original_confidence=(
            float(target["asr_confidence"]) if target.get("asr_confidence") is not None else None
        ),
        original_mean=(
            float(target["asr_confidence_mean"])
            if target.get("asr_confidence_mean") is not None
            else None
        ),
    )
    saved = load_segments(call_id)
    if [str(seg.get("text") or "") for seg in saved] != originals:
        logger.warning("draft scoring saw a transcript change for %s", call_id)
    return {
        "call_id": call_id,
        "segment_index": index,
        "consistency": consistency,
        "text_unchanged": True,
        **asr,
    }
