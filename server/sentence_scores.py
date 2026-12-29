"""Per-sentence ASR confidence and context-consistency scores."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_ALIGN_RE = re.compile(r"[^\u0590-\u05FF0-9A-Za-z]+")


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
            for index, word in enumerate(unused):
                if keys_match(str(word.get("text") or ""), key):
                    matched.append(word)
                    unused.pop(index)
                    break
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
            mid = (float(word.get("t0") or 0.0) + float(word.get("t1") or word.get("t0") or 0.0)) / 2.0
            if lo <= mid <= hi:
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


def decode_saved_audio_words(
    call_id: str,
    *,
    language: str = "he",
    decode_fn: Callable[[Path], list[dict[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Decode saved legs for word probabilities. Does not rewrite transcript text."""
    from server.voice_catalog import audio_path

    decoded: dict[str, list[dict[str, Any]]] = {}
    for kind in ("caller", "agent", "mixed"):
        path = audio_path(call_id, kind)
        if path is None or not path.exists() or path.stat().st_size < 64:
            continue
        try:
            if decode_fn is not None:
                words = decode_fn(path)
            else:
                words = _decode_file_words(path, language=language)
        except Exception:
            logger.debug("ASR confidence decode failed for %s %s", call_id, kind, exc_info=True)
            continue
        decoded[kind] = compact_asr_words(words)
    return decoded


def _decode_file_words(path: Path, *, language: str = "he") -> list[dict[str, Any]]:
    from server.asr_train.train import training_busy
    from server.call_summary import transcribe_file
    from server.config import DEFAULT_LANGUAGE, MODEL, load_credentials

    if training_busy():
        logger.info("skipping ASR confidence backfill while training is running")
        return []
    creds = load_credentials()
    result = transcribe_file(
        path,
        language=language or DEFAULT_LANGUAGE,
        model=creds.get("model", MODEL),
        mark_context=False,
    )
    return list(result.get("words") or [])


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
        call_id, language=language, decode_fn=decode_fn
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
        pool = decoded.get(speaker) or decoded.get("mixed") or next(iter(decoded.values()), [])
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
    from server.asr_enhance import crm_lexicon, domain_lexicon
    from server.voice_catalog import (
        ensure_split_segments,
        load_manifest,
        load_segments,
        save_segments,
        without_reviewed_loose,
    )

    segments = ensure_split_segments(call_id)
    originals = [str(seg.get("text") or "") for seg in segments]
    changed = False
    if backfill_asr and any(_segment_missing_asr(seg) for seg in segments):
        filled = backfill_asr_confidence(
            call_id,
            segments,
            language=language,
            decode_fn=decode_fn,
        )
        if filled != segments:
            segments = filled
            changed = True
    if any(_segment_missing_consistency(seg) for seg in segments):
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
    for seg, text in zip(segments, originals):
        seg["text"] = text
    if changed:
        save_segments(call_id, segments)
        segments = without_reviewed_loose(load_segments(call_id) or segments)
        for seg, text in zip(segments, originals):
            if text:
                seg["text"] = text
    return segments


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
