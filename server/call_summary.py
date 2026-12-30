"""Transcribe finished PBX recordings and produce call summaries."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.assistant import resolve_llm_config
from server.config import DEFAULT_LANGUAGE, MODEL, ROOT, load_credentials
from server.performance import PerformanceMeter

logger = logging.getLogger(__name__)

summary_meter = PerformanceMeter()
SUMMARIES_PATH = ROOT / "data" / "call_summaries.jsonl"
AUDIO_SUFFIXES = {".wav", ".mp3", ".gsm", ".sln", ".sln16", ".ogg", ".flac", ".m4a"}
_retranscribe_progress: dict[str, dict[str, Any]] = {}


def extension_from_channel(channel: str) -> str:
    """Extract extension-like id from SIP/100-0000001 → 100."""
    if not channel:
        return ""
    head = channel.split("-", 1)[0]
    if "/" in head:
        return head.split("/", 1)[1]
    return head


def retranscribe_busy() -> bool:
    """True while any file retranscribe still holds the GPU."""
    return any(
        str(row.get("status") or "") == "running"
        for row in _retranscribe_progress.values()
    )


def get_retranscribe_progress(call_id: str) -> dict[str, Any]:
    row = _retranscribe_progress.get(call_id)
    if not row:
        return {
            "call_id": call_id,
            "status": "idle",
            "percent": 0,
            "message": "",
        }
    return dict(row)


def set_retranscribe_progress(
    call_id: str,
    *,
    percent: float,
    message: str,
    status: str = "running",
) -> None:
    _retranscribe_progress[call_id] = {
        "call_id": call_id,
        "status": status,
        "percent": int(max(0, min(100, round(percent)))),
        "message": message,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_call_record(
    *,
    text: str,
    source_phone: str = "",
    extension: str = "",
    started_at: str | None = None,
    ended_at: str | None = None,
    channel: str = "",
    uniqueid: str = "",
    summary: str = "",
    language: str = DEFAULT_LANGUAGE,
    path: Path | None = None,
    extra: Optional[dict] = None,
) -> dict:
    """Persist a local call transcript record (not on the PBX)."""
    payload = {
        "kind": "pbx_call",
        "started_at": started_at or datetime.now(timezone.utc).isoformat(),
        "ended_at": ended_at or datetime.now(timezone.utc).isoformat(),
        "extension": extension or extension_from_channel(channel),
        "source_phone": source_phone,
        "text": (text or "").strip(),
        "transcript": (text or "").strip(),
        "summary": summary or "",
        "channel": channel,
        "uniqueid": uniqueid,
        "language": language,
        "stored_on": "local",
    }
    if extra:
        payload.update(extra)
    saved = save_summary(payload, path=path)
    # Also persist into searchable SQLite CRM/calls store.
    try:
        from server.crm import save_analyzed_call

        save_analyzed_call(
            call_id=saved.get("id"),
            started_at=saved["started_at"],
            ended_at=saved.get("ended_at") or saved["started_at"],
            extension=saved.get("extension") or "",
            source_phone=saved.get("source_phone") or "",
            channel=saved.get("channel") or "",
            uniqueid=saved.get("uniqueid") or "",
            transcript=saved.get("text") or saved.get("transcript") or "",
            summary=saved.get("summary") or "",
            language=saved.get("language") or DEFAULT_LANGUAGE,
            speakers=saved.get("speakers") or [],
            audio=saved.get("audio") or {},
            segments=saved.get("segments") or [],
            connected_line=str(saved.get("connected_line") or ""),
        )
    except Exception:
        logger.exception("failed writing call into CRM database")
    return saved

SUMMARY_PROMPTS = {
    "he": (
        "אתה מנתח שיחות טלפון בעברית עבור מוקד תמיכה. "
        "כתוב בדיוק 3 שורות, כל שורה משפט אחד, בדיוק בפורמט הזה:\n"
        "בעיה: הבעיה או הבקשה של הלקוח\n"
        "פתרון: מה נעשה או מה סוכם. אם לא ניתן פתרון, כתוב שלא ניתן פתרון\n"
        "סנטימנט: חיובי, ניטרלי או שלילי, ואחריו הסבר קצר לטון השיחה\n"
        "בלי שורות נוספות, בלי נקודות תבליט, בלי הקדמה.\n"
        "כתיב עברי תקין בלבד. אל תחליף אותיות במילים נפוצות: "
        "הלקוחה, הלקוח, ברור, לבצע."
    ),
    "en": (
        "Summarize this support phone call in exactly 3 lines:\n"
        "Problem: the caller's issue or request\n"
        "Solution: what was done or agreed. If nothing was resolved, say so\n"
        "Sentiment: positive, neutral, or negative, then a short reason\n"
        "No extra lines, no bullets, no preamble."
    ),
    "ar": (
        "لخّص المكالمة في 3 أسطر فقط:\n"
        "المشكلة: مشكلة المتصل أو طلبه\n"
        "الحل: ما تم أو ما تم الاتفاق عليه\n"
        "المشاعر: إيجابي أو محايد أو سلبي، ثم سبب قصير\n"
        "بدون أسطر إضافية أو نقاط."
    ),
}

_SUMMARY_LABELS = {
    "he": ("בעיה", "פתרון", "סנטימנט"),
    "en": ("Problem", "Solution", "Sentiment"),
    "ar": ("المشكلة", "الحل", "المشاعر"),
}
_SUMMARY_LABEL_RE = re.compile(
    r"^(?:בעיה|פתרון|סנטימנט|נושא|מה קרה|המשך|"
    r"Problem|Solution|Sentiment|Topic|"
    r"المشكلة|الحل|المشاعر)\s*[:：\-]\s*",
    re.IGNORECASE,
)

DEFAULT_GEMINI_SUMMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_SUMMARY_MODEL = "qwen/qwen4-35b-a3b"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

_summarize_all_lock = threading.Lock()
_summarize_all_state: dict[str, Any] = {
    "running": False,
    "total": 0,
    "done": 0,
    "failed": 0,
    "skipped": 0,
    "skipped_existing": 0,
    "current": "",
    "error": "",
    "only_missing": True,
}


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def list_summaries(limit: int = 50, path: Path | None = None) -> list[dict]:
    target = path or SUMMARIES_PATH
    if not target.exists():
        return []
    rows: list[dict] = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return list(reversed(rows[-max(1, min(limit, 500)) :]))


def save_summary(row: dict, path: Path | None = None) -> dict:
    target = path or SUMMARIES_PATH
    _ensure_parent(target)
    payload = {
        "id": row.get("id") or str(uuid.uuid4()),
        "created_at": row.get("created_at")
        or datetime.now(timezone.utc).isoformat(),
        **{k: v for k, v in row.items() if k not in {"id", "created_at"}},
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def discover_recordings(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime)


def transcribe_file(
    audio_path: Path,
    *,
    language: str = DEFAULT_LANGUAGE,
    model: str | None = None,
    initial_prompt: str | None = None,
    lexicon: list[str] | None = None,
    mark_context: bool = False,
) -> dict[str, Any]:
    """Run local mlx-whisper on a finished call recording."""
    from server.asr_enhance import (
        build_initial_prompt,
        enhance_transcript,
        filter_whisper_segments,
    )
    from server.mlx_gpu import mlx_transcribe

    creds = load_credentials()
    model_id = model or creds.get("model", MODEL)
    lang = language or DEFAULT_LANGUAGE
    prompt = initial_prompt or build_initial_prompt(language=lang, known_terms=lexicon)
    start = time.perf_counter()
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": model_id,
        "language": lang if lang != "auto" else None,
        "verbose": False,
        "temperature": (0.0, 0.2, 0.4),
        "no_speech_threshold": 0.65,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -0.85,
        # Avoid chaining early noise hallucinations into the rest of the call.
        "condition_on_previous_text": False,
        "word_timestamps": True,
    }
    if prompt:
        kwargs["initial_prompt"] = prompt[:224]
    # Keep Whisper word timestamps for turn splits. The adapter then rewrites
    # each timed window, so the trained model changes the saved transcript.
    result = mlx_transcribe(str(audio_path), **kwargs)
    raw_segments = list(result.get("segments") or [])
    filtered = filter_whisper_segments(raw_segments)
    text = " ".join(
        (seg.get("text") or "").strip() for seg in filtered if (seg.get("text") or "").strip()
    ).strip()
    if not text:
        text = (result.get("text") or "").strip()
    duration = float(result.get("duration") or 0.0)
    if duration <= 0:
        try:
            import wave

            with wave.open(str(audio_path), "rb") as handle:
                rate = handle.getframerate() or 16_000
                duration = handle.getnframes() / float(rate)
        except Exception:
            duration = 0.0
    if not filtered and text:
        filtered = [
            {
                "text": text,
                "start": 0.0,
                "end": duration or 0.0,
                "words": [],
                "no_speech_prob": 0.0,
                "avg_logprob": 0.0,
            }
        ]
    # A long IVR prompt can collapse a real call into "!" or the opening word.
    if prompt and duration >= 6 and len(text) < max(24, duration * 3):
        retry_kwargs = {key: value for key, value in kwargs.items() if key != "initial_prompt"}
        retry = mlx_transcribe(str(audio_path), **retry_kwargs)
        retry_filtered = filter_whisper_segments(list(retry.get("segments") or []))
        retry_text = " ".join(
            (seg.get("text") or "").strip()
            for seg in retry_filtered
            if (seg.get("text") or "").strip()
        ).strip() or (retry.get("text") or "").strip()
        if len(retry_text) > len(text):
            result = retry
            filtered = retry_filtered or [
                {
                    "text": retry_text,
                    "start": 0.0,
                    "end": duration or 0.0,
                    "words": [],
                    "no_speech_prob": 0.0,
                    "avg_logprob": 0.0,
                }
            ]
            text = retry_text
            duration = float(result.get("duration") or duration)
    if not text:
        text = (result.get("text") or "").strip()
    try:
        use_bert = str(os.getenv("ASR_USE_BERT", "1")).lower() in {
            "1",
            "true",
            "yes",
        }
        text = enhance_transcript(
            text, language=lang, use_bert=use_bert and _context_polish_enabled(), lexicon=lexicon
        )
    except Exception:
        logger.debug("offline transcript enhance failed", exc_info=True)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    duration = float(result.get("duration") or duration or 0.0)
    sample = summary_meter.record(
        audio_seconds=duration or 1.0,
        processing_ms=elapsed_ms,
        text_chars=len(text),
    )
    words_out: list[dict[str, Any]] = []
    for seg in filtered:
        for word in seg.get("words") or []:
            word_text = (word.get("word") or "").strip()
            if not word_text:
                continue
            words_out.append(
                {
                    "text": word_text,
                    "t0": float(word.get("start") or seg.get("start") or 0.0),
                    "t1": float(word.get("end") or seg.get("end") or 0.0),
                    "probability": float(word.get("probability") or 0.0),
                }
            )
    segments_out: list[dict[str, Any]] = []
    for seg in filtered:
        seg_text = (seg.get("text") or "").strip()
        if not seg_text:
            continue
        try:
            seg_text = enhance_transcript(
                seg_text, language=lang, use_bert=False, lexicon=lexicon
            )
        except Exception:
            pass
        segments_out.append(
            {
                "text": seg_text,
                "t0": float(seg.get("start") or 0.0),
                "t1": float(seg.get("end") or 0.0),
                "no_speech_prob": float(seg.get("no_speech_prob") or 0.0),
                "avg_logprob": float(seg.get("avg_logprob") or 0.0),
            }
        )
    words_out, segments_out = _apply_adapter_to_file_asr(
        audio_path, words_out, segments_out, language=lang
    )
    if segments_out:
        joined = " ".join(
            (seg.get("text") or "").strip()
            for seg in segments_out
            if (seg.get("text") or "").strip()
        ).strip()
        if joined:
            text = joined
    if use_bert and segments_out:
        from server.asr_enhance import (
            polish_segments_with_context,
            retroactive_name_repair,
        )

        if _context_polish_enabled():
            segments_out = polish_segments_with_context(segments_out, language=lang)
        segments_out = retroactive_name_repair(segments_out, extra_terms=lexicon)
        joined = " ".join(
            (seg.get("text") or "").strip()
            for seg in segments_out
            if (seg.get("text") or "").strip()
        ).strip()
        if joined:
            text = joined
    if mark_context and segments_out and lang == "he":
        try:
            from server.asr_enhance import mark_loose_context

            segments_out = mark_loose_context(
                segments_out, language=lang, lexicon=lexicon
            )
        except Exception:
            logger.debug("loose context marks failed", exc_info=True)
    return {
        "text": text,
        "language": lang,
        "model": model_id,
        "processing_ms": sample.processing_ms,
        "audio_seconds": duration,
        "initial_prompt": prompt[:224] if prompt else "",
        "segments": segments_out,
        "words": words_out,
    }


def _alignment_key(text: str) -> str:
    return re.sub(r"[^\u0590-\u05FF0-9A-Za-z]", "", str(text or "")).lower()


def _spread_words(
    words: list[dict[str, Any]], t0: float, t1: float
) -> list[dict[str, Any]]:
    if not words:
        return []
    span = max(0.05, float(t1) - float(t0))
    step = span / len(words)
    return [
        {
            **word,
            "t0": float(t0) + index * step,
            "t1": float(t0) + (index + 1) * step,
        }
        for index, word in enumerate(words)
    ]


def align_adapter_words(
    adapted: list[dict[str, Any]],
    original: list[dict[str, Any]],
    t0: float,
    t1: float,
) -> list[dict[str, Any]]:
    """Give adapter text the word times Whisper measured on this channel.

    The adapter returns text without word times. Spreading its words evenly
    across the whole segment puts them inside pauses and over the other
    speaker, and speaker assignment then moves them onto that speaker.
    """
    from difflib import SequenceMatcher

    if not adapted:
        return []
    if not original:
        return _spread_words(adapted, t0, t1)

    source = sorted(original, key=lambda word: float(word.get("t0") or 0.0))
    matcher = SequenceMatcher(
        None,
        [_alignment_key(word.get("text") or "") for word in source],
        [_alignment_key(word.get("text") or "") for word in adapted],
        autojunk=False,
    )
    placed: list[dict[str, Any] | None] = [None] * len(adapted)
    pending: list[tuple[int, int]] = []

    def copy_time(target: dict[str, Any], origin: dict[str, Any]) -> dict[str, Any]:
        copied = {
            **target,
            "t0": float(origin.get("t0") or 0.0),
            "t1": float(origin.get("t1") or origin.get("t0") or 0.0),
        }
        if origin.get("probability") is not None:
            copied["probability"] = float(origin.get("probability") or 0.0)
        return copied

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for offset in range(j2 - j1):
                placed[j1 + offset] = copy_time(adapted[j1 + offset], source[i1 + offset])
        elif tag == "replace" and i2 > i1:
            start = float(source[i1].get("t0") or 0.0)
            end = float(source[i2 - 1].get("t1") or start)
            for offset, word in enumerate(
                _spread_words(adapted[j1:j2], start, max(end, start + 0.05))
            ):
                placed[j1 + offset] = word
        elif tag == "insert":
            pending.append((j1, j2))

    for j1, j2 in pending:
        left = next(
            (placed[index] for index in range(j1 - 1, -1, -1) if placed[index] is not None),
            None,
        )
        right = next(
            (placed[index] for index in range(j2, len(placed)) if placed[index] is not None),
            None,
        )
        count = j2 - j1
        if left is not None and right is not None:
            gap0 = float(left["t1"])
            gap1 = float(right["t0"])
            if gap1 - gap0 >= 0.08 * count:
                start, end = gap0, gap1
            else:
                start = float(left["t1"])
                end = start + 0.12 * count
                end = min(end, max(float(right["t1"]), start + 0.05))
        elif left is not None:
            start = float(left["t1"])
            end = start + 0.2 * count
        elif right is not None:
            end = float(right["t0"])
            start = max(float(t0), end - 0.2 * count)
        else:
            start, end = float(t0), float(t1)
        for offset, word in enumerate(_spread_words(adapted[j1:j2], start, max(end, start + 0.05))):
            placed[j1 + offset] = word

    result = [
        word if word is not None else dict(adapted[index])
        for index, word in enumerate(placed)
    ]
    # Keep the order monotonic so a later word cannot start before an earlier one.
    cursor = float(t0)
    for word in result:
        start = max(float(word.get("t0") or 0.0), cursor)
        end = max(float(word.get("t1") or start), start + 0.02)
        word["t0"] = start
        word["t1"] = end
        cursor = start
    return result


def _adapter_words(
    clip: Any,
    t0: float,
    t1: float,
    *,
    language: str,
) -> list[dict[str, Any]] | None:
    """Decode one window with the trained adapter. None means use the base model."""
    from server.asr_train.inference import active_adapter_path, transcribe_with_active_model

    if not active_adapter_path():
        return None
    try:
        decoded = transcribe_with_active_model(clip, language=language)
    except Exception:
        logger.debug("adapter window decode failed", exc_info=True)
        return None
    text = " ".join(str((decoded or {}).get("text") or "").split())
    tokens = [part for part in text.split() if part]
    if not tokens:
        return []
    span = max(0.05, float(t1) - float(t0))
    step = span / len(tokens)
    return [
        {
            "text": token,
            "t0": float(t0) + index * step,
            "t1": float(t0) + (index + 1) * step,
            "probability": 1.0,
        }
        for index, token in enumerate(tokens)
    ]


def _apply_adapter_to_file_asr(
    audio_path: Path,
    words: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    *,
    language: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rewrite timed windows with the active adapter and keep the base times."""
    import numpy as np

    from server.asr_train.inference import active_adapter_path
    from server.voice_catalog import read_wav_f32

    if not active_adapter_path() or not segments:
        return words, segments
    try:
        samples, rate = read_wav_f32(Path(audio_path))
    except Exception:
        logger.debug("adapter file decode could not read %s", audio_path, exc_info=True)
        return words, segments
    if samples.size == 0:
        return words, segments
    rewritten_words: list[dict[str, Any]] = []
    rewritten_segments: list[dict[str, Any]] = []
    for seg in segments:
        t0 = float(seg.get("t0") or 0.0)
        t1 = float(seg.get("t1") or t0)
        i0 = max(0, int(t0 * rate))
        i1 = min(int(samples.size), max(i0 + 1, int(t1 * rate)))
        clip = np.asarray(samples[i0:i1], dtype="float32") / 32768.0
        adapted = _adapter_words(clip, t0, t1, language=language)
        original = [
            word
            for word in words
            if t0 - 0.05
            <= (float(word.get("t0") or 0.0) + float(word.get("t1") or 0.0)) / 2
            <= t1 + 0.05
        ]
        if not adapted:
            rewritten_segments.append(seg)
            rewritten_words.extend(original)
            continue
        rewritten_words.extend(align_adapter_words(adapted, original, t0, t1))
        copied = dict(seg)
        copied["text"] = " ".join(str(word.get("text") or "") for word in adapted).strip()
        rewritten_segments.append(copied)
    if not rewritten_words:
        rewritten_words = words
    return rewritten_words, rewritten_segments


def _context_polish_enabled() -> bool:
    """BERT word swapping. Off for a trained adapter, where it measured no gain."""
    from server.asr_train.inference import active_adapter_path

    if str(os.getenv("ASR_USE_BERT", "1")).lower() not in {"1", "true", "yes"}:
        return False
    if active_adapter_path():
        return str(os.getenv("ASR_ADAPTER_BERT", "0")).lower() in {"1", "true", "yes"}
    return True


def _decode_clip(
    samples: Any,
    t0: float,
    t1: float,
    *,
    model_id: str,
    language: str,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Word-level decode of one window, with no IVR prompt."""
    import numpy as np

    from server.mlx_gpu import mlx_transcribe

    i0 = max(0, int(t0 * sample_rate))
    i1 = min(int(samples.shape[0]), int(t1 * sample_rate))
    if i1 - i0 < sample_rate // 2:
        return []
    clip = np.asarray(samples[i0:i1], dtype="float32") / 32768.0
    origin = i0 / sample_rate
    adapted = _adapter_words(clip, origin, origin + (i1 - i0) / sample_rate, language=language)
    if adapted is not None and not adapted:
        return []
    result = mlx_transcribe(
        clip,
        path_or_hf_repo=model_id,
        language=language if language != "auto" else None,
        verbose=False,
        temperature=0.0,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.65,
    )
    words: list[dict[str, Any]] = []
    for seg in result.get("segments") or []:
        for word in seg.get("words") or []:
            text = (word.get("word") or "").strip()
            if not text:
                continue
            words.append(
                {
                    "text": text,
                    "t0": origin + float(word.get("start") or 0.0),
                    "t1": origin + float(word.get("end") or 0.0),
                    "probability": float(word.get("probability") or 0.0),
                }
            )
    if adapted is not None:
        if not adapted:
            return []
        # Adapter text has no word times. Even spacing across the clip moves
        # recovered words into the other speaker's turn and duplicates them.
        return align_adapter_words(
            adapted, words, origin, origin + (i1 - i0) / sample_rate
        )
    return words


def _uncovered_speech_gaps(
    samples: Any,
    words: list[dict[str, Any]],
    *,
    sample_rate: int = 16_000,
    rms_min: float = 450.0,
    min_gap_s: float = 0.32,
) -> list[tuple[float, float]]:
    """Speech on this leg that no word timestamp covers.

    Full-file Whisper often starts a barged-in sentence ~1–2s late and leaves
    the opening word (e.g. אז) as uncovered energy.

    Ignore sub-1/3s spikes (crosstalk clicks) — those decode into gibberish
    like "חככה" when re-listened in isolation.
    """
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32)
    if audio.size < sample_rate // 5:
        return []
    frame = max(1, int(0.1 * sample_rate))
    runs: list[tuple[float, float]] = []
    start: float | None = None
    t = 0.0
    for i in range(0, audio.size, frame):
        chunk = audio[i : i + frame]
        if chunk.size < frame // 2:
            break
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if rms >= rms_min and start is None:
            start = t
        elif rms < rms_min and start is not None:
            if t - start >= min_gap_s:
                runs.append((start, t))
            start = None
        t += frame / sample_rate
    if start is not None and t - start >= min_gap_s:
        runs.append((start, t))

    gaps: list[tuple[float, float]] = []
    # A missed sentence is often longer than 2.6s. Split it so recovery still
    # hears the opening, instead of skipping the whole run.
    chunked: list[tuple[float, float]] = []
    for run0, run1 in runs:
        cursor = run0
        while run1 - cursor > 2.6:
            chunked.append((cursor, cursor + 2.4))
            cursor += 2.4
        if run1 - cursor >= min_gap_s:
            chunked.append((cursor, run1))
    for run0, run1 in chunked:
        cursor = run0
        for word in sorted(words, key=lambda item: float(item.get("t0") or 0.0)):
            w0 = float(word.get("t0") or 0.0)
            w1 = float(word.get("t1") or w0)
            if w1 < cursor - 0.05 or w0 > run1 + 0.05:
                continue
            if w0 > cursor + min_gap_s:
                gaps.append((cursor, min(w0, run1)))
            cursor = max(cursor, w1)
        if run1 > cursor + min_gap_s:
            gaps.append((cursor, run1))
    return gaps[:24]


def _bare_word(text: str) -> str:
    return re.sub(r"[^\u0590-\u05FF]", "", text or "")


def recover_dropped_openings(
    words: list[dict[str, Any]],
    decode_fn: Any,
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Put back words the full-file pass swallowed at the start of a sentence.

    Whisper often stamps the first *written* word at the start of the energy,
    so "אני רוצה" and "יאללה סגי, מה נשמע" come back as "רוצה" and "מה נשמע".
    A short re-decode of that opening has the missing words in front.
    """
    ordered = sorted(
        words,
        key=lambda word: (float(word.get("t0") or 0.0), str(word.get("text") or "")),
    )
    checked = 0
    index = 0
    while index < len(ordered) and checked < limit:
        word = ordered[index]
        t0 = float(word.get("t0") or 0.0)
        prev_end = float(ordered[index - 1].get("t1") or 0.0) if index else -1.0
        if index and t0 - prev_end < 0.4:
            index += 1
            continue
        anchor_at = index
        if not _bare_word(str(word.get("text") or "")):
            for follow in range(index, min(index + 4, len(ordered))):
                if float(ordered[follow].get("t0") or 0.0) - t0 > 0.9:
                    break
                if _bare_word(str(ordered[follow].get("text") or "")):
                    anchor_at = follow
                    break
        anchor = ordered[anchor_at]
        anchor_bare = _bare_word(str(anchor.get("text") or ""))
        if not anchor_bare:
            index += 1
            continue
        checked += 1
        anchor_t0 = float(anchor.get("t0") or 0.0)
        anchor_t1 = float(anchor.get("t1") or anchor_t0)
        heard = list(decode_fn(max(0.0, anchor_t0 - 1.8), max(anchor_t1, anchor_t0 + 1.2)) or [])
        match_at = next(
            (
                heard_index
                for heard_index, item in enumerate(heard)
                if _bare_word(str(item.get("text") or "")) == anchor_bare
            ),
            None,
        )
        if not match_at:
            index = anchor_at + 1
            continue
        prefix: list[dict[str, Any]] = []
        for item in heard[:match_at]:
            token = str(item.get("text") or "").strip()
            if not _bare_word(token):
                continue
            prefix.append(
                {
                    **item,
                    "text": token,
                    "speaker": anchor.get("speaker"),
                }
            )
        if not prefix:
            index = anchor_at + 1
            continue
        # A short re-decode can pull a word later onto its speech. Moving it
        # earlier puts it inside the other speaker's greeting, so keep the
        # time from the full recording in that case.
        for item, original in zip(heard[match_at:], ordered[anchor_at:]):
            if _bare_word(str(item.get("text") or "")) != _bare_word(str(original.get("text") or "")):
                break
            new_t0 = float(item.get("t0") or original.get("t0") or 0.0)
            if new_t0 + 0.05 < float(original.get("t0") or 0.0):
                continue
            original["t0"] = new_t0
            original["t1"] = float(item.get("t1") or original.get("t1") or new_t0)
        if anchor_at != index:
            del ordered[index:anchor_at]
            anchor_at = index
        ordered[anchor_at:anchor_at] = prefix
        index = anchor_at + len(prefix) + 1
    return ordered


def _recover_uncovered_words(
    words: list[dict[str, Any]],
    samples: Any,
    *,
    speaker: str,
    model_id: str,
    language: str,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Decode short loud gaps the full-file pass left without words."""
    from server.asr_enhance import is_whole_hebrew_word

    extra: list[dict[str, Any]] = []
    for gap0, gap1 in _uncovered_speech_gaps(
        samples, words, sample_rate=sample_rate
    ):
        win0 = max(0.0, gap0 - 0.35)
        win1 = max(gap1 + 0.45, win0 + 0.7)
        heard = _decode_clip(
            samples,
            win0,
            win1,
            model_id=model_id,
            language=language,
            sample_rate=sample_rate,
        )
        for word in heard:
            mid = (float(word.get("t0") or 0.0) + float(word.get("t1") or 0.0)) / 2.0
            if mid < gap0 - 0.08 or mid > gap1 + 0.15:
                continue
            if any(
                abs(
                    (
                        (float(prev.get("t0") or 0.0) + float(prev.get("t1") or 0.0)) / 2.0
                    )
                    - mid
                )
                < 0.22
                for prev in [*words, *extra]
            ):
                continue
            text = str(word.get("text") or "").strip()
            if not text:
                continue
            # The same word already recognized nearby is a second decode of it.
            bare = _bare_word(text)
            if bare and any(
                _bare_word(str(prev.get("text") or "")) == bare
                and abs(float(prev.get("t0") or 0.0) - float(word.get("t0") or 0.0)) < 1.0
                for prev in [*words, *extra]
            ):
                continue
            probability = float(word.get("probability") or 0.0)
            # Crosstalk clicks decode as confident-looking gibberish (חככה).
            if probability and probability < 0.55:
                continue
            if language == "he" and not is_whole_hebrew_word(text):
                continue
            extra.append({**word, "text": text, "speaker": speaker})
    if extra:
        logger.info(
            "recovered %s uncovered words on %s: %s",
            len(extra),
            speaker,
            " ".join(str(word.get("text") or "") for word in extra),
        )
    return [*words, *extra]


def _segment_covers(segments: list[dict[str, Any]], t0: float, t1: float) -> bool:
    mid = (t0 + t1) / 2.0
    for seg in segments:
        s0 = float(seg.get("t0") or 0.0)
        s1 = float(seg.get("t1") or s0)
        if s1 < t0 or s0 > t1:
            continue
        if s0 - 0.05 <= mid <= s1 + 0.05:
            return True
    return False


def _window_rms_samples(samples: Any, t0: float, t1: float, sample_rate: int) -> float:
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32)
    i0 = max(0, int(t0 * sample_rate))
    i1 = min(int(audio.shape[0]), int(t1 * sample_rate))
    if i1 <= i0:
        return 0.0
    chunk = audio[i0:i1]
    return float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0


def recover_live_coverage_gaps(
    segments: list[dict[str, Any]],
    samples_by_speaker: dict[str, Any],
    *,
    model_id: str,
    language: str = DEFAULT_LANGUAGE,
    sample_rate: int = 16_000,
    limit: int = 48,
) -> list[dict[str, Any]]:
    """Re-decode loud windows that never made it into the live transcript.

    A live commit can return no new text on clear speech, and a later energy
    filter can delete a line that was labeled onto the silent leg. Either way
    the recording still has the sentence.
    """
    mixed = samples_by_speaker.get("mixed")
    caller = samples_by_speaker.get("caller")
    agent = samples_by_speaker.get("agent")
    probe = mixed if mixed is not None else caller if caller is not None else agent
    if probe is None:
        return segments
    import numpy as np

    audio = np.asarray(probe, dtype=np.float32)
    if audio.size < sample_rate:
        return segments
    duration = float(audio.shape[0]) / float(sample_rate)
    frame = 0.4
    holes: list[tuple[float, float]] = []
    t = 0.0
    open_at: float | None = None
    while t < duration - 0.2:
        t1 = min(duration, t + frame)
        loud = _window_rms_samples(audio, t, t1, sample_rate) >= 450.0
        covered = _segment_covers(segments, t, t1)
        if loud and not covered:
            if open_at is None:
                open_at = t
        elif open_at is not None:
            if t - open_at >= 0.6:
                holes.append((open_at, t))
            open_at = None
        t = t1
    if open_at is not None and duration - open_at >= 0.6:
        holes.append((open_at, duration))

    windows: list[tuple[float, float]] = []
    for h0, h1 in holes:
        cursor = h0
        while h1 - cursor > 10.0:
            windows.append((cursor, cursor + 8.0))
            cursor += 8.0
        if h1 - cursor >= 0.6:
            windows.append((cursor, h1))
    windows = windows[:limit]

    recovered = [dict(seg) for seg in segments]
    added = 0
    for win0, win1 in windows:
        caller_rms = (
            _window_rms_samples(caller, win0, win1, sample_rate) if caller is not None else 0.0
        )
        agent_rms = (
            _window_rms_samples(agent, win0, win1, sample_rate) if agent is not None else 0.0
        )
        if caller_rms >= agent_rms and caller is not None and caller_rms >= 400.0:
            speaker = "caller"
            source = caller
        elif agent is not None and agent_rms >= 400.0:
            speaker = "agent"
            source = agent
        else:
            speaker = "caller" if caller_rms >= agent_rms else "agent"
            source = mixed if mixed is not None else probe
        heard = _decode_clip(
            source,
            max(0.0, win0 - 0.15),
            min(duration, win1 + 0.25),
            model_id=model_id,
            language=language,
            sample_rate=sample_rate,
        )
        text = " ".join(
            str(word.get("text") or "").strip()
            for word in heard
            if str(word.get("text") or "").strip()
        ).strip()
        if not text or not any("א" <= ch <= "ת" or ch.isalnum() for ch in text):
            continue
        # The previous saved line may already end with the first recovered words.
        prev = ""
        for seg in recovered:
            if float(seg.get("t1") or 0.0) <= win0 + 0.35:
                prev = str(seg.get("text") or "")
        prev_tokens = prev.split()
        text_tokens = text.split()
        overlap = 0
        max_k = min(len(prev_tokens), len(text_tokens), 6)
        for k in range(max_k, 0, -1):
            if prev_tokens[-k:] == text_tokens[:k]:
                overlap = k
                break
        if overlap:
            text = " ".join(text_tokens[overlap:]).strip()
        if not text:
            continue
        t0 = float(heard[0].get("t0") or win0) if heard else win0
        t1 = float(heard[-1].get("t1") or win1) if heard else win1
        recovered.append(
            {
                "speaker": speaker,
                "text": text,
                "t0": max(0.0, t0),
                "t1": max(t0 + 0.2, t1),
                "final": True,
                "source": "gap-recovery",
            }
        )
        added += 1
    if added:
        recovered.sort(
            key=lambda seg: (float(seg.get("t0") or 0.0), float(seg.get("t1") or 0.0))
        )
        logger.info("recovered %d live transcript gaps", added)
    return recovered


def reapply_saved_corrections(
    call_id: str, segments: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Put the user's saved line edits back after a full retranscribe."""
    from server.corrections import list_corrections

    rows = [
        row
        for row in list_corrections(call_id=call_id, limit=500)
        if str(row.get("status") or "") in {"applied", "approved"}
        and str(row.get("after_text") or "").strip()
    ]
    if not rows or not segments:
        return segments
    rows.sort(key=lambda row: float(row.get("t0") or 0.0))
    out = [dict(seg) for seg in segments]
    for row in rows:
        t0 = float(row.get("t0") or 0.0)
        t1 = float(row.get("t1") or t0)
        after = str(row.get("after_text") or "").strip()
        before = str(row.get("before_text") or "").strip()
        best_i = -1
        best_ov = 0.0
        for index, seg in enumerate(out):
            s0 = float(seg.get("t0") or 0.0)
            s1 = float(seg.get("t1") or s0)
            ov = max(0.0, min(s1, t1) - max(s0, t0))
            if ov > best_ov:
                best_ov = ov
                best_i = index
        if best_i < 0 or best_ov < 0.4:
            continue
        current = str(out[best_i].get("text") or "").strip()
        if not current or current == after or after in current:
            continue
        before_tokens = set(before.split())
        current_tokens = set(current.split())
        shared = (
            len(before_tokens & current_tokens) / max(1, len(before_tokens))
            if before_tokens
            else 0.0
        )
        if current != before and shared < 0.45:
            continue
        out[best_i]["text"] = after
        out[best_i]["source"] = "correction"
        out[best_i].pop("loose", None)
    return out


def _words_covering(words: list[dict[str, Any]], t0: float, t1: float) -> list[dict[str, Any]]:
    """Words whose midpoint sits inside the span."""
    covered: list[dict[str, Any]] = []
    for word in words:
        mid = (float(word.get("t0") or 0.0) + float(word.get("t1") or 0.0)) / 2.0
        if t0 - 0.05 <= mid <= t1 + 0.05:
            covered.append(word)
    return covered


def _refine_suspect_words(
    words: list[dict[str, Any]],
    primary: Any,
    echoes: list[Any],
    *,
    model_id: str,
    language: str,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Re-listen to non-words and low-confidence words, including a cleaner copy."""
    from server.asr_enhance import choose_spoken_span, word_is_suspect

    if not words:
        return words
    clusters: list[list[int]] = []
    current: list[int] = []
    for index, word in enumerate(words):
        suspect = word_is_suspect(str(word.get("text") or ""), float(word.get("probability") or 0.0))
        if not suspect:
            if current:
                clusters.append(current)
                current = []
            continue
        if current and float(word.get("t0") or 0.0) - float(words[current[-1]].get("t1") or 0.0) > 0.8:
            clusters.append(current)
            current = []
        current.append(index)
    if current:
        clusters.append(current)

    from server.asr_enhance import is_whole_hebrew_word

    def worst(cluster: list[int]) -> float:
        return min(float(words[index].get("probability") or 0.0) for index in cluster)

    def has_non_word(cluster: list[int]) -> bool:
        return any(
            not is_whole_hebrew_word(str(words[index].get("text") or "")) for index in cluster
        )

    non_words = sorted((cluster for cluster in clusters if has_non_word(cluster)), key=worst)
    weak_words = sorted((cluster for cluster in clusters if not has_non_word(cluster)), key=worst)
    chosen_clusters = non_words[:12] + weak_words[:4]
    replace_at: dict[int, list[dict[str, Any]]] = {}
    for cluster in chosen_clusters:
        first = words[cluster[0]]
        last = words[cluster[-1]]
        span0 = float(first.get("t0") or 0.0)
        span1 = float(last.get("t1") or span0)
        window0 = max(0.0, span0 - 3.0)
        window1 = span1 + 3.0
        alternatives: list[list[dict[str, Any]]] = []
        for audio in [primary, *echoes]:
            heard = _words_covering(_decode_clip(
                audio, window0, window1, model_id=model_id, language=language, sample_rate=sample_rate
            ), span0, span1)
            if heard:
                alternatives.append(heard)
        original = [words[index] for index in cluster]
        picked = choose_spoken_span(original, alternatives)
        if picked is not original:
            replace_at[cluster[0]] = [
                {**word, "speaker": first.get("speaker")} for word in picked
            ]

    rebuilt: list[dict[str, Any]] = []
    skip_until = -1
    cluster_starts = {cluster[0]: cluster for cluster in chosen_clusters}
    for index, word in enumerate(words):
        if index < skip_until:
            continue
        if index in replace_at:
            rebuilt.extend(replace_at[index])
            skip_until = cluster_starts[index][-1] + 1
            continue
        rebuilt.append(word)
    return rebuilt


def _label_two_speakers(texts: dict[str, str]) -> dict[str, str]:
    """Map speaker keys to caller/agent. The inbound IVR leg is the caller."""
    import re

    from server.asr_enhance import maybe_swap_leg_labels

    # Desk greeting "טרוט שלום" marks the Trott agent, even when MixMonitor
    # stored that voice under the file named caller.
    trott = [
        speaker
        for speaker, text in texts.items()
        if re.search(r"טרוט\s+שלום", text or "")
    ]
    if len(trott) == 1 and len(texts) == 2:
        other = next(speaker for speaker in texts if speaker != trott[0])
        return {trott[0]: "agent", other: "caller"}
    outside = [
        speaker
        for speaker, text in texts.items()
        if re.search(r"שהתקשרתם|אנא המתינו", text or "")
    ]
    if len(outside) == 1 and len(texts) == 2:
        other = next(speaker for speaker in texts if speaker != outside[0])
        return {outside[0]: "caller", other: "agent"}
    if "agent" in texts and "caller" in texts and maybe_swap_leg_labels(texts["agent"], texts["caller"]):
        return {"agent": "caller", "caller": "agent"}
    return {}


def retranscribe_call(call_id: str, *, language: str = DEFAULT_LANGUAGE) -> dict[str, Any]:
    """
    Re-run Whisper+enhance on local catalog audio.

    Prefers separate caller/agent legs (real speaker separation). Falls back to mixed.
    A call marked as a verified gold standard keeps its corrected transcript.
    """
    from server.asr_score import is_gold_call

    if is_gold_call(call_id):
        raise RuntimeError("השיחה מסומנת כתקן זהב. התמלול המתוקן לא יוחלף.")
    set_retranscribe_progress(
        call_id, percent=2, message="מכין הקלטות…", status="running"
    )
    try:
        return _retranscribe_call_body(call_id, language=language)
    except Exception as exc:
        set_retranscribe_progress(
            call_id,
            percent=100,
            message=str(exc)[:160] or "תמלול מחדש נכשל",
            status="error",
        )
        raise


def _retranscribe_call_body(call_id: str, *, language: str = DEFAULT_LANGUAGE) -> dict[str, Any]:
    from server.asr_enhance import (
        build_initial_prompt,
        crm_lexicon,
        domain_lexicon,
    )
    from server.voice_catalog import (
        align_to_reference,
        assign_speakers_by_energy,
        assign_speakers_by_signature,
        single_recording_speaker,
        audio_path,
        drop_background_voices,
        prefer_clearer_overlap,
        bridge_dual_legs,
        bridge_partner,
        collapse_laughter,
        group_words_into_turns,
        share_voice_over_voice,
        split_quiet_echoes,
        load_manifest,
        materialize_bridged_dual_legs,
        partition_legs,
        read_wav_f32,
        repair_truncated_mix,
        save_manifest,
        save_segments,
    )

    repair_truncated_mix(call_id)
    man = load_manifest(call_id)
    phone = (man.get("caller") or man.get("source_phone") or "").strip()
    lexicon = list(
        dict.fromkeys(
            [
                *domain_lexicon(),
                *crm_lexicon(phone),
                "אטפל",
                "אליזבת",
                "Enginirike",
                "אינג'ינירייק",
            ]
        )
    )
    from server.asr_enhance import OPENING_SECONDS, is_desk_opener_call, known_party, repair_known_intro

    party_name, party_company = known_party(phone)
    if party_company and party_company not in lexicon:
        lexicon.insert(0, party_company)
    if party_name and party_name not in lexicon:
        lexicon.insert(0, party_name)

    # Desk channel answering (outside or internal) — ~95% open with "טרוט שלום".
    desk_opener = is_desk_opener_call(
        channel=str(man.get("channel") or ""),
        caller=str(man.get("caller") or man.get("source_phone") or ""),
        connected_line=str(man.get("connected_line") or ""),
    )

    set_retranscribe_progress(call_id, percent=8, message="מאתר ערוצי שיחה…")
    from server.voice_catalog import empty_recorded_side_leg, save_manifest

    # MixMonitor wrote a zero-byte caller side → never hunt foreign catalogs via
    # bridge_partner. dual_legs still needs Linkedid/identity proof inside
    # voice_catalog (mix-only catalogs without a caller file are OK).
    if empty_recorded_side_leg(call_id, "caller") and not man.get("missing_caller_leg"):
        man = {**man, "missing_caller_leg": True}
        save_manifest(call_id, man)
        logger.info(
            "retranscribe %s: empty caller leg — partner glue disabled",
            call_id,
        )
    keepers, echoes = partition_legs(call_id)
    if not keepers:
        mixed = audio_path(call_id, "mixed")
        if mixed is None or not mixed.exists():
            raise FileNotFoundError(f"no local audio for call {call_id}")
        keepers = [("mixed", mixed)]
    # No soft-fallback to a nearby catalog; bridging is identity/Linkedid gated.
    dual = bridge_dual_legs(call_id) if len(keepers) == 1 else None
    partner = None if dual else (bridge_partner(call_id) if len(keepers) == 1 else None)

    sources: list[dict[str, Any]] = []
    if dual is not None:
        # One-sided local file: transcribe the sibling's clean mono legs.
        set_retranscribe_progress(
            call_id,
            percent=12,
            message=f"מגשר לשיחה הפנימית · {dual.get('call_id')}",
        )
        bridged_audio = materialize_bridged_dual_legs(call_id, dual)
        if bridged_audio:
            man = {**man, "audio": {**(man.get("audio") or {}), **bridged_audio}}
            save_manifest(call_id, man)
        mixed_samples, mixed_rate = read_wav_f32(dual["mixed_path"])
        offset = float(dual["offset_s"])
        for leg in dual["legs"]:
            samples, rate = read_wav_f32(leg["path"])
            local_leg = audio_path(call_id, leg["kind"])
            sources.append(
                {
                    "speaker": leg["kind"],
                    "path": local_leg if local_leg is not None else leg["path"],
                    "samples": align_to_reference(
                        samples, offset_s=offset, sample_rate=rate or mixed_rate
                    ),
                    "echoes": [mixed_samples],
                    "offset_s": offset,
                    "rate": rate or mixed_rate,
                }
            )
    else:
        for kind, path in keepers:
            samples, rate = read_wav_f32(path)
            echo_samples = []
            for _echo_kind, echo_path in echoes:
                echo_audio, _echo_rate = read_wav_f32(echo_path)
                echo_samples.append(echo_audio)
            sources.append(
                {
                    "speaker": kind,
                    "path": path,
                    "samples": samples,
                    "echoes": echo_samples,
                    "offset_s": 0.0,
                    "rate": rate,
                }
            )
        if partner is not None:
            samples, rate = read_wav_f32(partner["path"])
            other = "agent" if keepers[0][0] != "agent" else "caller"
            sources.append(
                {
                    "speaker": other,
                    "path": partner["path"],
                    "samples": align_to_reference(
                        samples, offset_s=float(partner["offset_s"]), sample_rate=rate
                    ),
                    "echoes": [],
                    "offset_s": float(partner["offset_s"]),
                    "rate": rate,
                }
            )

    leg_results: dict[str, dict[str, Any]] = {}
    total_ms = 0.0
    total_audio = 0.0
    model_id = ""
    prompt = ""
    words: list[dict[str, Any]] = []
    timeline_text: dict[str, str] = {}
    sample_rate = 16_000
    leg_count = max(1, len(sources))
    for index, source in enumerate(sources):
        set_retranscribe_progress(
            call_id,
            percent=15 + (index * 55 / leg_count),
            message=f"מתמלל ערוץ {index + 1}/{leg_count}…",
        )
        leg_prompt = build_initial_prompt(
            language=language,
            customer_name=party_name,
            company=party_company,
            known_terms=lexicon,
            desk_opener=desk_opener,
        )
        result = transcribe_file(
            source["path"],
            language=language,
            lexicon=lexicon,
            initial_prompt=leg_prompt,
        )
        leg_results[source["speaker"]] = result
        dur = float(result.get("audio_seconds") or 0.0)
        if dur <= 0 and source["samples"].size:
            dur = float(source["samples"].size) / float(source["rate"] or sample_rate)
            result["audio_seconds"] = dur
        total_ms += float(result.get("processing_ms") or 0.0)
        total_audio = max(total_audio, dur)
        model_id = str(result.get("model") or model_id)
        prompt = str(result.get("initial_prompt") or prompt)
        sample_rate = int(source["rate"] or sample_rate)
        leg_words = list(result.get("words") or [])
        if not leg_words:
            for seg in result.get("segments") or []:
                seg_text = (seg.get("text") or "").strip()
                if seg_text:
                    leg_words.append(
                        {
                            "text": seg_text,
                            "t0": float(seg.get("t0") or 0.0),
                            "t1": float(seg.get("t1") or 0.0),
                            "probability": 1.0,
                        }
                    )
        offset = float(source["offset_s"])
        shifted = []
        for word in leg_words:
            t0 = float(word.get("t0") or 0.0) + offset
            t1 = float(word.get("t1") or t0) + offset
            if t1 < 0:
                continue
            shifted.append({**word, "t0": t0, "t1": t1, "speaker": source["speaker"]})
        # Role labels use only speech that falls on this call's timeline, so a
        # trunk IVR recorded before we joined cannot force the wrong side.
        timeline_text[source["speaker"]] = " ".join(
            str(word.get("text") or "").strip()
            for word in shifted
            if float(word.get("t0") or 0.0) >= 0 and (word.get("text") or "").strip()
        ).strip()
        # With clean dual mono legs, mixed "echo" audio contains the other
        # speaker and refine must not re-listen to it — that was eating ~1s
        # lead-ins and rewriting words onto the wrong side.
        refine_echoes = [] if len(sources) > 1 else list(source.get("echoes") or [])
        refined = _refine_suspect_words(
            shifted,
            source["samples"],
            refine_echoes,
            model_id=model_id or MODEL,
            language=language,
            sample_rate=sample_rate,
        )
        refined = _recover_uncovered_words(
            refined,
            source["samples"],
            speaker=source["speaker"],
            model_id=model_id or MODEL,
            language=language,
            sample_rate=sample_rate,
        )

        def _opening(t0: float, t1: float) -> list[dict[str, Any]]:
            return _decode_clip(
                source["samples"],
                t0,
                t1,
                model_id=model_id or MODEL,
                language=language,
                sample_rate=sample_rate,
            )

        refined = recover_dropped_openings(refined, _opening)
        words.extend(refined)

    set_retranscribe_progress(call_id, percent=78, message="מפריד דוברים ומלטש תמליל…")
    leg_audio = {source["speaker"]: source["samples"] for source in sources}
    distinct_legs = {"caller", "agent"} <= set(leg_audio)
    if not distinct_legs and len(leg_audio) == 1:
        only_kind = next(iter(leg_audio))
        recorded_side = single_recording_speaker(only_kind, desk=desk_opener)
        if recorded_side:
            # The PBX kept one side. Pitch must not invent the other person.
            logger.info(
                "retranscribe %s: one recorded side (%s) → %s",
                call_id,
                only_kind,
                recorded_side,
            )
            for word in words:
                word["speaker"] = recorded_side
        else:
            mixed_audio = next(iter(leg_audio.values()))
            words = assign_speakers_by_signature(
                words, mixed_audio, sample_rate=sample_rate
            )
    if distinct_legs:
        words = assign_speakers_by_energy(words, leg_audio, sample_rate=sample_rate)
        words = prefer_clearer_overlap(words)
        words = drop_background_voices(words, leg_audio, sample_rate=sample_rate)
    from server.asr_train.inference import active_adapter_path

    turns = group_words_into_turns(words, keep_repeats=bool(active_adapter_path()))
    if distinct_legs:
        turns = share_voice_over_voice(turns, leg_audio, sample_rate=sample_rate)
        turns = split_quiet_echoes(turns, leg_audio, sample_rate=sample_rate)
    speaker_text = {
        speaker: text
        for speaker, text in timeline_text.items()
        if text
    } or {
        speaker: (result.get("text") or "").strip()
        for speaker, result in leg_results.items()
        if (result.get("text") or "").strip()
    }
    relabel = _label_two_speakers(speaker_text)
    if relabel:
        logger.info("retranscribe relabeled speakers for %s: %s", call_id, relabel)
        for turn in turns:
            turn["speaker"] = relabel.get(turn["speaker"], turn["speaker"])

    try:
        from server.asr_enhance import (
            enhance_transcript,
            polish_segments_with_context,
            retroactive_name_repair,
        )

        for turn in turns:
            turn["text"] = repair_known_intro(
                enhance_transcript(
                    turn["text"], language=language, use_bert=False, lexicon=lexicon,
                    opening=float(turn.get("t0") or 0.0) < OPENING_SECONDS,
                ),
                name=party_name,
                company=party_company,
                opening=float(turn.get("t0") or 0.0) < OPENING_SECONDS,
            )
        if turns and _context_polish_enabled():
            turns = polish_segments_with_context(turns, language=language)
        turns = retroactive_name_repair(turns, extra_terms=lexicon)
        for turn in turns:
            turn["text"] = repair_known_intro(
                turn.get("text") or "",
                name=party_name,
                company=party_company,
                opening=float(turn.get("t0") or 0.0) < OPENING_SECONDS,
            )
    except Exception:
        logger.debug("turn polish failed", exc_info=True)

    from server.voice_catalog import drop_unvoiced_laughter

    laugh_audio: dict[str, Any] = {}
    for source in sources:
        spk = str(source.get("speaker") or "mixed")
        if relabel:
            spk = relabel.get(spk, spk)
        laugh_audio[spk] = source["samples"]

    segments: list[dict[str, Any]] = []
    for turn in turns:
        turn_text = repair_known_intro(
            collapse_laughter((turn.get("text") or "").strip()),
            name=party_name,
            company=party_company,
            opening=float(turn.get("t0") or 0.0) < OPENING_SECONDS,
        )
        turn_speaker = str(turn.get("speaker") or "mixed")
        turn_text = drop_unvoiced_laughter(
            turn_text,
            laugh_audio.get(turn_speaker, laugh_audio.get("mixed")),
            float(turn.get("t0") or 0.0),
            float(turn.get("t1") or 0.0),
            sample_rate=sample_rate,
        )
        if not any("א" <= char <= "ת" or char.isalnum() for char in turn_text):
            continue
        from server.sentence_scores import asr_fields_from_words

        saved = {
            "speaker": turn.get("speaker") or "mixed",
            "text": turn_text,
            "t0": float(turn.get("t0") or 0.0),
            "t1": float(turn.get("t1") or 0.0),
            "final": True,
            "source": "retranscribe",
        }
        saved.update(asr_fields_from_words(turn.get("asr_words")))
        if turn.get("asr_confidence") is not None and "asr_confidence" not in saved:
            saved["asr_confidence"] = float(turn.get("asr_confidence") or 0.0)
            if turn.get("asr_confidence_mean") is not None:
                saved["asr_confidence_mean"] = float(turn.get("asr_confidence_mean") or 0.0)
        segments.append(saved)
    if not segments:
        # No word times: keep one block per leg so the call is not blank.
        for speaker, result in leg_results.items():
            text = repair_known_intro(
                (result.get("text") or "").strip(),
                name=party_name,
                company=party_company,
            )
            if not text:
                continue
            from server.sentence_scores import asr_fields_from_words

            fallback = {
                "speaker": relabel.get(speaker, speaker),
                "text": text,
                "t0": 0.0,
                "t1": float(result.get("audio_seconds") or 0.0),
                "final": True,
                "source": "retranscribe",
            }
            fallback.update(asr_fields_from_words(result.get("words")))
            segments.append(fallback)
    segments.sort(key=lambda s: (float(s.get("t0") or 0.0), s.get("speaker") or ""))
    try:
        from server.asr_enhance import drop_noise_hallucinations

        samples_by: dict[str, Any] = {}
        for source in sources:
            spk = str(source.get("speaker") or "mixed")
            if relabel:
                spk = relabel.get(spk, spk)
            samples_by[spk] = source["samples"]
        if "mixed" not in samples_by and sources:
            # Prefer an explicit mixed source; else keep first leg as fallback.
            for source in sources:
                if source.get("speaker") == "mixed":
                    samples_by["mixed"] = source["samples"]
                    break
        before_n = len(segments)
        segments = drop_noise_hallucinations(
            segments,
            samples_by_speaker=samples_by,
            sample_rate=sample_rate,
        )
        if len(segments) < before_n:
            logger.info(
                "dropped %d noise/hallucination segments for %s",
                before_n - len(segments),
                call_id,
            )
    except Exception:
        logger.debug("noise hallucination filter failed", exc_info=True)
    try:
        segments = recheck_laughter_turns(
            segments,
            samples_by,
            model_id=model_id or MODEL,
            language=language,
            sample_rate=sample_rate,
        )
    except Exception:
        logger.debug("laughter recheck failed", exc_info=True)
    try:
        mixed_samples = samples_by.get("mixed")
        if mixed_samples is None:
            mixed_path = audio_path(call_id, "mixed")
            if mixed_path is not None and mixed_path.exists():
                mixed_samples, _mixed_rate = read_wav_f32(mixed_path)
        segments = repair_opening_name_from_mix(
            segments,
            mixed_samples,
            model_id=model_id or MODEL,
            language=language,
            sample_rate=sample_rate,
        )
    except Exception:
        logger.debug("opening name recheck failed", exc_info=True)
    try:
        from server.asr_enhance import mark_loose_context

        set_retranscribe_progress(call_id, percent=92, message="בודק קונטקסט…")
        relisten = None
        try:
            relisten = context_relisten_fn(
                samples_by,
                model_id=model_id or MODEL,
                language=language,
                sample_rate=sample_rate,
            )
        except Exception:
            logger.debug("retranscribe context relisten setup failed", exc_info=True)
        segments = mark_loose_context(
            segments,
            language=language,
            lexicon=lexicon,
            relisten_fn=relisten,
        )
    except Exception:
        logger.debug("loose context marks failed", exc_info=True)
    try:
        from server.sentence_scores import attach_consistency_scores

        segments = attach_consistency_scores(segments, lexicon=lexicon)
    except Exception:
        logger.debug("sentence consistency scores failed", exc_info=True)
    segments.sort(key=lambda seg: (float(seg.get("t0") or 0.0), float(seg.get("t1") or 0.0)))
    labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
    text = "\n".join(
        f"{labels.get(seg.get('speaker') or '', seg.get('speaker') or '')}: {seg.get('text') or ''}".strip()
        for seg in segments
        if (seg.get("text") or "").strip()
    ).strip()
    if not text:
        raise RuntimeError("retranscribe produced empty transcript")

    from server.voice_catalog import cover_segment_windows, split_long_segments

    segments = cover_segment_windows(split_long_segments(segments))
    try:
        from server.sentence_scores import attach_consistency_scores, refresh_segment_asr

        segments = [refresh_segment_asr(seg) for seg in segments]
        segments = attach_consistency_scores(segments, lexicon=lexicon)
    except Exception:
        logger.debug("sentence scores after split failed", exc_info=True)
    segments.sort(key=lambda seg: (float(seg.get("t0") or 0.0), float(seg.get("t1") or 0.0)))
    try:
        segments = reapply_saved_corrections(call_id, segments)
        labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
        text = "\n".join(
            f"{labels.get(seg.get('speaker') or '', seg.get('speaker') or '')}: {seg.get('text') or ''}".strip()
            for seg in segments
            if (seg.get("text") or "").strip()
        ).strip() or text
    except Exception:
        logger.debug("reapply corrections after retranscribe failed", exc_info=True)
    try:
        from server.foreign_speech import apply_foreign_recovery, transcript_from_segments

        set_retranscribe_progress(call_id, percent=94, message="בודק אם השיחה ברוסית…")
        segments, foreign_meta = apply_foreign_recovery(call_id, segments)
        if foreign_meta:
            text = transcript_from_segments(segments) or text
            man.update(foreign_meta)
            set_retranscribe_progress(call_id, percent=96, message="מתרגם מרוסית לעברית…")
    except Exception:
        logger.debug("Russian recovery after retranscribe failed", exc_info=True)
    save_segments(call_id, segments)
    speakers = sorted({str(s.get("speaker")) for s in segments if s.get("speaker")})
    # Re-read so a concurrent collapse_saved_bridge `duplicate_of` is preserved.
    fresh = load_manifest(call_id) or {}
    duplicate_of = str(
        fresh.get("duplicate_of") or man.get("duplicate_of") or ""
    ).strip()
    man = {
        **fresh,
        **man,
        "text": text,
        "speakers": speakers,
        "retranscribed_at": datetime.now(timezone.utc).isoformat(),
        "asr": {
            "model": model_id,
            "processing_ms": total_ms,
            "audio_seconds": total_audio,
            "initial_prompt": prompt,
            "desk_opener": bool(desk_opener),
            "mode": "dual-leg" if len(sources) > 1 else sources[0]["speaker"],
            "legs_swapped": bool(relabel),
            "bridge_partner": (
                dual.get("call_id")
                if dual
                else (partner.get("call_id") if partner else "")
            ),
            "bridge_mode": "dual-legs" if dual else ("partner" if partner else "local"),
        },
    }
    if duplicate_of:
        man["duplicate_of"] = duplicate_of
    save_manifest(call_id, man)

    try:
        from server.crm import delete_call, save_analyzed_call
        from server.voice_catalog import collapse_saved_bridge

        # Audio is final now — collapse the anonymous SIP-* twin if present.
        decision = collapse_saved_bridge(call_id)
        if decision and decision.get("drop") == call_id:
            delete_call(call_id)
            logger.info(
                "retranscribe skipped CRM for duplicate bridge %s (kept %s)",
                call_id,
                decision.get("keep"),
            )
            set_retranscribe_progress(
                call_id, percent=100, message="תמלול מחדש הושלם", status="done"
            )
            return {
                "call_id": call_id,
                "text": text,
                "segments": segments,
                "audio": man.get("audio") or {},
                "manifest": man,
                "speakers": speakers,
                "processing_ms": total_ms,
                "audio_seconds": total_audio,
                "model": model_id,
                "initial_prompt": prompt,
                "duplicate_of": decision.get("keep"),
            }
        if decision and decision.get("drop"):
            delete_call(decision["drop"])
            logger.info(
                "retranscribe dropped duplicate bridge %s (kept %s)",
                decision["drop"],
                call_id,
            )
        if duplicate_of:
            delete_call(call_id)
            logger.info(
                "retranscribe skipped CRM for marked duplicate %s (kept %s)",
                call_id,
                duplicate_of,
            )
        else:
            save_analyzed_call(
                call_id=call_id,
                started_at=man.get("started_at")
                or datetime.now(timezone.utc).isoformat(),
                ended_at=man.get("retranscribed_at")
                or datetime.now(timezone.utc).isoformat(),
                extension=man.get("connected_line") or "",
                source_phone=phone,
                channel=man.get("channel") or "",
                uniqueid=man.get("uniqueid") or call_id,
                transcript=text,
                summary="",
                language=language,
                speakers=speakers,
                audio=man.get("audio") or {},
                segments=segments,
                connected_line=str(man.get("connected_line") or ""),
            )
    except Exception:
        logger.debug("CRM update after retranscribe failed", exc_info=True)

    try:
        from server.storage import archive_call_after_ready

        archived = archive_call_after_ready(call_id)
        if archived.get("moved") and archived.get("storage_path"):
            man["storage_path"] = archived["storage_path"]
            if archived.get("audio"):
                man["audio"] = archived["audio"]
    except Exception:
        logger.debug("archive after retranscribe failed", exc_info=True)

    set_retranscribe_progress(
        call_id, percent=100, message="תמלול מחדש הושלם", status="done"
    )
    return {
        "call_id": call_id,
        "text": text,
        "segments": segments,
        "audio": man.get("audio") or {},
        "manifest": man,
        "speakers": speakers,
        "processing_ms": total_ms,
        "audio_seconds": total_audio,
        "model": model_id,
        "initial_prompt": prompt,
    }


def _base_text(
    samples: Any,
    t0: float,
    t1: float,
    *,
    model_id: str,
    language: str,
    sample_rate: int = 16_000,
) -> str:
    """Decode a window with the base model, without word timestamps.

    Word timestamps on a short clip can return no text even when the clip
    contains speech, so this reads the plain transcript.
    """
    import numpy as np

    from server.mlx_gpu import mlx_transcribe

    audio = np.asarray(samples)
    i0 = max(0, int(float(t0) * sample_rate))
    i1 = min(int(audio.shape[0]), int(float(t1) * sample_rate))
    if i1 - i0 < sample_rate // 4:
        return ""
    clip = audio[i0:i1].astype("float32") / 32768.0
    result = mlx_transcribe(
        clip,
        path_or_hf_repo=model_id,
        language=language if language != "auto" else None,
        verbose=False,
        condition_on_previous_text=False,
    )
    text = str((result or {}).get("text") or "")
    text = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    return " ".join(text.split())


def _has_laughter(text: str) -> bool:
    from server.voice_catalog import _LAUGH_RUN, _LAUGH_TOKEN

    raw = text or ""
    if "(צחוק)" in raw or _LAUGH_RUN.search(raw) or _LAUGH_TOKEN.search(raw):
        return True
    return bool(re.search(r"(?<![\u0590-\u05FF])ח{3,}(?![\u0590-\u05FF])", raw))


def recheck_laughter_turns(
    segments: list[dict[str, Any]],
    samples_by_speaker: dict[str, Any],
    *,
    model_id: str,
    language: str = "he",
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Replace a short turn written as laughter when a second listen hears words.

    A voiced phrase such as "תודה רבה" can be written as "חיכנך. חחח".
    Pitch alone keeps that text, because the phrase has a voice. Listening
    again with the base model, over a window that includes the whole phrase,
    recovers the words. Laughter that the second listen also hears as laughter
    stays.
    """
    from server.voice_catalog import _median_f0

    out: list[dict[str, Any]] = []
    ordered = list(segments)
    for index, seg in enumerate(ordered):
        text = str(seg.get("text") or "")
        t0 = float(seg.get("t0") or 0.0)
        t1 = float(seg.get("t1") or t0)
        speaker = str(seg.get("speaker") or "mixed")
        samples = samples_by_speaker.get(speaker)
        if samples is None:
            samples = samples_by_speaker.get("mixed")
        if (
            not _has_laughter(text)
            and samples is not None
            and 0 < t1 - t0 <= 1.0
            and len(text.split()) <= 2
        ):
            # A short burst with no voice can be written as a word such as "כן".
            # If listening to that burst hears laughter, and the burst has no
            # pitch, the word was not spoken.
            import numpy as np

            unvoiced = _median_f0(np.asarray(samples), t0, t1, sample_rate) is None
            if unvoiced:
                try:
                    burst = _base_text(
                        samples,
                        max(0.0, t0 - 0.6),
                        t1 + 0.6,
                        model_id=model_id,
                        language=language,
                        sample_rate=sample_rate,
                    )
                except Exception:
                    burst = ""
                if burst and _has_laughter(burst):
                    logger.info("unvoiced burst %.2f-%.2f %r dropped; second listen %r", t0, t1, text, burst)
                    continue
        if _has_laughter(text) and t1 - t0 > 3.0 and samples is not None:
            # A longer turn can carry "חחח" between real words. Keep the words
            # and remove the laughter token when listening again does not hear laughter.
            try:
                again = _base_text(
                    samples,
                    t0,
                    t1,
                    model_id=model_id,
                    language=language,
                    sample_rate=sample_rate,
                )
            except Exception:
                again = ""
            if not _has_laughter(again):
                from server.voice_catalog import _LAUGH_RUN, _LAUGH_TOKEN

                cleaned = text.replace("(צחוק)", " ")
                cleaned = _LAUGH_RUN.sub(" ", cleaned)
                cleaned = _LAUGH_TOKEN.sub(" ", cleaned)
                cleaned = re.sub(r"(?<![\u0590-\u05FF])ח{3,}(?![\u0590-\u05FF])", " ", cleaned)
                cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
                cleaned = re.sub(r"([.,!?;:])(?:\s*[.,!?;:])+", r"\1", cleaned)
                cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
                if any("א" <= char <= "ת" or char.isalnum() for char in cleaned):
                    copied = {key: value for key, value in seg.items() if key != "loose"}
                    copied["text"] = cleaned
                    out.append(copied)
                    continue
        if not _has_laughter(text) or t1 - t0 > 3.0:
            out.append(seg)
            continue
        if samples is None:
            out.append(seg)
            continue
        window0 = max(0.0, t0 - 3.0)
        window1 = t1 + 3.0
        for other in ordered:
            if other is seg or str(other.get("speaker") or "mixed") != speaker:
                continue
            other_t0 = float(other.get("t0") or 0.0)
            other_t1 = float(other.get("t1") or other_t0)
            if other_t1 <= t0:
                window0 = max(window0, other_t1)
            elif other_t0 >= t1:
                window1 = min(window1, other_t0)
        # Listen over more than one window and keep the reading they agree on,
        # so one unstable decode cannot replace the turn with another guess.
        readings: list[str] = []
        windows = [
            (window0, window1),
            (max(window0, t0 - 1.0), min(window1, t1 + 1.0)),
            (max(window0, t0 - 0.6), min(window1, t1 + 1.6)),
        ]
        try:
            for start, stop in windows:
                reading = _base_text(
                    samples,
                    start,
                    stop,
                    model_id=model_id,
                    language=language,
                    sample_rate=sample_rate,
                )
                if reading:
                    readings.append(reading)
        except Exception:
            logger.debug("laughter recheck failed", exc_info=True)
            out.append(seg)
            continue
        heard = ""
        if readings:
            from collections import Counter

            counts = Counter(readings)
            best, votes = counts.most_common(1)[0]
            if votes >= 2 or len(readings) == 1:
                heard = best
        if (
            heard
            and not _has_laughter(heard)
            and any("א" <= char <= "ת" for char in heard)
            and heard.strip(" .,!?") not in {"...", "…"}
        ):
            logger.info("laughter recheck %.2f-%.2f %r -> %r", t0, t1, text, heard)
            copied = {key: value for key, value in seg.items() if key != "loose"}
            copied["text"] = heard
            out.append(copied)
            continue
        out.append(seg)
    return out


def _name_key(text: str) -> str:
    return re.sub(r"[^\u0590-\u05FF]", "", text or "")


def repair_opening_name_from_mix(
    segments: list[dict[str, Any]],
    mixed_samples: Any,
    *,
    model_id: str,
    language: str = "he",
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Correct a misheard name in the opening when the mixed recording and the rest of the call agree.

    "אופק זה שוב וידאו" was the caller channel's reading. The mixed recording
    from the start of the call reads "אופק זה שוב עידו", and עידו is said again
    later in the same call.
    """
    from difflib import SequenceMatcher

    if mixed_samples is None or not segments:
        return segments
    opening = [seg for seg in segments if float(seg.get("t0") or 0.0) < 6.0]
    if not opening:
        return segments
    later_counts: dict[str, int] = {}
    for seg in segments:
        if float(seg.get("t0") or 0.0) < 10.0:
            continue
        for token in str(seg.get("text") or "").split():
            key = _name_key(token)
            if len(key) >= 3:
                later_counts[key] = later_counts.get(key, 0) + 1
    if not later_counts:
        return segments
    # Stay inside the opening phrase. Including the burst a little later makes
    # the mixed decode join "שוב עידו" into "שובידו".
    phrase_end = max(
        (float(seg.get("t1") or 0.0) for seg in opening if float(seg.get("t1") or 0.0) <= 3.5),
        default=3.0,
    )
    try:
        heard = _base_text(
            mixed_samples,
            0.0,
            min(max(phrase_end + 0.6, 3.0), 3.5),
            model_id=model_id,
            language=language,
            sample_rate=sample_rate,
        )
    except Exception:
        logger.debug("opening name recheck failed", exc_info=True)
        return segments
    heard_tokens = [_name_key(token) for token in heard.split()]
    heard_tokens = [token for token in heard_tokens if token]
    if not heard_tokens:
        return segments

    changed: dict[int, dict[str, Any]] = {}
    for seg in opening:
        tokens = str(seg.get("text") or "").split()
        keys = [_name_key(token) for token in tokens]
        matcher = SequenceMatcher(None, keys, heard_tokens, autojunk=False)
        new_tokens = list(tokens)
        replaced = False
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace" or i2 - i1 != 1 or j2 - j1 != 1:
                continue
            source = keys[i1]
            target = heard_tokens[j1]
            if not source or source == target or len(target) < 3:
                continue
            if later_counts.get(target, 0) < 2:
                continue
            if SequenceMatcher(None, source, target).ratio() < 0.6:
                continue
            trail = re.search(r"[.,!?;:]+$", tokens[i1])
            new_tokens[i1] = target + (trail.group(0) if trail else "")
            replaced = True
        if replaced:
            copied = {key: value for key, value in seg.items() if key != "loose"}
            copied["text"] = " ".join(new_tokens)
            changed[id(seg)] = copied
            logger.info("opening name %r -> %r", seg.get("text"), copied["text"])
    return [changed.get(id(seg), seg) for seg in segments]


def context_relisten_fn(
    samples_by_speaker: dict[str, Any] | None,
    *,
    model_id: str,
    language: str,
    sample_rate: int = 16_000,
):
    """Re-decode a short speaker window for a marked span. Empty when audio is missing."""
    samples_by_speaker = samples_by_speaker or {}

    def relisten(segment: dict, _quote: str) -> list[str]:
        speaker = str(segment.get("speaker") or "mixed")
        samples = samples_by_speaker.get(speaker)
        if samples is None:
            samples = samples_by_speaker.get("mixed")
        if samples is None:
            return []
        t0 = float(segment.get("t0") or 0.0)
        t1 = float(segment.get("t1") or t0)
        window0 = max(0.0, t0 - 0.2)
        window1 = max(t1 + 0.25, window0 + 0.7)
        heard = _decode_clip(
            samples,
            window0,
            window1,
            model_id=model_id,
            language=language,
            sample_rate=sample_rate,
        )
        texts: list[str] = []
        for word in heard:
            text = str(word.get("text") or "").strip()
            if text and text not in texts:
                texts.append(text)
        joined = " ".join(texts).strip()
        if joined and joined not in texts:
            texts.append(joined)
        return texts

    return relisten


def _samples_from_audio_paths(audio_by: dict[str, Path]) -> dict[str, Any]:
    from server.voice_catalog import read_wav_f32

    loaded: dict[str, Any] = {}
    for kind, path in audio_by.items():
        try:
            samples, _rate = read_wav_f32(path)
        except Exception:
            logger.debug("could not read %s for context relisten", path, exc_info=True)
            continue
        if samples.size:
            loaded[str(kind)] = samples
    return loaded


def mark_call_loose_context(
    call_id: str, *, language: str = DEFAULT_LANGUAGE
) -> dict[str, Any]:
    """Mark loose words on a saved transcript. The heard text stays put."""
    from server.asr_enhance import (
        crm_lexicon,
        domain_lexicon,
        drop_noise_hallucinations,
        mark_loose_context,
    )
    from server.config import ROOT
    from server.voice_catalog import load_manifest, load_segments, save_segments

    segments = load_segments(call_id)
    if not segments:
        raise FileNotFoundError(f"no transcript for call {call_id}")
    audio_by: dict[str, Path] = {}
    try:
        man = load_manifest(call_id) or {}
        for kind, rel in (man.get("audio") or {}).items():
            if not rel:
                continue
            path = Path(str(rel))
            if not path.is_absolute():
                path = ROOT / path
            if path.is_file():
                audio_by[str(kind)] = path
        # Prefer absolute storage_path legs when archived.
        storage = Path(str(man.get("storage_path") or ""))
        if storage.is_dir():
            for kind in ("mixed", "caller", "agent"):
                wav = storage / f"{kind}.wav"
                if wav.is_file():
                    audio_by[kind] = wav
        segments = drop_noise_hallucinations(
            segments, audio_by_speaker=audio_by or None
        )
    except Exception:
        logger.debug("noise filter before loose marks failed", exc_info=True)
    man = load_manifest(call_id) or {}
    phone = (man.get("caller") or man.get("source_phone") or "").strip()
    lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
    originals = [(seg.get("text") or "") for seg in segments]
    creds = load_credentials()
    model_id = creds.get("model", MODEL)
    relisten = None
    try:
        samples = _samples_from_audio_paths(audio_by)
        if samples:
            relisten = context_relisten_fn(
                samples, model_id=model_id, language=language
            )
    except Exception:
        logger.debug("context relisten setup failed", exc_info=True)
        relisten = None
    marked = mark_loose_context(
        segments,
        language=language,
        lexicon=lexicon,
        relisten_fn=relisten,
    )
    for seg, text in zip(marked, originals):
        seg["text"] = text
    from server.voice_catalog import without_reviewed_loose

    marked = without_reviewed_loose(marked)
    try:
        from server.sentence_scores import attach_consistency_scores

        marked = attach_consistency_scores(marked, lexicon=lexicon)
        for seg, text in zip(marked, originals):
            seg["text"] = text
    except Exception:
        logger.debug("sentence consistency after context marks failed", exc_info=True)
    save_segments(call_id, marked)
    loose_count = sum(len(seg.get("loose") or []) for seg in marked)
    return {"call_id": call_id, "segments": marked, "loose_count": loose_count}


def _fallback_summary(transcript: str, language: str) -> str:
    text = (transcript or "").strip()
    if not text:
        if language == "he":
            return "לא זוהתה דיבור בשיחה."
        return "No speech detected on the call."
    preview = text[:280]
    if language == "he":
        return f"סיכום אוטומטי: {preview}"
    return f"Auto summary: {preview}"


def _is_llm_summary(summary: str) -> bool:
    """True when summary looks like a real Gemini/LLM write-up (not transcript fallback)."""
    text = (summary or "").strip()
    if not text:
        return False
    low = text.lower()
    if text.startswith("סיכום אוטומטי") or low.startswith("auto summary:"):
        return False
    return True


def _normalize_three_line_summary(text: str, language: str = "he") -> str:
    """Keep one line for the problem, one for the solution, one for the sentiment."""
    lines = [ln.strip(" -•\t") for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) <= 1:
        # Model sometimes returns one paragraph — split on sentence ends.
        parts = re.split(r"(?<=[.!?؟。])\s+", (text or "").strip())
        lines = [p.strip(" -•\t") for p in parts if p.strip()]
    labels = _SUMMARY_LABELS.get(language, _SUMMARY_LABELS["en"])
    missing = "לא צוין." if language == "he" else "Not stated."
    if language == "ar":
        missing = "غير مذكور."
    out: list[str] = []
    for index, label in enumerate(labels):
        body = lines[index] if index < len(lines) else ""
        body = _SUMMARY_LABEL_RE.sub("", body).strip()
        body = re.sub(r"\s+", " ", body)
        out.append(f"{label}: {body or missing}")
    return "\n".join(out)


def _gemini_summarize(
    transcript: str,
    *,
    system: str,
    api_key: str,
    model: str,
) -> str:
    import httpx

    model_id = (model or DEFAULT_GEMINI_SUMMARY_MODEL).strip() or DEFAULT_GEMINI_SUMMARY_MODEL
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_id}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": transcript[:100_000]}]}],
        "generationConfig": {
            "maxOutputTokens": 400,
            "temperature": 0.2,
        },
    }
    with httpx.Client(timeout=90.0) as client:
        # Prefer header over ?key= so request logs do not leak the API key.
        response = client.post(
            url,
            json=payload,
            headers={
                "content-type": "application/json",
                "x-goog-api-key": api_key,
            },
        )
        if response.status_code >= 400:
            detail = (response.text or "")[:240]
            raise RuntimeError(f"gemini HTTP {response.status_code}: {detail}")
        data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("gemini returned no candidates")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = " ".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise RuntimeError("gemini returned empty text")
    return text


def _openrouter_summarize(
    transcript: str,
    *,
    system: str,
    api_key: str,
    model: str,
) -> str:
    """Summarize via OpenRouter chat completions (Qwen by default). Non-streaming."""
    import httpx

    model_id = (
        (model or DEFAULT_OPENROUTER_SUMMARY_MODEL).strip()
        or DEFAULT_OPENROUTER_SUMMARY_MODEL
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": transcript[:100_000]},
        ],
        "max_tokens": 400,
        "temperature": 0.2,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "HTTP-Referer": os.getenv("PUBLIC_BASE_URL") or "http://127.0.0.1:8000",
        "X-Title": "LineNote",
    }
    with httpx.Client(timeout=90.0) as client:
        response = client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
        if response.status_code >= 400:
            detail = (response.text or "")[:240]
            raise RuntimeError(f"openrouter HTTP {response.status_code}: {detail}")
        try:
            data = response.json()
        except Exception as exc:
            raise RuntimeError(f"openrouter invalid JSON: {exc}") from exc
    if isinstance(data, dict) and data.get("error"):
        err = data.get("error")
        detail = err if isinstance(err, str) else (err or {}).get("message") or err
        raise RuntimeError(f"openrouter error: {detail}")
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        raise RuntimeError("openrouter returned no choices")
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        text = " ".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict)
        ).strip()
    else:
        text = str(content or "").strip()
    if not text:
        raise RuntimeError("openrouter returned empty content")
    return text


def summarize_transcript(
    transcript: str,
    language: str = DEFAULT_LANGUAGE,
    *,
    prefer_gemini: bool = True,
    prefer_openrouter: bool = True,
    model: str | None = None,
) -> dict[str, Any]:
    """Summarize a call transcript (3 lines).

    Default order: OpenRouter Qwen4 → Gemini → Anthropic → local fallback.
    Each provider is isolated so one failure does not skip the rest.
    """
    import httpx

    start = time.perf_counter()
    cfg = resolve_llm_config()
    system = SUMMARY_PROMPTS.get(language, SUMMARY_PROMPTS["en"])
    provider = "fallback"
    summary = ""
    used_model = ""
    openrouter_key = (
        str(cfg.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY") or "")
        .strip()
    )
    openrouter_model = (
        model
        or os.getenv("OPENROUTER_SUMMARY_MODEL")
        or DEFAULT_OPENROUTER_SUMMARY_MODEL
    )
    gemini_model = (
        os.getenv("GEMINI_SUMMARY_MODEL") or DEFAULT_GEMINI_SUMMARY_MODEL
    )

    # 1) OpenRouter / Qwen (default for call summaries)
    if prefer_openrouter and openrouter_key:
        try:
            summary = _normalize_three_line_summary(
                _openrouter_summarize(
                    transcript,
                    system=system,
                    api_key=openrouter_key,
                    model=openrouter_model,
                ),
                language,
            )
            if summary:
                provider = "openrouter"
                used_model = openrouter_model
        except Exception as exc:
            logger.warning("openrouter summary failed; trying next provider: %s", exc)
            summary = ""

    # 2) Gemini fallback
    use_gemini = bool(cfg.get("gemini_api_key")) and (
        prefer_gemini or cfg["provider"] in {"auto", "gemini"}
    )
    if not summary and use_gemini:
        try:
            summary = _normalize_three_line_summary(
                _gemini_summarize(
                    transcript,
                    system=system,
                    api_key=str(cfg["gemini_api_key"]),
                    model=gemini_model,
                ),
                language,
            )
            if summary:
                provider = "gemini"
                used_model = gemini_model
        except Exception as exc:
            logger.warning("gemini summary failed; trying next provider: %s", exc)
            summary = ""

    # 3) Anthropic fallback
    if (
        not summary
        and cfg["provider"] in {"auto", "anthropic"}
        and cfg.get("anthropic_api_key")
    ):
        try:
            headers = {
                "x-api-key": cfg["anthropic_api_key"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": os.getenv("WHISPER_LLM_MODEL", "claude-haiku-4-5"),
                "max_tokens": 400,
                "system": system,
                "messages": [{"role": "user", "content": transcript}],
            }
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=payload,
                )
                if response.status_code >= 400:
                    detail = (response.text or "")[:240]
                    raise RuntimeError(
                        f"anthropic HTTP {response.status_code}: {detail}"
                    )
                data = response.json()
            parts = [
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            ]
            summary = _normalize_three_line_summary(" ".join(parts).strip(), language)
            if summary:
                provider = "anthropic"
                used_model = str(payload["model"])
        except Exception as exc:
            logger.warning("anthropic summary failed; using fallback: %s", exc)
            summary = ""

    if not summary:
        summary = _fallback_summary(transcript, language)
        provider = "fallback"
        used_model = ""

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "summary": summary,
        "provider": provider,
        "model": used_model,
        "processing_ms": elapsed_ms,
        "language": language,
    }


def summarize_crm_call(
    call_id: str,
    *,
    language: str = DEFAULT_LANGUAGE,
    force: bool = False,
) -> dict[str, Any]:
    """Summarize one CRM call transcript and persist summary (+ subject from line 1)."""
    from server.crm import get_call, update_call_summary

    cid = (call_id or "").strip()
    if not cid:
        raise ValueError("call_id required")
    row = get_call(cid)
    if not row:
        raise FileNotFoundError(f"call not found: {cid}")
    def _push_tika(summary_text: str) -> dict[str, Any] | None:
        if not _is_llm_summary(summary_text):
            return None
        try:
            from server.tika_contacts import (
                enrich_one_call_from_tika,
                push_summary_for_call,
            )

            pushed = push_summary_for_call(cid, force=force)
            try:
                enrich_one_call_from_tika(cid)
            except Exception:
                logger.debug("tika contact enrich failed for %s", cid, exc_info=True)
            return pushed
        except Exception:
            logger.exception("tika summary push failed for %s", cid)
            return None

    existing = str(row.get("summary") or "").strip()
    if existing and _is_llm_summary(existing) and not force:
        tika = _push_tika(existing)
        return {
            "call_id": cid,
            "summary": existing,
            "skipped": True,
            "provider": "existing",
            "tika": tika or row.get("tika") or {},
        }
    transcript = str(row.get("transcript") or "").strip()
    if not transcript:
        # Prefer joined speaker segments when CRM transcript is empty.
        segs = row.get("segments") or []
        labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
        transcript = "\n".join(
            f"{labels.get(str(s.get('speaker') or ''), s.get('speaker') or '')}: {s.get('text') or ''}".strip()
            for s in segs
            if (s.get("text") or "").strip()
        ).strip()
    if not transcript:
        # Empty / untranscribed calls — skip quietly (common in batch summarize-all).
        return {
            "call_id": cid,
            "summary": existing,
            "subject": str(row.get("subject") or ""),
            "skipped": True,
            "provider": "empty",
            "reason": "no transcript",
        }
    result = summarize_transcript(
        transcript,
        language=language,
        prefer_openrouter=True,
        prefer_gemini=True,
    )
    summary = result["summary"]
    subject = ""
    if summary:
        subject = _SUMMARY_LABEL_RE.sub("", summary.splitlines()[0]).strip()[:180]
    if not subject:
        subject = str(row.get("subject") or "")
    update_call_summary(cid, summary=summary, subject=subject)
    tika = _push_tika(summary)
    return {
        "call_id": cid,
        "summary": summary,
        "subject": subject,
        "skipped": False,
        "provider": result.get("provider"),
        "model": result.get("model"),
        "processing_ms": result.get("processing_ms"),
        "tika": tika or {},
    }


def summarize_all_progress() -> dict[str, Any]:
    with _summarize_all_lock:
        return dict(_summarize_all_state)


def summarize_all_crm_calls(
    *,
    only_missing: bool = True,
    language: str = DEFAULT_LANGUAGE,
    path: Path | None = None,
) -> dict[str, Any]:
    """Summarize every CRM call that has a transcript (Gemini 3.5 Flash-Lite)."""
    from server.db import connect, ensure_db

    ensure_db(path)
    with _summarize_all_lock:
        if _summarize_all_state.get("running"):
            raise RuntimeError("summarize-all already running")
        _summarize_all_state.update(
            {
                "running": True,
                "total": 0,
                "done": 0,
                "failed": 0,
                "skipped": 0,
                "skipped_existing": 0,
                "current": "",
                "error": "",
                "only_missing": only_missing,
            }
        )

    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT id, transcript, summary
            FROM calls
            ORDER BY started_at DESC
            """
        ).fetchall()

    targets: list[str] = []
    skipped_existing = 0
    for row in rows:
        cid = str(row["id"] or "").strip()
        if not cid:
            continue
        summary = str(row["summary"] or "").strip()
        if only_missing and _is_llm_summary(summary):
            skipped_existing += 1
            continue
        targets.append(cid)

    with _summarize_all_lock:
        _summarize_all_state["total"] = len(targets)
        _summarize_all_state["skipped_existing"] = skipped_existing

    logger.info(
        "summarize-all start: targets=%s skipped_existing=%s only_missing=%s",
        len(targets),
        skipped_existing,
        only_missing,
    )

    done = failed = skipped = 0
    for cid in targets:
        with _summarize_all_lock:
            _summarize_all_state["current"] = cid
        try:
            result = summarize_crm_call(
                cid, language=language, force=not only_missing
            )
            if result.get("skipped"):
                skipped += 1
            else:
                done += 1
        except Exception as exc:
            failed += 1
            logger.warning("summarize failed for %s: %s", cid, exc)
        with _summarize_all_lock:
            _summarize_all_state["done"] = done
            _summarize_all_state["failed"] = failed
            _summarize_all_state["skipped"] = skipped

    with _summarize_all_lock:
        _summarize_all_state["running"] = False
        _summarize_all_state["current"] = ""
        if failed and not done and not skipped:
            _summarize_all_state["error"] = "all summaries failed"
    return summarize_all_progress()


def start_summarize_all_async(
    *,
    only_missing: bool = True,
    language: str = DEFAULT_LANGUAGE,
) -> None:
    thread = threading.Thread(
        target=summarize_all_crm_calls,
        kwargs={"only_missing": only_missing, "language": language},
        daemon=True,
        name="hlb-summarize-all",
    )
    thread.start()


def process_recording(
    audio_path: Path,
    *,
    language: str = DEFAULT_LANGUAGE,
    metadata: Optional[dict] = None,
) -> dict[str, Any]:
    """Transcribe + summarize one recording and persist the result."""
    asr = transcribe_file(audio_path, language=language, mark_context=True)
    summary = summarize_transcript(asr["text"], language=language)
    row = save_summary(
        {
            "source_file": str(audio_path),
            "source_name": audio_path.name,
            "transcript": asr["text"],
            "summary": summary["summary"],
            "language": language,
            "asr_model": asr["model"],
            "asr_ms": asr["processing_ms"],
            "summary_provider": summary["provider"],
            "summary_ms": summary["processing_ms"],
            "audio_seconds": asr.get("audio_seconds"),
            "metadata": metadata or {},
        }
    )
    return row
