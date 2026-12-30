"""Detect a rare non-Hebrew call and show it in Hebrew.

The desk model is Hebrew-tuned, so Russian speech comes out as Hebrew-looking
nonsense and both sentence scores fall. A multilingual Whisper pass checks the
language only after those scores are low, then the Russian transcript is
translated to Hebrew for review. Hebrew passages inside a Russian call stay in
Hebrew: forcing Russian on those clips turns the Hebrew into Cyrillic.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

DETECT_MODEL = "mlx-community/whisper-tiny"
RUSSIAN_MODEL = "mlx-community/whisper-large-v3-mlx"
LOW_CONSISTENCY = 0.60
LOW_ASR = 0.75
RUSSIAN_MIN_PROB = 0.55
MIX_WINDOW_S = 2.4
HEBREW_KEEP_MEAN = 0.78
HEBREW_KEEP_MARGIN = 0.08

_CYRILLIC = re.compile(r"[\u0400-\u04FF]")
_HEBREW = re.compile(r"[\u0590-\u05FF]")
_HALLUCINATED_ENDINGS = {
    "продолжение следует",
    "продолжение следует...",
    "subs by",
    "subtitles by",
}


def scores_invite_language_check(segments: list[dict[str, Any]] | None) -> bool:
    """True when enough sentences have low context, and ASR is low or still missing."""
    rows = [seg for seg in segments or [] if str(seg.get("text") or "").strip()]
    if len(rows) < 3:
        return False
    low_context = 0
    low_asr = 0
    scored_asr = 0
    for seg in rows:
        consistency = seg.get("consistency")
        if consistency is not None and float(consistency) < LOW_CONSISTENCY:
            low_context += 1
        asr = seg.get("asr_confidence")
        if asr is None:
            continue
        scored_asr += 1
        if float(asr) < LOW_ASR:
            low_asr += 1
    if low_context < max(3, int(len(rows) * 0.4)):
        return False
    if scored_asr == 0:
        return True
    return low_asr >= max(2, int(scored_asr * 0.4))


def detect_spoken_language(audio_path: Path) -> dict[str, Any]:
    """Language probabilities from the first 30 seconds, using a multilingual model."""
    import importlib

    import mlx.core as mx
    from mlx_whisper.audio import N_FRAMES, load_audio, log_mel_spectrogram, pad_or_trim

    from server.mlx_gpu import _MLX_LOCK

    transcribe_mod = importlib.import_module("mlx_whisper.transcribe")
    audio = load_audio(str(audio_path))
    with _MLX_LOCK:
        model = transcribe_mod.ModelHolder.get_model(DETECT_MODEL, mx.float16)
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels)
        mel_segment = pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16)
        _, probs = model.detect_language(mel_segment)
    ranked = sorted(
        ((str(code), float(prob)) for code, prob in dict(probs).items()),
        key=lambda item: item[1],
        reverse=True,
    )
    language, probability = ranked[0] if ranked else ("", 0.0)
    return {
        "language": language,
        "probability": probability,
        "russian": float(dict(probs).get("ru") or 0.0),
        "top": ranked[:5],
    }


def _looks_russian(text: str) -> bool:
    letters = _CYRILLIC.findall(text or "")
    return len(letters) >= 8


def _looks_hebrew(text: str) -> bool:
    letters = _HEBREW.findall(text or "")
    return len(letters) >= 4


def _has_cyrillic(text: str) -> bool:
    return bool(_CYRILLIC.search(text or ""))


def _normalized_line(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower().strip(".…!"))


def transcribe_hebrew(audio_path: Path) -> dict[str, Any]:
    from server.config import MODEL
    from server.mlx_gpu import mlx_transcribe

    return mlx_transcribe(
        str(audio_path),
        path_or_hf_repo=MODEL,
        language="he",
        verbose=False,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
    )


def _mean_probability(words: list[dict[str, Any]]) -> float:
    probs = [float(word.get("probability") or 0.0) for word in words]
    if not probs:
        return 0.0
    return sum(probs) / len(probs)


def _words_in_window(
    words: list[dict[str, Any]], t0: float, t1: float
) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    for word in words:
        start = float(word.get("t0") or 0.0)
        end = float(word.get("t1") or start)
        mid = (start + end) / 2.0
        if t0 <= mid < t1:
            chosen.append(word)
    return chosen


def merge_bilingual_words(
    hebrew_words: list[dict[str, Any]] | None,
    russian_words: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Keep Hebrew where the desk model is sure, otherwise keep the Russian decode."""
    hebrew = list(hebrew_words or [])
    russian = list(russian_words or [])
    if not hebrew:
        return russian
    if not russian:
        return hebrew
    end = max(
        max(float(word.get("t1") or 0.0) for word in hebrew),
        max(float(word.get("t1") or 0.0) for word in russian),
    )
    chosen: list[dict[str, Any]] = []
    t0 = 0.0
    while t0 <= end:
        t1 = t0 + MIX_WINDOW_S
        he_words = _words_in_window(hebrew, t0, t1)
        ru_words = _words_in_window(russian, t0, t1)
        he_text = " ".join(str(word.get("text") or "") for word in he_words)
        use_hebrew = (
            bool(he_words)
            and _looks_hebrew(he_text)
            and _mean_probability(he_words) >= HEBREW_KEEP_MEAN
            and _mean_probability(he_words) >= _mean_probability(ru_words) + HEBREW_KEEP_MARGIN
        )
        picked = he_words if use_hebrew else ru_words
        if not picked:
            picked = he_words or ru_words
            use_hebrew = bool(he_words) and not ru_words
        for word in picked:
            item = dict(word)
            item["language"] = "he" if use_hebrew else "ru"
            chosen.append(item)
        t0 = t1
    chosen.sort(key=lambda word: (float(word.get("t0") or 0.0), float(word.get("t1") or 0.0)))
    return chosen


def transcribe_russian(audio_path: Path) -> dict[str, Any]:
    from server.mlx_gpu import mlx_transcribe

    return mlx_transcribe(
        str(audio_path),
        path_or_hf_repo=RUSSIAN_MODEL,
        language="ru",
        verbose=False,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
    )


def transcribe_russian_opening(audio_path: Path) -> dict[str, Any]:
    """A short first window, because the full-call decode can skip the greeting."""
    from server.mlx_gpu import mlx_transcribe

    return mlx_transcribe(
        str(audio_path),
        path_or_hf_repo=RUSSIAN_MODEL,
        language="ru",
        verbose=False,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
        clip_timestamps=[0.0, 15.0],
    )


def merge_opening_words(
    full_words: list[dict[str, Any]],
    opening_words: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the opening window when the full decode starts late."""
    if not opening_words:
        return full_words
    if not full_words:
        return opening_words
    full_first = min(float(word.get("t0") or 0.0) for word in full_words)
    opening_first = min(float(word.get("t0") or 0.0) for word in opening_words)
    if opening_first > full_first - 0.8:
        return full_words
    cut = max(float(word.get("t1") or 0.0) for word in opening_words)
    tail = [word for word in full_words if float(word.get("t0") or 0.0) >= cut - 0.25]
    return [*opening_words, *tail]


def _words_from_result(result: dict[str, Any], speaker: str) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for seg in result.get("segments") or []:
        for word in seg.get("words") or []:
            text = str(word.get("word") or word.get("text") or "").strip()
            if not text:
                continue
            words.append(
                {
                    "text": text,
                    "t0": float(word.get("start") or 0.0),
                    "t1": float(word.get("end") or word.get("start") or 0.0),
                    "probability": float(word.get("probability") or 0.0),
                    "speaker": speaker,
                }
            )
    if words:
        return words
    for seg in result.get("segments") or []:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        words.append(
            {
                "text": text,
                "t0": float(seg.get("start") or 0.0),
                "t1": float(seg.get("end") or 0.0),
                "probability": 0.0,
                "speaker": speaker,
            }
        )
    return words


def _parse_numbered(content: str, count: int) -> list[str]:
    found: dict[int, str] = {}
    for raw in str(content or "").splitlines():
        match = re.match(r"\s*(\d+)[\.\)]\s*(.*)", raw)
        if not match:
            continue
        found[int(match.group(1))] = match.group(2).strip()
    if len(found) != count or any(not found.get(index) for index in range(1, count + 1)):
        return []
    return [found[index] for index in range(1, count + 1)]


def _llm_translate(lines: list[str]) -> list[str]:
    """Translate numbered Russian lines to Hebrew. Empty list if no provider answers."""
    import httpx

    from server.assistant import resolve_llm_config
    from server.call_summary import (
        DEFAULT_GEMINI_SUMMARY_MODEL,
        DEFAULT_OPENROUTER_SUMMARY_MODEL,
        OPENROUTER_CHAT_URL,
    )

    numbered = "\n".join(f"{index}. {line}" for index, line in enumerate(lines, start=1))
    system = (
        "Translate each numbered Russian phone-call line into natural Hebrew. "
        "Keep the same numbering and the same number of lines. "
        "Keep personal names. Return only the numbered Hebrew lines."
    )
    cfg = resolve_llm_config()
    content = ""
    openrouter_key = str(cfg.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY") or "").strip()
    if openrouter_key:
        model = os.getenv("OPENROUTER_SUMMARY_MODEL") or DEFAULT_OPENROUTER_SUMMARY_MODEL
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": numbered},
            ],
            "max_tokens": 4000,
            "temperature": 0.1,
        }
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=90.0) as client:
                response = client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
            raw = (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
            if isinstance(raw, list):
                content = " ".join(str(part.get("text") or "") for part in raw if isinstance(part, dict))
            else:
                content = str(raw or "")
        except Exception:
            logger.warning("Russian translation via OpenRouter failed", exc_info=True)
            content = ""
    parsed = _parse_numbered(content, len(lines))
    if parsed:
        return parsed
    gemini_key = str(cfg.get("gemini_api_key") or "").strip()
    if not gemini_key:
        return []
    model = os.getenv("GEMINI_SUMMARY_MODEL") or DEFAULT_GEMINI_SUMMARY_MODEL
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": numbered}]}],
        "generationConfig": {"maxOutputTokens": 4000, "temperature": 0.1},
    }
    try:
        with httpx.Client(timeout=90.0) as client:
            response = client.post(
                url,
                json=payload,
                headers={"content-type": "application/json", "x-goog-api-key": gemini_key},
            )
            response.raise_for_status()
            data = response.json()
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        content = " ".join(str(part.get("text") or "") for part in parts)
    except Exception:
        logger.warning("Russian translation via Gemini failed", exc_info=True)
        return []
    return _parse_numbered(content, len(lines))


def translate_lines(
    lines: list[str],
    *,
    translate_fn: Callable[[list[str]], list[str]] | None = None,
) -> list[str]:
    cleaned = [str(line or "").strip() for line in lines]
    if not cleaned:
        return []
    translator = translate_fn or _llm_translate
    out: list[str] = []
    for start in range(0, len(cleaned), 20):
        chunk = cleaned[start : start + 20]
        try:
            translated = translator(chunk)
        except Exception:
            logger.warning("Russian line translation failed", exc_info=True)
            translated = []
        if len(translated) != len(chunk):
            out.extend(chunk)
        else:
            out.extend(translated)
    return out


def _speech_sources(call_id: str, segments: list[dict[str, Any]]) -> list[tuple[str, Path]]:
    from server.voice_catalog import audio_path, empty_recorded_side_leg

    legs: list[tuple[str, Path]] = []
    for kind in ("caller", "agent"):
        if empty_recorded_side_leg(call_id, kind):
            continue
        path = audio_path(call_id, kind)
        if path is not None and path.exists() and path.stat().st_size > 1000:
            legs.append((kind, path))
    if len(legs) == 2:
        return legs
    mixed = audio_path(call_id, "mixed")
    speakers = {str(seg.get("speaker") or "") for seg in segments if seg.get("speaker")}
    if len(speakers) == 1:
        speaker = next(iter(speakers))
    elif len(legs) == 1:
        speaker = legs[0][0]
    else:
        speaker = "agent"
    if mixed is not None and mixed.exists():
        return [(speaker, mixed)]
    return legs


def recover_russian_call(
    call_id: str,
    segments: list[dict[str, Any]],
    *,
    detect_fn: Callable[[Path], dict[str, Any]] | None = None,
    transcribe_fn: Callable[[Path], dict[str, Any]] | None = None,
    hebrew_transcribe_fn: Callable[[Path], dict[str, Any]] | None = None,
    translate_fn: Callable[[list[str]], list[str]] | None = None,
    force: bool = False,
) -> list[dict[str, Any]] | None:
    """If low scores hide Russian speech, replace the transcript with a Hebrew translation."""
    from server.voice_catalog import group_words_into_turns, split_long_segments

    if not force and not scores_invite_language_check(segments):
        return None
    sources = _speech_sources(call_id, segments)
    if not sources:
        return None
    detected = (detect_fn or detect_spoken_language)(sources[0][1])
    russian = float(detected.get("russian") or 0.0)
    if russian < RUSSIAN_MIN_PROB:
        logger.info(
            "foreign check %s: language %s ru=%.2f",
            call_id,
            detected.get("language"),
            russian,
        )
        return None
    logger.info("foreign check %s: Russian %.2f, re-decoding", call_id, russian)
    words: list[dict[str, Any]] = []
    decoder = transcribe_fn or transcribe_russian
    hebrew_decoder = hebrew_transcribe_fn
    if hebrew_decoder is None and transcribe_fn is None:
        hebrew_decoder = transcribe_hebrew
    mixed = False
    for speaker, path in sources:
        decoded = _words_from_result(decoder(path), speaker)
        if transcribe_fn is None:
            opening = _words_from_result(transcribe_russian_opening(path), speaker)
            decoded = merge_opening_words(decoded, opening)
        if hebrew_decoder is not None:
            hebrew_words = _words_from_result(hebrew_decoder(path), speaker)
            decoded = merge_bilingual_words(hebrew_words, decoded)
            mixed = mixed or any(word.get("language") == "he" for word in decoded)
        words.extend(decoded)
    joined = " ".join(word["text"] for word in words)
    if not words or not (_looks_russian(joined) or (mixed and _looks_hebrew(joined))):
        logger.info("foreign check %s: Russian decode was not Cyrillic", call_id)
        return None
    # Split after the bilingual merge, so Hebrew and Russian keep their word times.
    turns = [
        turn
        for turn in split_long_segments(group_words_into_turns(words))
        if _normalized_line(str(turn.get("text") or "")) not in _HALLUCINATED_ENDINGS
    ]
    source_lines = [str(turn.get("text") or "").strip() for turn in turns]
    russian_indexes = [index for index, line in enumerate(source_lines) if _has_cyrillic(line)]
    translated_russian = translate_lines(
        [source_lines[index] for index in russian_indexes],
        translate_fn=translate_fn,
    )
    translated_by_index = {
        index: hebrew for index, hebrew in zip(russian_indexes, translated_russian)
    }
    recovered: list[dict[str, Any]] = []
    for index, (turn, source) in enumerate(zip(turns, source_lines)):
        item = dict(turn)
        if index in translated_by_index:
            hebrew = translated_by_index[index]
            item["source_text"] = source
            item["source_language"] = "ru"
            item["text"] = hebrew or source
            item["translated"] = bool(hebrew and hebrew != source and not _looks_russian(hebrew))
        else:
            item["text"] = source
            item["source_language"] = "he"
            item["translated"] = False
        recovered.append(item)
    return recovered


def apply_foreign_recovery(
    call_id: str,
    segments: list[dict[str, Any]],
    **kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return recovered segments and manifest fields, or the original segments."""
    recovered = recover_russian_call(call_id, segments, **kwargs)
    if not recovered:
        return segments, {}
    try:
        from server.sentence_scores import attach_consistency_scores

        # ASR words stay in Russian. Scoring them against the Hebrew line
        # would drop the recognizer confidence that belongs to the audio.
        recovered = attach_consistency_scores(recovered)
    except Exception:
        logger.debug("scores after Russian translation failed", exc_info=True)
    meta = {
        "language": "he",
        "source_language": "ru",
        "translated_from": "ru",
    }
    return recovered, meta


def transcript_from_segments(segments: list[dict[str, Any]]) -> str:
    labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
    return "\n".join(
        f"{labels.get(seg.get('speaker') or '', seg.get('speaker') or '')}: {seg.get('text') or ''}".strip()
        for seg in segments
        if (seg.get("text") or "").strip()
    ).strip()


def persist_foreign_recovery(call_id: str) -> dict[str, Any]:
    """Re-check a saved call and store the Hebrew translation when it is Russian."""
    from server.crm import get_call, save_analyzed_call
    from server.voice_catalog import load_manifest, load_segments, save_manifest, save_segments

    segments = load_segments(call_id)
    man = load_manifest(call_id) or {}
    already_russian = str(man.get("translated_from") or man.get("source_language") or "") == "ru"
    recovered, meta = apply_foreign_recovery(call_id, segments, force=already_russian)
    if not meta:
        return {"call_id": call_id, "recovered": False, "segments": len(segments)}
    text = transcript_from_segments(recovered)
    save_segments(call_id, recovered)
    man = load_manifest(call_id) or {}
    man.update(meta)
    man["text"] = text
    man["speakers"] = sorted({str(seg.get("speaker")) for seg in recovered if seg.get("speaker")})
    save_manifest(call_id, man)
    row = get_call(call_id) or {}
    save_analyzed_call(
        call_id=call_id,
        started_at=str(row.get("started_at") or man.get("started_at") or ""),
        ended_at=str(row.get("ended_at") or man.get("retranscribed_at") or ""),
        extension=str(row.get("extension") or man.get("connected_line") or ""),
        source_phone=str(row.get("source_phone") or man.get("caller") or ""),
        channel=str(row.get("channel") or man.get("channel") or ""),
        uniqueid=str(row.get("uniqueid") or man.get("uniqueid") or call_id),
        transcript=text,
        summary=str(row.get("summary") or ""),
        language="he",
        speakers=man["speakers"],
        audio=man.get("audio") or row.get("audio") or {},
        segments=recovered,
        connected_line=str(man.get("connected_line") or ""),
    )
    return {
        "call_id": call_id,
        "recovered": True,
        "segments": len(recovered),
        "translated": sum(1 for seg in recovered if seg.get("translated")),
        "text": text,
    }
