"""Transcribe finished PBX recordings and produce call summaries."""

from __future__ import annotations

import json
import logging
import os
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


def extension_from_channel(channel: str) -> str:
    """Extract extension-like id from SIP/100-0000001 → 100."""
    if not channel:
        return ""
    head = channel.split("-", 1)[0]
    if "/" in head:
        return head.split("/", 1)[1]
    return head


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
        )
    except Exception:
        logger.exception("failed writing call into CRM database")
    return saved

SUMMARY_PROMPTS = {
    "he": (
        "אתה מנתח שיחות טלפון. סכם את השיחה בעברית בפסקה קצרה: "
        "נושא, החלטות, פעולות להמשך. בלי נקודות תבליט ארוכות."
    ),
    "en": (
        "You summarize phone calls. Write a short paragraph covering topic, "
        "decisions, and next actions. No long bullet lists."
    ),
    "ar": (
        "أنت تلخص المكالمات الهاتفية. اكتب فقرة قصيرة عن الموضوع والقرارات "
        "والخطوات التالية."
    ),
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
) -> dict[str, Any]:
    """Run local mlx-whisper on a finished call recording."""
    import mlx_whisper

    from server.asr_enhance import (
        build_initial_prompt,
        enhance_transcript,
        filter_whisper_segments,
    )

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
    }
    if prompt:
        kwargs["initial_prompt"] = prompt[:224]
    result = mlx_whisper.transcribe(str(audio_path), **kwargs)
    raw_segments = list(result.get("segments") or [])
    filtered = filter_whisper_segments(raw_segments)
    text = " ".join(
        (seg.get("text") or "").strip() for seg in filtered if (seg.get("text") or "").strip()
    ).strip()
    if not text:
        text = (result.get("text") or "").strip()
    try:
        use_bert = str(os.getenv("ASR_USE_BERT", "1")).lower() in {
            "1",
            "true",
            "yes",
        }
        text = enhance_transcript(
            text, language=lang, use_bert=use_bert, lexicon=lexicon
        )
    except Exception:
        logger.debug("offline transcript enhance failed", exc_info=True)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    duration = float(result.get("duration") or 0.0)
    sample = summary_meter.record(
        audio_seconds=duration or 1.0,
        processing_ms=elapsed_ms,
        text_chars=len(text),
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
    if use_bert and segments_out:
        from server.asr_enhance import polish_segments_with_context

        segments_out = polish_segments_with_context(segments_out, language=lang)
        joined = " ".join(
            (seg.get("text") or "").strip()
            for seg in segments_out
            if (seg.get("text") or "").strip()
        ).strip()
        if joined:
            text = joined
    return {
        "text": text,
        "language": lang,
        "model": model_id,
        "processing_ms": sample.processing_ms,
        "audio_seconds": duration,
        "initial_prompt": prompt[:224] if prompt else "",
        "segments": segments_out,
    }


def retranscribe_call(call_id: str, *, language: str = DEFAULT_LANGUAGE) -> dict[str, Any]:
    """
    Re-run Whisper+enhance on local catalog audio.

    Prefers separate caller/agent legs (real speaker separation). Falls back to mixed.
    """
    from server.asr_enhance import (
        crm_lexicon,
        domain_lexicon,
        maybe_swap_leg_labels,
    )
    from server.voice_catalog import (
        audio_path,
        load_manifest,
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

    legs: list[tuple[str, Path]] = []
    for kind in ("agent", "caller"):
        path = audio_path(call_id, kind)
        if path is not None and path.exists() and path.stat().st_size > 1000:
            legs.append((kind, path))
    if not legs:
        mixed = audio_path(call_id, "mixed")
        if mixed is None or not mixed.exists():
            raise FileNotFoundError(f"no local audio for call {call_id}")
        legs = [("mixed", mixed)]

    leg_results: dict[str, dict[str, Any]] = {}
    total_ms = 0.0
    total_audio = 0.0
    model_id = ""
    prompt = ""
    for speaker, wav in legs:
        result = transcribe_file(wav, language=language, lexicon=lexicon)
        leg_results[speaker] = result
        dur = float(result.get("audio_seconds") or 0.0)
        if dur <= 0:
            try:
                import wave

                with wave.open(str(wav), "rb") as handle:
                    frames = handle.getnframes()
                    rate = handle.getframerate() or 1
                    dur = float(frames) / float(rate)
            except Exception:
                dur = 0.0
            result["audio_seconds"] = dur
        total_ms += float(result.get("processing_ms") or 0.0)
        total_audio = max(total_audio, dur)
        model_id = str(result.get("model") or model_id)
        prompt = str(result.get("initial_prompt") or prompt)

    # Older catalog files may still have MixMonitor receive/transmit swapped.
    speaker_map = {"agent": "agent", "caller": "caller", "mixed": "mixed"}
    if (
        "agent" in leg_results
        and "caller" in leg_results
        and maybe_swap_leg_labels(
            (leg_results["agent"].get("text") or ""),
            (leg_results["caller"].get("text") or ""),
        )
    ):
        speaker_map = {"agent": "caller", "caller": "agent", "mixed": "mixed"}
        logger.info("retranscribe swapped agent/caller labels for %s", call_id)

    segments: list[dict[str, Any]] = []
    for file_kind, result in leg_results.items():
        speaker = speaker_map.get(file_kind, file_kind)
        text = (result.get("text") or "").strip()
        if not text:
            continue
        whisper_segs = result.get("segments") or []
        if whisper_segs:
            for seg in whisper_segs:
                seg_text = (seg.get("text") or "").strip()
                if not seg_text:
                    continue
                segments.append(
                    {
                        "speaker": speaker,
                        "text": seg_text,
                        "t0": float(seg.get("t0") or 0.0),
                        "t1": float(seg.get("t1") or 0.0),
                        "final": True,
                        "source": "retranscribe",
                    }
                )
        else:
            dur = float(result.get("audio_seconds") or 0.0)
            segments.append(
                {
                    "speaker": speaker,
                    "text": text,
                    "t0": 0.0,
                    "t1": dur,
                    "final": True,
                    "source": "retranscribe",
                }
            )
    # Chronological merge across parallel legs.
    # Use the timed segments, not each leg's single blob: the blob can repeat
    # a prompt phrase that the segment list already resolved.
    segments.sort(key=lambda s: (float(s.get("t0") or 0.0), s.get("speaker") or ""))
    labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
    text = "\n".join(
        f"{labels.get(seg.get('speaker') or '', seg.get('speaker') or '')}: {seg.get('text') or ''}".strip()
        for seg in segments
        if (seg.get("text") or "").strip()
    ).strip()
    if not text:
        raise RuntimeError("retranscribe produced empty transcript")

    save_segments(call_id, segments)
    speakers = sorted({str(s.get("speaker")) for s in segments if s.get("speaker")})
    man = {
        **man,
        "text": text,
        "speakers": speakers,
        "retranscribed_at": datetime.now(timezone.utc).isoformat(),
        "asr": {
            "model": model_id,
            "processing_ms": total_ms,
            "audio_seconds": total_audio,
            "initial_prompt": prompt,
            "mode": "dual-leg" if len(legs) > 1 else legs[0][0],
            "legs_swapped": speaker_map.get("agent") == "caller",
        },
    }
    save_manifest(call_id, man)

    try:
        from server.crm import save_analyzed_call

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
        )
    except Exception:
        logger.debug("CRM update after retranscribe failed", exc_info=True)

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


def summarize_transcript(
    transcript: str,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Summarize a call transcript via configured LLM, with local fallback."""
    import httpx

    start = time.perf_counter()
    cfg = resolve_llm_config()
    system = SUMMARY_PROMPTS.get(language, SUMMARY_PROMPTS["en"])
    provider = "fallback"
    summary = ""

    try:
        if cfg["provider"] in {"auto", "anthropic"} and cfg["anthropic_api_key"]:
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
                response.raise_for_status()
                data = response.json()
            parts = [
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            ]
            summary = " ".join(parts).strip()
            provider = "anthropic"
        elif cfg["gemini_api_key"] and cfg["provider"] in {"auto", "gemini"}:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={cfg['gemini_api_key']}"
            )
            payload = {
                "system_instruction": {"parts": [{"text": system}]},
                "contents": [
                    {"role": "user", "parts": [{"text": transcript}]}
                ],
                "generationConfig": {"maxOutputTokens": 500, "temperature": 0.3},
            }
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            candidates = data.get("candidates") or []
            if candidates:
                parts = candidates[0].get("content", {}).get("parts") or []
                summary = " ".join(part.get("text", "") for part in parts).strip()
                provider = "gemini"
    except Exception:
        logger.exception("call summary llm failed; using fallback")
        summary = ""

    if not summary:
        summary = _fallback_summary(transcript, language)
        provider = "fallback"

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "summary": summary,
        "provider": provider,
        "processing_ms": elapsed_ms,
        "language": language,
    }


def process_recording(
    audio_path: Path,
    *,
    language: str = DEFAULT_LANGUAGE,
    metadata: Optional[dict] = None,
) -> dict[str, Any]:
    """Transcribe + summarize one recording and persist the result."""
    asr = transcribe_file(audio_path, language=language)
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
