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
) -> dict[str, Any]:
    """Run local mlx-whisper on a finished call recording."""
    import mlx_whisper

    creds = load_credentials()
    model_id = model or creds.get("model", MODEL)
    start = time.perf_counter()
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model_id,
        language=language if language and language != "auto" else None,
        verbose=False,
    )
    text = (result.get("text") or "").strip()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    duration = float(result.get("duration") or 0.0)
    sample = summary_meter.record(
        audio_seconds=duration or 1.0,
        processing_ms=elapsed_ms,
        text_chars=len(text),
    )
    return {
        "text": text,
        "language": language,
        "model": model_id,
        "processing_ms": sample.processing_ms,
        "audio_seconds": duration,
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
