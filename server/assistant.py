"""Generate short spoken replies for transcribed user speech."""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import httpx

from server.config import DEFAULT_LANGUAGE, load_credentials
from server.performance import PerformanceMeter

logger = logging.getLogger(__name__)

reply_meter = PerformanceMeter()

SYSTEM_PROMPTS = {
    "he": (
        "אתה עוזר קולי קצר וחם. חובה לענות בעברית מדוברת בלבד. "
        "אסור להשתמש באנגלית, אסור תעתיק לטיני, אסור תרגום באנגלית בסוגריים. "
        "ענה במשפט אחד או שניים בלבד. בלי נקודות תבליט, בלי מדריך ארוך, בלי אימוג'ים."
    ),
    "en": (
        "You are a brief warm voice assistant. Reply in spoken English in one or two "
        "short sentences only. No bullets, no long guides, no emojis."
    ),
    "ar": (
        "أنت مساعد صوتي موجز ودافئ. أجب بالعربية المحكية بجملة أو جملتين فقط. "
        "بدون نقاط، وبدون دليل طويل، وبدون إيموجي."
    ),
}


def _system_prompt(language: str) -> str:
    return SYSTEM_PROMPTS.get(language, SYSTEM_PROMPTS["en"])


def _fallback_reply(user_text: str, language: str) -> str:
    text = (user_text or "").strip()
    if not text:
        if language == "he":
            return "לא שמעתי היטב. אפשר לנסות שוב?"
        if language == "ar":
            return "لم أسمع جيداً. هل يمكن المحاولة مرة أخرى؟"
        return "I didn't catch that. Want to try again?"

    if language == "he":
        return f"שמעתי: {text}. איך אפשר לעזור עוד?"
    if language == "ar":
        return f"سمعت: {text}. كيف يمكنني المساعدة أكثر؟"
    return f"I heard: {text}. How else can I help?"


def _user_message(user_text: str, language: str) -> str:
    if language == "he":
        return (
            "ענה רק בעברית מדוברת, בלי אנגלית ובלי תעתיק:\n"
            f"{user_text}"
        )
    return user_text


def _anthropic_reply(user_text: str, language: str, api_key: str) -> str:
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": os.getenv("WHISPER_LLM_MODEL", "claude-haiku-4-5"),
        "max_tokens": int(os.getenv("WHISPER_LLM_MAX_TOKENS", "60")),
        "system": _system_prompt(language),
        "messages": [{"role": "user", "content": _user_message(user_text, language)}],
    }
    with httpx.Client(timeout=30.0) as client:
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
    return " ".join(parts).strip()


def _gemini_reply(user_text: str, language: str, api_key: str) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": _system_prompt(language)}]},
        "contents": [{"role": "user", "parts": [{"text": _user_message(user_text, language)}]}],
        "generationConfig": {"maxOutputTokens": 120, "temperature": 0.6},
    }
    with httpx.Client(timeout=30.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
        data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts") or []
    return " ".join(part.get("text", "") for part in parts).strip()


def resolve_llm_config(creds: Optional[dict] = None) -> dict:
    data = creds or load_credentials()
    provider = (data.get("llm_provider") or os.getenv("WHISPER_LLM_PROVIDER") or "auto").lower()
    anthropic_key = data.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY")
    gemini_key = data.get("gemini_api_key") or os.getenv("GEMINI_API_KEY")
    openrouter_key = data.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY")
    return {
        "provider": provider,
        "anthropic_api_key": anthropic_key,
        "gemini_api_key": gemini_key,
        "openrouter_api_key": openrouter_key,
    }


def _strip_latin_aside(reply: str, language: str) -> str:
    """Remove English/latin parentheticals that break Hebrew TTS."""
    if language != "he" or not reply:
        return reply
    import re

    cleaned = re.sub(r"\([^)]*[A-Za-z][^)]*\)", "", reply)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -–—")
    # If model ignored Hebrew and answered mostly in Latin letters, fall back.
    hebrew = len(re.findall(r"[\u0590-\u05FF]", cleaned))
    latin = len(re.findall(r"[A-Za-z]", cleaned))
    if latin > hebrew:
        return ""
    return cleaned.strip()


def generate_reply(user_text: str, language: str = DEFAULT_LANGUAGE) -> dict:
    """Return an assistant reply plus timing metadata."""
    start = time.perf_counter()
    text = (user_text or "").strip()
    language = language or DEFAULT_LANGUAGE
    cfg = resolve_llm_config()
    provider_used = "fallback"
    reply = ""

    try:
        if cfg["provider"] in {"auto", "anthropic"} and cfg["anthropic_api_key"]:
            reply = _anthropic_reply(text, language, cfg["anthropic_api_key"])
            provider_used = "anthropic"
        elif cfg["provider"] in {"auto", "gemini"} and cfg["gemini_api_key"]:
            reply = _gemini_reply(text, language, cfg["gemini_api_key"])
            provider_used = "gemini"
        elif cfg["provider"] == "anthropic" and cfg["gemini_api_key"]:
            reply = _gemini_reply(text, language, cfg["gemini_api_key"])
            provider_used = "gemini"
    except Exception:
        logger.exception("llm reply failed; using fallback")
        reply = ""

    reply = _strip_latin_aside(reply, language)
    if not reply:
        reply = _fallback_reply(text, language)
        provider_used = "fallback"

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    sample = reply_meter.record(audio_seconds=1.0, processing_ms=elapsed_ms, text_chars=len(reply))
    return {
        "reply": reply,
        "language": language,
        "provider": provider_used,
        "processing_ms": sample.processing_ms,
    }
