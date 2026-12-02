"""Server-side Hebrew-capable TTS.

Preference order:
1. BlueTTS V3 (local, high quality Hebrew) when installed
2. macOS `say` (local, fast)
3. edge-tts (cloud fallback)
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

EDGE_VOICE_MAP = {
    "he": "he-IL-HilaNeural",
    "en": "en-US-JennyNeural",
    "ar": "ar-SA-ZariyahNeural",
}

MAC_SAY_VOICES = {
    "he": "Carmit",
    "en": "Samantha",
    "ar": "Maged",
}

BLUE_DEFAULT_VOICE = {
    "he": "noa",
    "en": "noa",
    "ar": "noa",
}


def resolve_engine() -> str:
    env = os.getenv("WHISPER_TTS_ENGINE")
    if env:
        return env.lower()
    try:
        from server.config import load_credentials

        configured = str(load_credentials().get("tts_engine") or "").lower()
        if configured:
            return configured
    except Exception:
        pass
    try:
        from server.blue_tts import blue_available

        if blue_available():
            return "blue"
    except Exception:
        pass
    return "macos"


def default_voice_for_language(language: str, engine: str | None = None) -> str:
    chosen = (engine or resolve_engine()).lower()
    if chosen in {"blue", "bluev3", "bluetts"}:
        return BLUE_DEFAULT_VOICE.get(language or "he", "noa")
    if chosen == "edge":
        return EDGE_VOICE_MAP.get(language or "he", EDGE_VOICE_MAP["en"])
    return MAC_SAY_VOICES.get(language or "he", "Samantha")


async def synthesize_edge(text: str, voice: str) -> bytes:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice=voice)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    audio = b"".join(chunks)
    if not audio:
        raise RuntimeError("edge-tts returned empty audio")
    return audio


def synthesize_macos_say(text: str, language: str, voice: str | None = None) -> bytes:
    if not shutil.which("say"):
        raise RuntimeError("macOS say not available")
    if voice and voice in MAC_SAY_VOICES.values():
        say_voice = voice
    else:
        say_voice = MAC_SAY_VOICES.get(language, "Samantha")
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "speech.wav"
        subprocess.run(
            [
                "say",
                "-v",
                say_voice,
                "-o",
                str(wav_path),
                "--data-format=LEI16@22050",
                text,
            ],
            check=True,
            capture_output=True,
        )
        data = wav_path.read_bytes()
        if not data:
            raise RuntimeError("macos say returned empty audio")
        return data


def synthesize_blue(text: str, language: str, voice: str | None = None) -> tuple[bytes, dict]:
    from server.blue_tts import DEFAULT_VOICE, get_blue_client

    client = get_blue_client()
    chosen = voice or BLUE_DEFAULT_VOICE.get(language, DEFAULT_VOICE)
    # Map accidental mac/edge names back to a Blue voice.
    if chosen in MAC_SAY_VOICES.values() or "Neural" in chosen:
        chosen = BLUE_DEFAULT_VOICE.get(language, DEFAULT_VOICE)
    return client.synthesize(text, language=language, voice=chosen)


async def synthesize_speech(
    text: str,
    *,
    language: str = "he",
    voice: str | None = None,
) -> tuple[bytes, str, str]:
    """
    Return (audio_bytes, mime_type, engine_voice_label).
    """
    clean = (text or "").strip()
    if not clean:
        raise ValueError("empty text")

    engine = resolve_engine()
    errors: list[str] = []
    loop = asyncio.get_running_loop()

    if engine in {"blue", "bluev3", "bluetts", "auto"}:
        try:
            audio, meta = await loop.run_in_executor(
                None, synthesize_blue, clean, language, voice
            )
            label = meta.get("voice") or voice or "noa"
            return audio, "audio/wav", f"blue:{label}"
        except Exception as exc:
            logger.exception("BlueTTS failed")
            errors.append(str(exc))
            if engine in {"blue", "bluev3", "bluetts"}:
                raise

    if engine in {"macos", "auto", "local"}:
        try:
            audio = await loop.run_in_executor(
                None, synthesize_macos_say, clean, language, voice
            )
            label = voice if voice in MAC_SAY_VOICES.values() else MAC_SAY_VOICES.get(language, "Samantha")
            return audio, "audio/wav", f"macos:{label}"
        except Exception as exc:
            logger.exception("macos say failed")
            errors.append(str(exc))
            if engine in {"macos", "local"}:
                raise

    if engine in {"edge", "auto"}:
        edge_voice = voice if voice and "Neural" in voice else EDGE_VOICE_MAP.get(language, EDGE_VOICE_MAP["en"])
        try:
            audio = await synthesize_edge(clean, edge_voice)
            return audio, "audio/mpeg", f"edge:{edge_voice}"
        except Exception as exc:
            logger.exception("edge-tts failed")
            errors.append(str(exc))
            if engine == "edge":
                raise

    raise RuntimeError("no TTS engine available: " + "; ".join(errors))
