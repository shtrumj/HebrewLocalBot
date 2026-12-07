"""ElevenLabs Scribe v3 transcription for gold-diff review."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import httpx

from server.config import ROOT, load_dotenv
from server.voice_catalog import audio_path, catalog_dir, load_manifest, save_manifest

logger = logging.getLogger(__name__)

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SCRIBE_MODEL = "scribe_v3"


def elevenlabs_api_key() -> str:
    """Resolve the Scribe key from settings, process env, or .env file."""
    load_dotenv()
    candidates: list[str] = []
    try:
        from server.settings_store import get_setting

        candidates.append(str(get_setting("elevenlabs_api_key", "") or "").strip())
    except Exception:
        pass
    for name in ("ELEVENLABS_API_KEY", "LEVENLABS_API_KEY"):
        candidates.append(str(os.getenv(name) or "").strip())
    try:
        from dotenv import dotenv_values
        from server.config import ENV_PATH

        values = dotenv_values(ENV_PATH)
        for name in ("ELEVENLABS_API_KEY", "LEVENLABS_API_KEY"):
            candidates.append(str(values.get(name) or "").strip())
    except Exception:
        pass
    for key in candidates:
        if key:
            os.environ["ELEVENLABS_API_KEY"] = key
            return key
    return ""


def cache_path(call_id: str) -> Path:
    return catalog_dir(call_id) / "elevenlabs_scribe.json"


def load_cached(call_id: str) -> Optional[dict[str, Any]]:
    path = cache_path(call_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("failed reading ElevenLabs cache for %s", call_id)
        return None


def save_cached(call_id: str, payload: dict[str, Any]) -> Path:
    path = cache_path(call_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _pick_audio(call_id: str) -> tuple[Path, str]:
    # Prefer a single-talker leg; mixed often confuses greetings like טרוט.
    for kind in ("agent", "caller", "mixed"):
        path = audio_path(call_id, kind)
        if path is not None and path.exists() and path.stat().st_size > 1000:
            return path, kind
    raise FileNotFoundError(f"no local audio for call {call_id}")


def _keyterms() -> list[str]:
    terms: list[str] = ["טרוט", "טרוט שלום", "אושר"]
    try:
        from server.lexicon_store import custom_lexicon_terms
        from server.corrections import correction_lexicon_terms

        for term in [*custom_lexicon_terms(), *correction_lexicon_terms()]:
            cleaned = (term or "").strip()
            if cleaned and cleaned not in terms and len(cleaned) <= 50:
                terms.append(cleaned)
            if len(terms) >= 40:
                break
    except Exception:
        pass
    return terms[:40]


def transcribe_call(
    call_id: str,
    *,
    language: str = "he",
    force: bool = False,
) -> dict[str, Any]:
    """Run Scribe v3 on the call recording (cached under the catalog)."""
    if not force:
        cached = load_cached(call_id)
        if cached and (cached.get("words") or cached.get("text")):
            return cached

    api_key = elevenlabs_api_key()
    if not api_key:
        raise RuntimeError(
            "חסר מפתח ElevenLabs. הגדר ELEVENLABS_API_KEY ב-.env או בהגדרות המודלים."
        )

    audio, kind = _pick_audio(call_id)
    data = {
        "model_id": SCRIBE_MODEL,
        "language_code": language if language and language != "auto" else "he",
        "timestamps_granularity": "word",
        "diarize": "true",
    }
    # httpx multipart: repeated keyterm fields
    files = {"file": (audio.name, audio.read_bytes(), "audio/wav")}
    multipart = [(key, value) for key, value in data.items()]
    for term in _keyterms():
        multipart.append(("keyterms", term))
    with httpx.Client(timeout=180.0) as client:
        response = client.post(
            SCRIBE_URL,
            headers={"xi-api-key": api_key},
            data=multipart,
            files=files,
        )
    if response.status_code >= 400:
        detail = response.text[:400]
        raise RuntimeError(f"ElevenLabs Scribe failed ({response.status_code}): {detail}")

    body = response.json()
    words: list[dict[str, Any]] = []
    for word in body.get("words") or []:
        if (word.get("type") or "word") not in {"word", "spacing"}:
            # Keep spoken words; skip pure audio_event noise labels.
            if word.get("type") == "audio_event":
                continue
        text = (word.get("text") or "").strip()
        if not text or (word.get("type") == "spacing"):
            continue
        words.append(
            {
                "text": text,
                "t0": float(word.get("start") or 0.0),
                "t1": float(word.get("end") or word.get("start") or 0.0),
                "speaker_id": word.get("speaker_id") or "",
            }
        )
    try:
        audio_rel = str(audio.resolve().relative_to(ROOT.resolve()))
    except Exception:
        audio_rel = str(audio)
    payload = {
        "call_id": call_id,
        "model": SCRIBE_MODEL,
        "audio": audio_rel,
        "audio_kind": kind,
        "language_code": body.get("language_code") or language,
        "text": (body.get("text") or "").strip(),
        "words": words,
        "raw_word_count": len(body.get("words") or []),
        "keyterms": _keyterms()[:12],
    }
    save_cached(call_id, payload)
    try:
        man = load_manifest(call_id)
        man["elevenlabs"] = {
            "model": SCRIBE_MODEL,
            "language_code": payload["language_code"],
            "chars": len(payload["text"]),
            "words": len(words),
        }
        save_manifest(call_id, man)
    except Exception:
        logger.debug("manifest elevenlabs stamp failed", exc_info=True)
    return payload
