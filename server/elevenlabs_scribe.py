"""ElevenLabs Scribe v3 transcription for gold-diff review."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from server.config import ROOT, SAMPLE_RATE, load_dotenv
from server.voice_catalog import (
    audio_path,
    catalog_dir,
    load_manifest,
    read_wav_f32,
    save_manifest,
    write_wav_pcm16,
)

logger = logging.getLogger(__name__)

SCRIBE_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SCRIBE_MODEL = "scribe_v3"
CLIP_PAD_S = 0.25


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


def _require_api_key() -> str:
    api_key = elevenlabs_api_key()
    if not api_key:
        raise RuntimeError(
            "חסר מפתח ElevenLabs. הגדר ELEVENLABS_API_KEY ב-.env או בהגדרות המודלים."
        )
    return api_key


def _parse_scribe_words(body: dict[str, Any]) -> list[dict[str, Any]]:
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
    return words


def _scribe_post(
    audio_name: str,
    audio_bytes: bytes,
    *,
    language: str,
    diarize: bool,
) -> dict[str, Any]:
    api_key = _require_api_key()
    data = {
        "model_id": SCRIBE_MODEL,
        "language_code": language if language and language != "auto" else "he",
        "timestamps_granularity": "word",
        "diarize": "true" if diarize else "false",
    }
    files = {"file": (audio_name, audio_bytes, "audio/wav")}
    terms = _keyterms()
    if terms:
        data["keyterms"] = terms
    with httpx.Client(timeout=180.0) as client:
        response = client.post(
            SCRIBE_URL,
            headers={"xi-api-key": api_key},
            data=data,
            files=files,
        )
    if response.status_code >= 400:
        detail = response.text[:400]
        raise RuntimeError(f"ElevenLabs Scribe failed ({response.status_code}): {detail}")
    return response.json()


def _speaker_audio(call_id: str, speaker: str) -> tuple[Path, str]:
    kind = speaker if speaker in {"caller", "agent", "mixed"} else "mixed"
    order = [kind]
    for fallback in ("caller", "agent", "mixed"):
        if fallback not in order:
            order.append(fallback)
    for candidate in order:
        path = audio_path(call_id, candidate)
        if path is not None and path.exists() and path.stat().st_size > 1000:
            return path, candidate
    raise FileNotFoundError(f"no local audio for call {call_id}")


def clip_cache_path(call_id: str, speaker: str, t0: float, t1: float) -> Path:
    kind = speaker if speaker in {"caller", "agent", "mixed"} else "mixed"
    name = f"{kind}-{int(round(float(t0) * 100))}-{int(round(float(t1) * 100))}.json"
    return catalog_dir(call_id) / "elevenlabs_clips" / name


def cut_sentence_clip(
    call_id: str,
    speaker: str,
    t0: float,
    t1: float,
) -> tuple[Path, str, float, float]:
    """Cut the speaker leg around one sentence, with a short pad."""
    path, kind = _speaker_audio(call_id, speaker)
    samples, rate = read_wav_f32(path)
    rate = int(rate or SAMPLE_RATE)
    start = max(0.0, float(t0) - CLIP_PAD_S)
    end = max(start + 0.4, float(t1) + CLIP_PAD_S)
    i0 = max(0, int(start * rate))
    i1 = min(int(samples.size), int(end * rate))
    if i1 <= i0:
        i1 = min(int(samples.size), i0 + max(1, rate // 2))
    clip = samples[i0:i1]
    if clip.size == 0:
        clip = samples[: min(int(samples.size), rate)]
    pcm = np.clip(clip, -32768, 32767).astype("<i2").tobytes()
    out = clip_cache_path(call_id, speaker, t0, t1).with_suffix(".wav")
    write_wav_pcm16(out, pcm, sample_rate=rate)
    return out, kind, start, end


def transcribe_sentence(
    call_id: str,
    *,
    speaker: str = "mixed",
    t0: float = 0.0,
    t1: float = 0.0,
    language: str = "he",
    force: bool = False,
) -> dict[str, Any]:
    """Run Scribe v3 on one sentence clip. Does not change the saved transcript."""
    cache = clip_cache_path(call_id, speaker, t0, t1)
    if not force and cache.exists():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            cached = None
        if cached and (cached.get("text") or cached.get("words")):
            cached["cached"] = True
            return cached

    clip, kind, listen_t0, listen_t1 = cut_sentence_clip(call_id, speaker, t0, t1)
    body = _scribe_post(clip.name, clip.read_bytes(), language=language, diarize=False)
    words = _parse_scribe_words(body)
    payload = {
        "call_id": call_id,
        "model": SCRIBE_MODEL,
        "speaker": speaker if speaker in {"caller", "agent", "mixed"} else "mixed",
        "audio_kind": kind,
        "t0": round(float(t0), 3),
        "t1": round(float(t1), 3),
        "listen_t0": round(listen_t0, 3),
        "listen_t1": round(listen_t1, 3),
        "language_code": body.get("language_code") or language,
        "text": (body.get("text") or "").strip(),
        "words": words,
        "cached": False,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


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

    audio, kind = _pick_audio(call_id)
    body = _scribe_post(audio.name, audio.read_bytes(), language=language, diarize=True)
    words = _parse_scribe_words(body)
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
