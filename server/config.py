"""Shared configuration for the streaming ASR server."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = ROOT / "credentials.json"

MODEL = "mlx-community/ivrit-ai-whisper-large-v3-turbo-mlx"
DEFAULT_LANGUAGE = "he"
SAMPLE_RATE = 16_000

# How often to run a transcription pass on buffered audio.
TRANSCRIBE_INTERVAL_S = 1.5
# Audio window fed into Whisper on each partial pass.
WINDOW_S = 12.0
# Minimum speech energy (RMS) required before spending a model call.
# Keep low so quiet laptop mics still trigger partials.
MIN_RMS = 0.001
# Keep at most this much audio in memory per session.
MAX_BUFFER_S = 60.0


def load_credentials(path: Path | None = None) -> dict:
    """Load test/runtime credentials from credentials.json."""
    cred_path = path or CREDENTIALS_PATH
    if not cred_path.exists():
        return {
            "host": "127.0.0.1",
            "port": 8000,
            "language": DEFAULT_LANGUAGE,
            "model": MODEL,
        }
    with cred_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        "host": data.get("host", "127.0.0.1"),
        "port": int(data.get("port", 8000)),
        "language": data.get("language", DEFAULT_LANGUAGE),
        "model": data.get("model", MODEL),
        "api_token": data.get("api_token"),
        "llm_provider": data.get("llm_provider", "auto"),
        "anthropic_api_key": data.get("anthropic_api_key"),
        "gemini_api_key": data.get("gemini_api_key"),
        "voice_reply": bool(data.get("voice_reply", True)),
    }
