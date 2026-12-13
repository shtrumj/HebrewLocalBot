"""Shared configuration for the streaming ASR server."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CREDENTIALS_PATH = ROOT / "credentials.json"
ENV_PATH = ROOT / ".env"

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


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from .env into os.environ (without overriding)."""
    env_path = path or ENV_PATH
    loaded: dict[str, str] = {}
    if not env_path.exists():
        return loaded

    try:
        from dotenv import dotenv_values

        values = dotenv_values(env_path)
        for key, value in values.items():
            if key is None or value is None:
                continue
            _apply_dotenv_value(loaded, str(key), str(value))
        return loaded
    except Exception:
        pass

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if not key:
            continue
        _apply_dotenv_value(loaded, key, value)
    return loaded


def _apply_dotenv_value(loaded: dict[str, str], key: str, value: str) -> None:
    """Load .env into os.environ.

    Blank placeholders (GEMINI_API_KEY=) must not permanently mask a later
    real value already in the file or a non-empty file value when the process
    inherited an empty env var from `source .env` / the parent shell.
    """
    loaded[key] = value
    current = os.environ.get(key)
    if current is None or (not str(current).strip() and str(value).strip()):
        os.environ[key] = value
    else:
        os.environ.setdefault(key, value)


# Load once on import so other modules see env values.
load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_secret(name: str, default: str = "") -> str:
    """Read a secret and strip accidental wrapping quotes from .env/shell."""
    raw = os.getenv(name, default)
    if raw is None:
        return default
    return str(raw).strip().strip("'").strip('"')


def public_base_url() -> str:
    """Origin written into share links, reachable from other machines."""
    raw = (os.getenv("PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if raw:
        return raw
    host = (os.getenv("PUBLIC_HOST") or "15.19.16.101").strip()
    port = (os.getenv("PORT") or "8000").strip() or "8000"
    return f"http://{host}:{port}"


def share_url(share_uuid: str) -> str:
    token = (share_uuid or "").strip()
    if not token:
        return ""
    return f"{public_base_url()}/calls/{token}"


def load_credentials(path: Path | None = None) -> dict:
    """Load test/runtime credentials from credentials.json + .env overrides."""
    cred_path = path or CREDENTIALS_PATH
    if not cred_path.exists():
        data: dict[str, Any] = {}
    else:
        with cred_path.open(encoding="utf-8") as handle:
            data = json.load(handle)

    return {
        "host": os.getenv("HOST") or data.get("host", "127.0.0.1"),
        "port": int(os.getenv("PORT") or data.get("port", 8000)),
        "language": os.getenv("LANGUAGE") or data.get("language", DEFAULT_LANGUAGE),
        "model": os.getenv("WHISPER_MODEL") or data.get("model", MODEL),
        "api_token": data.get("api_token"),
        "llm_provider": os.getenv("WHISPER_LLM_PROVIDER")
        or data.get("llm_provider", "auto"),
        "anthropic_api_key": data.get("anthropic_api_key")
        or os.getenv("ANTHROPIC_API_KEY"),
        "gemini_api_key": data.get("gemini_api_key")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY"),
        "voice_reply": bool(data.get("voice_reply", True)),
        "tts_engine": os.getenv("WHISPER_TTS_ENGINE") or data.get("tts_engine", "blue"),
        "tts_voice": os.getenv("WHISPER_TTS_VOICE") or data.get("tts_voice", "noa"),
    }


def load_asterisk_config() -> dict[str, Any]:
    """Asterisk PBX settings used for AMI listening and call summaries."""
    recordings_local = os.getenv("ASTERISK_RECORDINGS_LOCAL_DIR", "data/recordings")
    local_dir = Path(recordings_local)
    if not local_dir.is_absolute():
        local_dir = ROOT / local_dir

    return {
        "enabled": _env_bool("ASTERISK_ENABLED", False),
        "host": os.getenv("ASTERISK_HOST", "15.21.17.199"),
        "ami_port": _env_int("ASTERISK_AMI_PORT", 5038),
        "ami_user": os.getenv("ASTERISK_AMI_USER", "hebrewbot"),
        "ami_secret": _env_secret("ASTERISK_AMI_SECRET", ""),
        "ari_port": _env_int("ASTERISK_ARI_PORT", 8088),
        "ari_user": os.getenv("ASTERISK_ARI_USER", ""),
        "ari_password": _env_secret("ASTERISK_ARI_PASSWORD", ""),
        "listen_events": [
            part.strip()
            for part in os.getenv(
                "ASTERISK_LISTEN_EVENTS", "Hangup,Cdr,VarSet"
            ).split(",")
            if part.strip()
        ],
        "recordings_remote_dir": os.getenv(
            "ASTERISK_RECORDINGS_REMOTE_DIR",
            "/var/spool/asterisk/monitor",
        ),
        "recordings_local_dir": local_dir,
        "recordings_poll_s": _env_int("ASTERISK_RECORDINGS_POLL_S", 5),
        "ssh_enabled": _env_bool("ASTERISK_SSH_ENABLED", False),
        "ssh_user": os.getenv("ASTERISK_SSH_USER", "root"),
        "ssh_password": _env_secret("ASTERISK_SSH_PASSWORD", ""),
        "ssh_port": _env_int("ASTERISK_SSH_PORT", 22),
        "ssh_key": _env_secret("ASTERISK_SSH_KEY", ""),
        "summary_language": os.getenv("ASTERISK_SUMMARY_LANGUAGE", DEFAULT_LANGUAGE),
        "auto_summarize": _env_bool("ASTERISK_AUTO_SUMMARIZE", True),
        "live_stream": _env_bool("ASTERISK_LIVE_STREAM", True),
    }
