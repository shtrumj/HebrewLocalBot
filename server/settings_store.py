"""Editable runtime settings (models + PBX) stored in SQLite, seeded from .env."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.config import load_asterisk_config, load_credentials, load_dotenv
from server.db import connect, row_to_dict

SETTINGS_GROUPS = {
    "models": [
        "whisper_model",
        "language",
        "display_timezone",
        "llm_provider",
        "llm_model",
        "llm_max_tokens",
        "tts_engine",
        "tts_voice",
        "anthropic_api_key",
        "gemini_api_key",
        "asr_active_adapter",
        "elevenlabs_api_key",
    ],
    "pbx": [
        "asterisk_enabled",
        "asterisk_host",
        "asterisk_ami_port",
        "asterisk_ami_user",
        "asterisk_ami_secret",
        "asterisk_live_stream",
        "asterisk_ssh_enabled",
        "asterisk_ssh_user",
        "asterisk_ssh_password",
        "asterisk_ssh_port",
        "asterisk_recordings_remote_dir",
        "asterisk_summary_language",
        "asterisk_auto_summarize",
    ],
    "app": [
        "host",
        "port",
        "voice_reply",
        "accept_new_calls",
    ],
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _defaults() -> dict[str, str]:
    load_dotenv()
    creds = load_credentials()
    pbx = load_asterisk_config()
    return {
        "host": str(creds.get("host", "127.0.0.1")),
        "port": str(creds.get("port", 8000)),
        "language": str(creds.get("language", "he")),
        "display_timezone": os.getenv("DISPLAY_TIMEZONE", "Asia/Jerusalem"),
        "whisper_model": str(creds.get("model", "")),
        "llm_provider": str(creds.get("llm_provider", "auto")),
        "llm_model": os.getenv("WHISPER_LLM_MODEL", "claude-haiku-4-5"),
        "llm_max_tokens": os.getenv("WHISPER_LLM_MAX_TOKENS", "60"),
        "tts_engine": str(creds.get("tts_engine", "blue")),
        "tts_voice": str(creds.get("tts_voice", "noa")),
        "voice_reply": "1" if creds.get("voice_reply", True) else "0",
        "accept_new_calls": "1",
        "anthropic_api_key": str(creds.get("anthropic_api_key") or os.getenv("ANTHROPIC_API_KEY") or ""),
        "gemini_api_key": str(
            creds.get("gemini_api_key")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or ""
        ),
        "asr_active_adapter": "",
        "elevenlabs_api_key": str(os.getenv("ELEVENLABS_API_KEY") or ""),
        "asterisk_enabled": "1" if pbx.get("enabled") else "0",
        "asterisk_host": str(pbx.get("host", "")),
        "asterisk_ami_port": str(pbx.get("ami_port", 5038)),
        "asterisk_ami_user": str(pbx.get("ami_user", "")),
        "asterisk_ami_secret": str(pbx.get("ami_secret", "")),
        "asterisk_live_stream": "1" if pbx.get("live_stream") else "0",
        "asterisk_ssh_enabled": "1" if pbx.get("ssh_enabled") else "0",
        "asterisk_ssh_user": str(pbx.get("ssh_user", "root")),
        "asterisk_ssh_password": str(pbx.get("ssh_password", "")),
        "asterisk_ssh_port": str(pbx.get("ssh_port", 22)),
        "asterisk_recordings_remote_dir": str(pbx.get("recordings_remote_dir", "")),
        "asterisk_summary_language": str(pbx.get("summary_language", "he")),
        "asterisk_auto_summarize": "1" if pbx.get("auto_summarize") else "0",
    }


def seed_settings(path: Path | None = None) -> None:
    defaults = _defaults()
    with connect(path) as conn:
        for key, value in defaults.items():
            existing = conn.execute(
                "SELECT key FROM settings WHERE key = ?", (key,)
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO settings(key, value, updated_at) VALUES (?, ?, ?)",
                    (key, value, _now()),
                )


def get_all_settings(path: Path | None = None) -> dict[str, Any]:
    seed_settings(path)
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT key, value, updated_at FROM settings ORDER BY key"
        ).fetchall()
    flat = {row["key"]: row["value"] for row in rows}
    grouped = {
        group: {key: flat.get(key, "") for key in keys}
        for group, keys in SETTINGS_GROUPS.items()
    }
    return {"groups": grouped, "flat": flat}


def get_setting(key: str, default: str = "", path: Path | None = None) -> str:
    seed_settings(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT value FROM settings WHERE key = ?", (key,)
        ).fetchone()
    if row is None:
        return default
    return str(row["value"])


def update_settings(values: dict[str, Any], path: Path | None = None) -> dict[str, Any]:
    seed_settings(path)
    allowed = {key for keys in SETTINGS_GROUPS.values() for key in keys}
    env_map = {
        "whisper_model": "WHISPER_MODEL",
        "language": "LANGUAGE",
        "display_timezone": "DISPLAY_TIMEZONE",
        "llm_provider": "WHISPER_LLM_PROVIDER",
        "llm_model": "WHISPER_LLM_MODEL",
        "llm_max_tokens": "WHISPER_LLM_MAX_TOKENS",
        "tts_engine": "WHISPER_TTS_ENGINE",
        "tts_voice": "WHISPER_TTS_VOICE",
        "anthropic_api_key": "ANTHROPIC_API_KEY",
        "gemini_api_key": "GEMINI_API_KEY",
        "elevenlabs_api_key": "ELEVENLABS_API_KEY",
        "host": "HOST",
        "port": "PORT",
        "asterisk_enabled": "ASTERISK_ENABLED",
        "asterisk_host": "ASTERISK_HOST",
        "asterisk_ami_port": "ASTERISK_AMI_PORT",
        "asterisk_ami_user": "ASTERISK_AMI_USER",
        "asterisk_ami_secret": "ASTERISK_AMI_SECRET",
        "asterisk_live_stream": "ASTERISK_LIVE_STREAM",
        "asterisk_ssh_enabled": "ASTERISK_SSH_ENABLED",
        "asterisk_ssh_user": "ASTERISK_SSH_USER",
        "asterisk_ssh_password": "ASTERISK_SSH_PASSWORD",
        "asterisk_ssh_port": "ASTERISK_SSH_PORT",
        "asterisk_recordings_remote_dir": "ASTERISK_RECORDINGS_REMOTE_DIR",
        "asterisk_summary_language": "ASTERISK_SUMMARY_LANGUAGE",
        "asterisk_auto_summarize": "ASTERISK_AUTO_SUMMARIZE",
    }
    with connect(path) as conn:
        for key, value in values.items():
            if key not in allowed:
                continue
            conn.execute(
                """
                INSERT INTO settings(key, value, updated_at) VALUES(?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, "" if value is None else str(value), _now()),
            )
            # Only mirror into process env for the live app DB, not unit-test DBs.
            if path is None:
                env_key = env_map.get(key)
                if env_key:
                    os.environ[env_key] = "" if value is None else str(value)
    return get_all_settings(path)


def settings_meta() -> dict[str, Any]:
    return {
        "groups": {
            "models": {
                "title": "מודלים",
                "description": "Whisper, LLM ו-TTS",
            },
            "pbx": {
                "title": "מרכזייה (PBX)",
                "description": "Asterisk AMI, שידור חי ו-SSH",
            },
            "app": {
                "title": "שרת",
                "description": "כתובת האפליקציה",
            },
        },
        "fields": {
            "whisper_model": {"label": "Whisper model", "type": "text"},
            "language": {"label": "שפת ברירת מחדל", "type": "select", "options": ["he", "en", "ar"]},
            "display_timezone": {
                "label": "אזור זמן לתצוגה",
                "type": "select",
                "options": [
                    "Asia/Jerusalem",
                    "UTC",
                    "Europe/London",
                    "Europe/Berlin",
                    "Europe/Athens",
                    "America/New_York",
                    "America/Los_Angeles",
                ],
            },
            "llm_provider": {"label": "LLM provider", "type": "select", "options": ["auto", "anthropic", "gemini", "fallback"]},
            "llm_model": {"label": "LLM model", "type": "text"},
            "llm_max_tokens": {"label": "LLM max tokens", "type": "number"},
            "tts_engine": {"label": "TTS engine", "type": "select", "options": ["blue", "macos", "edge"]},
            "tts_voice": {"label": "TTS voice", "type": "text"},
            "anthropic_api_key": {"label": "Anthropic API key", "type": "password"},
            "gemini_api_key": {"label": "Gemini API key", "type": "password"},
            "asr_active_adapter": {
                "label": "ASR LoRA adapter (ריק = מודל בסיס)",
                "type": "text",
            },
            "elevenlabs_api_key": {
                "label": "ElevenLabs API key (Scribe v3 diff)",
                "type": "password",
            },
            "asterisk_enabled": {"label": "Asterisk enabled", "type": "bool"},
            "asterisk_host": {"label": "PBX host", "type": "text"},
            "asterisk_ami_port": {"label": "AMI port", "type": "number"},
            "asterisk_ami_user": {"label": "AMI user", "type": "text"},
            "asterisk_ami_secret": {"label": "AMI secret", "type": "password"},
            "asterisk_live_stream": {"label": "Live stream answered calls", "type": "bool"},
            "asterisk_ssh_enabled": {"label": "SSH enabled", "type": "bool"},
            "asterisk_ssh_user": {"label": "SSH user", "type": "text"},
            "asterisk_ssh_password": {"label": "SSH password", "type": "password"},
            "asterisk_ssh_port": {"label": "SSH port", "type": "number"},
            "asterisk_recordings_remote_dir": {"label": "Remote recordings dir", "type": "text"},
            "asterisk_summary_language": {"label": "Summary language", "type": "select", "options": ["he", "en", "ar"]},
            "asterisk_auto_summarize": {
                "label": "Auto Gemini summary + Tika after each call",
                "type": "bool",
            },
            "host": {"label": "Bind host", "type": "text"},
            "port": {"label": "Bind port", "type": "number"},
            "voice_reply": {"label": "Voice reply default", "type": "bool"},
        },
    }
