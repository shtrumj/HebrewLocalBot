"""Persist question/answer turns for investigation."""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from server.config import ROOT

HISTORY_PATH = ROOT / "data" / "conversations.jsonl"
_lock = threading.Lock()


def _ensure_parent() -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)


def _read_all() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _write_all(rows: list[dict[str, Any]]) -> None:
    _ensure_parent()
    with HISTORY_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_turn(entry: dict[str, Any]) -> dict[str, Any]:
    record = {
        "id": entry.get("id") or str(uuid.uuid4()),
        "ts": entry.get("ts") or time.time(),
        "question": entry.get("question", ""),
        "answer": entry.get("answer", ""),
        "language": entry.get("language", ""),
        "provider": entry.get("provider", ""),
        "processing_ms": entry.get("processing_ms"),
        "tts_voice": entry.get("tts_voice"),
        "tts_lang": entry.get("tts_lang"),
        "tts_spoken": entry.get("tts_spoken"),
        "microphone": entry.get("microphone"),
        "notes": entry.get("notes"),
    }
    with _lock:
        _ensure_parent()
        with HISTORY_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def update_turn(turn_id: str, fields: dict[str, Any]) -> dict[str, Any] | None:
    with _lock:
        rows = _read_all()
        updated = None
        for row in rows:
            if row.get("id") == turn_id:
                for key, value in fields.items():
                    if value is not None:
                        row[key] = value
                updated = row
                break
        if updated is None:
            return None
        _write_all(rows)
        return updated


def list_turns(limit: int = 50) -> list[dict[str, Any]]:
    with _lock:
        rows = _read_all()
    rows.reverse()
    return rows[: max(1, limit)]
