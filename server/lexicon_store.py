"""User-managed recurring ASR terms (brand, names, phrases) persisted in SQLite."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from server.db import connect, row_to_dict

KINDS = ("brand", "name", "term", "phrase")
# Words collected automatically from corrections. They are ordinary speech, so
# they only protect a heard word and are never used to rewrite other words.
AUTO_NOTES = ("from ASR correction", "confirmed detected ASR term")
_AUTO_SQL = "(?, ?)"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_lexicon_table(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS asr_lexicon (
              id TEXT PRIMARY KEY,
              term TEXT NOT NULL,
              kind TEXT NOT NULL DEFAULT 'term',
              notes TEXT NOT NULL DEFAULT '',
              active INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL,
              UNIQUE(term)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_asr_lexicon_active ON asr_lexicon(active)"
        )


def list_terms(
    *,
    q: str = "",
    active_only: bool = True,
    limit: int = 500,
    path: Path | None = None,
    include_auto: bool = True,
) -> list[dict]:
    ensure_lexicon_table(path)
    clauses = []
    params: list = []
    if not include_auto:
        clauses.append(f"notes NOT IN {_AUTO_SQL}")
        params.extend(AUTO_NOTES)
    if active_only:
        clauses.append("active = 1")
    if q.strip():
        clauses.append("(term LIKE ? OR notes LIKE ? OR kind LIKE ?)")
        like = f"%{q.strip()}%"
        params.extend([like, like, like])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect(path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM asr_lexicon
            {where}
            ORDER BY kind ASC, term ASC
            LIMIT ?
            """,
            (*params, max(1, min(limit, 1000))),
        ).fetchall()
    return [row_to_dict(r) or {} for r in rows]


def custom_lexicon_terms(path: Path | None = None) -> list[str]:
    """Active terms for Whisper prompt + post-correct."""
    rows = list_terms(active_only=True, limit=500, path=path, include_auto=False)
    out: list[str] = []
    for row in rows:
        term = (row.get("term") or "").strip()
        if not term:
            continue
        if term not in out:
            out.append(term)
        # Also expose individual tokens for multi-word brands/names.
        if " " in term:
            for part in term.split():
                part = part.strip()
                if len(part) >= 2 and part not in out:
                    out.append(part)
    return out


def protected_words(path: Path | None = None) -> set[str]:
    """Words the user confirmed as heard correctly."""
    ensure_lexicon_table(path)
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT term FROM asr_lexicon WHERE active = 1 AND notes = ?", (AUTO_NOTES[1],)
        ).fetchall()
    return {part for row in rows for part in str(row["term"]).split()}


def add_term(
    term: str,
    *,
    kind: str = "term",
    notes: str = "",
    path: Path | None = None,
) -> dict:
    ensure_lexicon_table(path)
    cleaned = " ".join((term or "").strip().split())
    if not cleaned:
        raise ValueError("term is required")
    kind = (kind or "term").strip().lower()
    if kind not in KINDS:
        kind = "term"
    now = _now()
    with connect(path) as conn:
        existing = conn.execute(
            "SELECT * FROM asr_lexicon WHERE term = ?", (cleaned,)
        ).fetchone()
        if existing and notes.strip() in AUTO_NOTES:
            return row_to_dict(existing) or {}
        if existing:
            conn.execute(
                """
                UPDATE asr_lexicon
                SET kind = ?, notes = ?, active = 1, updated_at = ?
                WHERE id = ?
                """,
                (kind, notes.strip(), now, existing["id"]),
            )
            row = conn.execute(
                "SELECT * FROM asr_lexicon WHERE id = ?", (existing["id"],)
            ).fetchone()
            return row_to_dict(row) or {}
        tid = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO asr_lexicon(id, term, kind, notes, active, created_at, updated_at)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            """,
            (tid, cleaned, kind, notes.strip(), now, now),
        )
        row = conn.execute(
            "SELECT * FROM asr_lexicon WHERE id = ?", (tid,)
        ).fetchone()
    return row_to_dict(row) or {}


def delete_term(term_id: str, path: Path | None = None) -> bool:
    ensure_lexicon_table(path)
    with connect(path) as conn:
        cur = conn.execute("DELETE FROM asr_lexicon WHERE id = ?", (term_id,))
        return cur.rowcount > 0


def update_term(
    term_id: str,
    *,
    term: str | None = None,
    kind: str | None = None,
    notes: str | None = None,
    active: bool | None = None,
    path: Path | None = None,
) -> Optional[dict]:
    ensure_lexicon_table(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM asr_lexicon WHERE id = ?", (term_id,)
        ).fetchone()
        if row is None:
            return None
        new_term = row["term"]
        if term is not None:
            cleaned = " ".join(term.strip().split())
            if not cleaned:
                raise ValueError("term is required")
            clash = conn.execute(
                "SELECT id FROM asr_lexicon WHERE term = ? AND id != ?",
                (cleaned, term_id),
            ).fetchone()
            if clash is not None:
                raise ValueError("term already exists")
            new_term = cleaned
        new_kind = row["kind"]
        if kind is not None:
            new_kind = kind.strip().lower() if kind.strip().lower() in KINDS else row["kind"]
        new_notes = row["notes"] if notes is None else notes.strip()
        new_active = row["active"] if active is None else (1 if active else 0)
        conn.execute(
            """
            UPDATE asr_lexicon
            SET term = ?, kind = ?, notes = ?, active = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_term, new_kind, new_notes, new_active, _now(), term_id),
        )
        row = conn.execute(
            "SELECT * FROM asr_lexicon WHERE id = ?", (term_id,)
        ).fetchone()
    return row_to_dict(row)


def set_term_active(term_id: str, active: bool, path: Path | None = None) -> Optional[dict]:
    return update_term(term_id, active=active, path=path)
