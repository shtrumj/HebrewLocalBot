"""Hard-to-guess public share IDs for call transcripts."""

from __future__ import annotations

import logging
import re
import secrets
from pathlib import Path
from typing import Any, Optional

from server.config import public_base_url
from server.db import connect, row_to_dict
from server.settings_store import get_setting

logger = logging.getLogger(__name__)

# 32 hex chars (128-bit) — far beyond casual brute-force discovery.
SHARE_UUID_BYTES = 16
SHARE_UUID_MIN_LEN = 16
_SHARE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def new_share_uuid() -> str:
    """Return a cryptographically random share token (≥16 chars)."""
    token = secrets.token_hex(SHARE_UUID_BYTES)
    if len(token) < SHARE_UUID_MIN_LEN:
        token = secrets.token_urlsafe(24)
    return token


def is_valid_share_uuid(value: str) -> bool:
    text = (value or "").strip()
    return bool(_SHARE_RE.fullmatch(text))


def ensure_share_uuid_column(path: Path | None = None) -> None:
    with connect(path) as conn:
        try:
            conn.execute(
                "ALTER TABLE calls ADD COLUMN share_uuid TEXT NOT NULL DEFAULT ''"
            )
        except Exception:
            pass
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_calls_share_uuid
            ON calls(share_uuid)
            WHERE share_uuid != ''
            """
        )


def _manifest_share_uuid(call_id: str) -> str:
    try:
        from server.voice_catalog import load_manifest, save_manifest

        man = load_manifest(call_id) or {}
        existing = str(man.get("share_uuid") or "").strip()
        if is_valid_share_uuid(existing):
            return existing
        token = new_share_uuid()
        save_manifest(call_id, {**man, "share_uuid": token})
        return token
    except Exception:
        logger.debug("manifest share uuid failed for %s", call_id, exc_info=True)
        return ""


def ensure_call_share_uuid(call_id: str, path: Path | None = None) -> str:
    """Guarantee a durable share UUID for a call id (DB + catalog manifest)."""
    ensure_share_uuid_column(path)
    cid = (call_id or "").strip()
    if not cid:
        return ""

    with connect(path) as conn:
        row = conn.execute(
            "SELECT share_uuid FROM calls WHERE id = ?", (cid,)
        ).fetchone()
        if row is not None:
            existing = str(row["share_uuid"] or "").strip()
            if is_valid_share_uuid(existing):
                man_token = _manifest_share_uuid(cid)
                if man_token and man_token != existing:
                    # Prefer the DB token as canonical; rewrite manifest.
                    try:
                        from server.voice_catalog import load_manifest, save_manifest

                        man = load_manifest(cid) or {}
                        save_manifest(cid, {**man, "share_uuid": existing})
                    except Exception:
                        pass
                return existing
            token = _manifest_share_uuid(cid) or new_share_uuid()
            # Unique collision retry.
            for _ in range(5):
                try:
                    conn.execute(
                        "UPDATE calls SET share_uuid = ? WHERE id = ?",
                        (token, cid),
                    )
                    break
                except Exception:
                    token = new_share_uuid()
            try:
                from server.voice_catalog import load_manifest, save_manifest

                man = load_manifest(cid) or {}
                save_manifest(cid, {**man, "share_uuid": token})
            except Exception:
                pass
            return token

    # Catalog-only call (no CRM row yet).
    return _manifest_share_uuid(cid) or new_share_uuid()


def get_call_id_by_share_uuid(share_uuid: str, path: Path | None = None) -> Optional[str]:
    token = (share_uuid or "").strip()
    if not is_valid_share_uuid(token):
        return None
    ensure_share_uuid_column(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT id FROM calls WHERE share_uuid = ?", (token,)
        ).fetchone()
    if row is not None:
        return str(row["id"])

    # Fall back to scanning catalog manifests (pre-CRM / live-only folders).
    try:
        from server.voice_catalog import CATALOG_ROOT, load_manifest

        if not CATALOG_ROOT.exists():
            return None
        for folder in CATALOG_ROOT.iterdir():
            if not folder.is_dir():
                continue
            man = load_manifest(folder.name) or {}
            if str(man.get("share_uuid") or "").strip() == token:
                return folder.name
    except Exception:
        logger.debug("catalog share lookup failed", exc_info=True)
    return None


def backfill_share_uuids(path: Path | None = None) -> dict[str, int]:
    """Assign share UUIDs to existing DB rows and catalog manifests."""
    ensure_share_uuid_column(path)
    updated = 0
    scanned = 0
    with connect(path) as conn:
        rows = conn.execute("SELECT id, share_uuid FROM calls").fetchall()
        for row in rows:
            scanned += 1
            cid = str(row["id"])
            existing = str(row["share_uuid"] or "").strip()
            if is_valid_share_uuid(existing):
                continue
            token = ensure_call_share_uuid(cid, path=path)
            if token:
                updated += 1

    catalog_updated = 0
    try:
        from server.voice_catalog import CATALOG_ROOT, load_manifest

        if CATALOG_ROOT.exists():
            for folder in CATALOG_ROOT.iterdir():
                if not folder.is_dir() or not (folder / "manifest.json").exists():
                    continue
                man = load_manifest(folder.name) or {}
                if is_valid_share_uuid(str(man.get("share_uuid") or "")):
                    continue
                if ensure_call_share_uuid(folder.name, path=path):
                    catalog_updated += 1
    except Exception:
        logger.debug("catalog backfill failed", exc_info=True)

    return {
        "scanned": scanned,
        "db_updated": updated,
        "catalog_updated": catalog_updated,
    }


def public_call_payload(call_id: str, path: Path | None = None) -> Optional[dict[str, Any]]:
    """Safe share-page payload: transcript + audio kinds, no admin fields."""
    from server.crm import get_call
    from server.voice_catalog import load_manifest, load_segments

    share_uuid = ensure_call_share_uuid(call_id, path=path)
    row = get_call(call_id, path=path)
    man = load_manifest(call_id) or {}
    from server.voice_catalog import ensure_split_segments

    segs = ensure_split_segments(call_id)
    if row is None and not segs and not man:
        return None

    audio = {}
    if row and isinstance(row.get("audio"), dict) and row["audio"]:
        audio = {k: True for k, v in row["audio"].items() if v}
    elif isinstance(man.get("audio"), dict):
        audio = {k: True for k, v in man["audio"].items() if v}
    else:
        from server.voice_catalog import audio_path

        for kind in ("mixed", "caller", "agent"):
            p = audio_path(call_id, kind)
            if p is not None and p.exists():
                audio[kind] = True

    text = ""
    if row:
        text = row.get("transcript") or row.get("text") or ""
    if not text:
        text = man.get("text") or ""
    if not text and segs:
        text = "\n".join(
            f"{s.get('speaker')}: {s.get('text')}".strip()
            for s in segs
            if (s.get("text") or "").strip()
        )

    speakers = []
    if row and row.get("speakers"):
        speakers = list(row["speakers"])
    elif man.get("speakers"):
        speakers = list(man["speakers"])
    else:
        speakers = sorted({str(s.get("speaker")) for s in segs if s.get("speaker")})

    speaker_names = (row or {}).get("speaker_names") or {}
    if not speaker_names and segs:
        from server.speaker_names import known_names_for_phone, speaker_names as name_segments

        speaker_names = name_segments(
            segs, known_names_for_phone(str(man.get("caller") or ""))
        )

    return {
        "share_uuid": share_uuid,
        "call_id": call_id,
        "started_at": (row or {}).get("started_at") or man.get("started_at") or "",
        "ended_at": (row or {}).get("ended_at") or man.get("ended_at") or "",
        "subject": (row or {}).get("subject") or "",
        "vibe_label": (row or {}).get("vibe_label") or "",
        "extension": (row or {}).get("extension") or man.get("connected_line") or "",
        "channel": (row or {}).get("channel") or man.get("channel") or "",
        "speakers": speakers,
        "speaker_names": speaker_names,
        "segments": segs,
        "text": text,
        "transcript": text,
        "audio": audio,
        "translated_from": man.get("translated_from") or "",
        "source_language": man.get("source_language") or "",
        "share_path": f"/calls/{share_uuid}",
        "share_url": f"{public_base_url()}/calls/{share_uuid}",
        "display_timezone": get_setting("display_timezone", "Asia/Jerusalem"),
    }
