"""Display names for PBX extensions (agent desks), separate from CRM customers."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.db import connect, ensure_db, row_to_dict

SCHEMA = """
CREATE TABLE IF NOT EXISTS extension_aliases (
  extension TEXT PRIMARY KEY,
  display_name TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL
);
"""

_EXT_RE = re.compile(r"^\d{2,5}$")


def ensure_extension_alias_table(path: Path | None = None) -> None:
    ensure_db(path)
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def is_extension(value: str) -> bool:
    return bool(_EXT_RE.fullmatch((value or "").strip()))


def normalize_extension(value: str) -> str:
    digits = re.sub(r"\D+", "", value or "")
    return digits if _EXT_RE.fullmatch(digits) else ""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_aliases(path: Path | None = None) -> list[dict[str, Any]]:
    ensure_extension_alias_table(path)
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT extension, display_name, updated_at FROM extension_aliases ORDER BY extension"
        ).fetchall()
    return [row_to_dict(r) or {} for r in rows]


def get_alias(extension: str, path: Path | None = None) -> str:
    ext = normalize_extension(extension)
    if not ext:
        return ""
    ensure_extension_alias_table(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT display_name FROM extension_aliases WHERE extension = ?",
            (ext,),
        ).fetchone()
    if not row:
        return ""
    return str(row["display_name"] or "").strip()


def aliases_map(path: Path | None = None) -> dict[str, str]:
    return {
        str(row.get("extension") or ""): str(row.get("display_name") or "").strip()
        for row in list_aliases(path)
        if row.get("extension") and row.get("display_name")
    }


def upsert_alias(extension: str, display_name: str, path: Path | None = None) -> dict:
    ext = normalize_extension(extension)
    name = (display_name or "").strip()
    if not ext:
        raise ValueError("invalid extension")
    if not name:
        raise ValueError("display name required")
    ensure_extension_alias_table(path)
    now = _now()
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO extension_aliases(extension, display_name, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(extension) DO UPDATE SET
              display_name = excluded.display_name,
              updated_at = excluded.updated_at
            """,
            (ext, name, now),
        )
        row = conn.execute(
            "SELECT extension, display_name, updated_at FROM extension_aliases WHERE extension = ?",
            (ext,),
        ).fetchone()
    return row_to_dict(row) or {"extension": ext, "display_name": name}


def delete_alias(extension: str, path: Path | None = None) -> bool:
    ext = normalize_extension(extension)
    if not ext:
        return False
    ensure_extension_alias_table(path)
    with connect(path) as conn:
        cur = conn.execute(
            "DELETE FROM extension_aliases WHERE extension = ?", (ext,)
        )
        return bool(cur.rowcount)


def crm_phone_for_call(
    source_phone: str = "",
    connected_line: str = "",
    extension: str = "",
) -> str:
    """External party phone only — never treat a desk extension as a customer."""
    parties = resolve_call_parties(
        channel_extension=extension,
        caller=source_phone,
        connected_line=connected_line,
    )
    return parties.get("external_phone") or ""


def resolve_call_parties(
    *,
    channel: str = "",
    channel_extension: str = "",
    caller: str = "",
    connected_line: str = "",
) -> dict[str, Any]:
    """Who is local (our desk) vs remote on a monitored channel.

    On SIP/202, CallerIDNum is often 202 itself. The other party lives in
    ConnectedLineNum (outside number or the peer extension).
    """
    from server.call_summary import extension_from_channel
    from server.crm import normalize_phone

    local = normalize_extension(channel_extension) or normalize_extension(
        extension_from_channel(channel)
    )

    def _token(raw: str) -> str:
        phone = normalize_phone(raw)
        if len(phone) >= 9:
            return phone
        return normalize_extension(raw)

    connected = _token(connected_line)
    caller_tok = _token(caller)
    remote = ""
    if connected and connected != local:
        remote = connected
    elif caller_tok and caller_tok != local:
        remote = caller_tok

    external = remote if len(normalize_phone(remote)) >= 9 else ""
    return {
        "local_extension": local,
        "remote": remote,
        "external_phone": external,
        "is_internal": bool(remote and is_extension(remote)),
    }


def repair_extension_customer_links(path: Path | None = None) -> dict[str, int]:
    """Fix source_phone/extension from the manifest and re-link customers."""
    from server.crm import find_customer_by_phone, normalize_phone, refresh_call_counts
    from server.voice_catalog import load_manifest, save_manifest

    ensure_extension_alias_table(path)
    removed = 0
    relinked = 0
    cleared = 0
    rewritten = 0
    with connect(path) as conn:
        cur = conn.execute(
            """
            DELETE FROM contacts
            WHERE length(replace(replace(replace(phone,'-',''),' ',''),'+','')) BETWEEN 2 AND 5
            """
        )
        removed = int(cur.rowcount or 0)
        rows = conn.execute(
            "SELECT id, source_phone, extension, customer_id, channel FROM calls"
        ).fetchall()

    for row in rows:
        cid = str(row["id"])
        man = load_manifest(cid) or {}
        parties = resolve_call_parties(
            channel=str(row["channel"] or man.get("channel") or ""),
            channel_extension=str(row["extension"] or ""),
            caller=str(man.get("caller") or row["source_phone"] or ""),
            connected_line=str(man.get("connected_line") or ""),
        )
        local = parties["local_extension"] or str(row["extension"] or "")
        remote = parties["remote"]
        source = remote or str(row["source_phone"] or "")
        if (
            (local and local != str(row["extension"] or ""))
            or (source and source != str(row["source_phone"] or ""))
        ):
            with connect(path) as conn:
                conn.execute(
                    "UPDATE calls SET extension = ?, source_phone = ? WHERE id = ?",
                    (local or row["extension"], source, cid),
                )
            rewritten += 1
            try:
                save_manifest(
                    cid,
                    {
                        **man,
                        "caller": man.get("caller") or source,
                        "connected_line": man.get("connected_line") or remote,
                        "remote_party": remote,
                        "local_extension": local,
                    },
                )
            except Exception:
                pass

        external = parties.get("external_phone") or ""
        new_customer = None
        if external:
            found = find_customer_by_phone(external, path=path)
            if found:
                new_customer = found["id"]
            else:
                # Create/update CRM from the real outside number when missing.
                from server.crm import upsert_customer_from_call
                from server.voice_catalog import load_segments

                text = str(man.get("text") or "")
                if not text:
                    try:
                        segs = load_segments(cid)
                        text = "\n".join(
                            str(s.get("text") or "") for s in segs if s.get("text")
                        )
                    except Exception:
                        text = ""
                created = upsert_customer_from_call(
                    source_phone=external, transcript=text, path=path
                )
                if created:
                    new_customer = created["id"]
        with connect(path) as conn:
            if new_customer:
                conn.execute(
                    "UPDATE calls SET customer_id = ? WHERE id = ?",
                    (new_customer, cid),
                )
                relinked += 1
            elif row["customer_id"] and (
                is_extension(str(row["source_phone"] or ""))
                or parties.get("is_internal")
            ):
                conn.execute(
                    "UPDATE calls SET customer_id = NULL WHERE id = ?",
                    (cid,),
                )
                cleared += 1

    refresh_call_counts(path=path)
    return {
        "contacts_removed": removed,
        "relinked": relinked,
        "cleared": cleared,
        "rewritten": rewritten,
    }
