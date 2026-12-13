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
# Desk peers are 200–209 style. Leading-zero peers (SIP/012-…) are trunks/IVR.
_DESK_RE = re.compile(r"^[1-9]\d{2,4}$")


def ensure_extension_alias_table(path: Path | None = None) -> None:
    ensure_db(path)
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def is_extension(value: str) -> bool:
    return bool(_EXT_RE.fullmatch((value or "").strip()))


def is_desk_extension(value: str) -> bool:
    """True for real agent desks; false for trunk peers like 012."""
    ext = normalize_extension(value)
    return bool(ext and _DESK_RE.fullmatch(ext))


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


def external_phone_from_secretary_transfer(
    *,
    remote_extension: str,
    started_at: str = "",
    call_id: str = "",
    path: Path | None = None,
    window_seconds: int = 180,
) -> str:
    """Recover the outside caller when a secretary transfers to another desk.

    Pattern seen on AMI: customer → secretary (e.g. 209) stores source_phone as
    050…; the attended/blind transfer to a technician (e.g. 201) only shows
    ConnectedLineNum=209, so the second leg looks "internal". Look back at the
    secretary's recent call for a real outside number.
    """
    from server.crm import normalize_phone

    peer = normalize_extension(remote_extension)
    if not is_desk_extension(peer) or not (started_at or "").strip():
        return ""
    ensure_db(path)
    cid = (call_id or "").strip()
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT id, source_phone, started_at
            FROM calls
            WHERE extension = ?
              AND (? = '' OR id != ?)
              AND started_at IS NOT NULL
              AND abs(
                strftime('%s', started_at) - strftime('%s', ?)
              ) BETWEEN 0 AND ?
            ORDER BY
              CASE
                WHEN strftime('%s', started_at) <= strftime('%s', ?) THEN 0
                ELSE 1
              END,
              abs(strftime('%s', started_at) - strftime('%s', ?)) ASC
            LIMIT 8
            """,
            (
                peer,
                cid,
                cid,
                started_at,
                int(window_seconds),
                started_at,
                started_at,
            ),
        ).fetchall()
    for row in rows:
        phone = normalize_phone(str(row["source_phone"] or ""))
        if len(phone) >= 9:
            return phone
    return ""


def crm_phone_for_call(
    source_phone: str = "",
    connected_line: str = "",
    extension: str = "",
    *,
    started_at: str = "",
    call_id: str = "",
    path: Path | None = None,
) -> str:
    """External party phone only — never treat a desk extension as a customer."""
    parties = resolve_call_parties(
        channel_extension=extension,
        caller=source_phone,
        connected_line=connected_line,
    )
    external = parties.get("external_phone") or ""
    if external:
        return external
    # Desk-to-desk after secretary transfer: inherit the original outside CLI.
    remote = str(parties.get("remote") or source_phone or connected_line or "")
    if is_desk_extension(remote):
        inherited = external_phone_from_secretary_transfer(
            remote_extension=remote,
            started_at=started_at,
            call_id=call_id,
            path=path,
        )
        if inherited:
            return inherited
    return ""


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

    Inbound trunks are named like SIP/012-… — that peer is not a desk. Prefer
    the answering desk from ConnectedLineNum and keep the outside CallerID.
    """
    from server.call_summary import extension_from_channel
    from server.crm import normalize_phone

    from_channel = normalize_extension(extension_from_channel(channel))
    from_arg = normalize_extension(channel_extension)
    # Prefer a real desk peer from the SIP channel over a stored trunk id (012).
    if is_desk_extension(from_channel):
        channel_peer = from_channel
    elif is_desk_extension(from_arg):
        channel_peer = from_arg
    else:
        channel_peer = from_channel or from_arg

    def _token(raw: str) -> str:
        phone = normalize_phone(raw)
        if len(phone) >= 9:
            return phone
        return normalize_extension(raw)

    connected = _token(connected_line)
    caller_tok = _token(caller)

    if is_desk_extension(channel_peer):
        local = channel_peer
    elif is_desk_extension(connected):
        local = normalize_extension(connected)
    elif is_desk_extension(caller_tok):
        local = normalize_extension(caller_tok)
    else:
        local = ""

    candidates: list[str] = []
    for tok in (connected, caller_tok):
        if tok and tok != local and tok not in candidates:
            # Skip leftover trunk peer ids (012) when looking for the remote party.
            if is_extension(tok) and not is_desk_extension(tok):
                continue
            candidates.append(tok)

    remote = ""
    for tok in candidates:
        if len(normalize_phone(tok)) >= 9:
            remote = tok
            break
    if not remote and candidates:
        remote = candidates[0]

    external = remote if len(normalize_phone(remote)) >= 9 else ""
    return {
        "local_extension": local,
        "remote": remote,
        "external_phone": external,
        "is_internal": bool(remote and is_desk_extension(remote)),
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
            """
            SELECT id, source_phone, extension, customer_id, channel, started_at
            FROM calls
            """
        ).fetchall()

    for row in rows:
        cid = str(row["id"])
        man = load_manifest(cid) or {}
        stored_ext = str(row["extension"] or "")
        parties = resolve_call_parties(
            channel=str(row["channel"] or man.get("channel") or ""),
            channel_extension=stored_ext,
            caller=str(man.get("caller") or row["source_phone"] or ""),
            connected_line=str(man.get("connected_line") or ""),
        )
        # Never keep trunk peers (012). Prefer resolved desk; else clear.
        if parties["local_extension"]:
            local = parties["local_extension"]
        elif is_desk_extension(stored_ext):
            local = stored_ext
        else:
            local = ""
        remote = parties["remote"]
        source = remote or str(row["source_phone"] or "")
        # Drop leftover trunk ids wrongly stored as the remote party.
        if is_extension(source) and not is_desk_extension(source) and remote:
            source = remote
        if is_extension(source) and not is_desk_extension(source) and local == source:
            source = ""
        # Secretary transfer: recover outside CLI from the transferring desk's call.
        if is_desk_extension(source) or not source:
            inherited = external_phone_from_secretary_transfer(
                remote_extension=source or remote,
                started_at=str(row["started_at"] or ""),
                call_id=cid,
                path=path,
            )
            if inherited:
                source = inherited
                remote = inherited
                parties["remote"] = inherited
                parties["external_phone"] = inherited
                parties["is_internal"] = False
        # Trunk MixMonitor leg: adopt the answering desk from the parallel SIP/2xx call.
        if not local and len(normalize_phone(source)) >= 9:
            with connect(path) as conn:
                sib = conn.execute(
                    """
                    SELECT extension FROM calls
                    WHERE id != ?
                      AND source_phone = ?
                      AND extension GLOB '[1-9]*'
                      AND abs(
                        strftime('%s', started_at) - strftime('%s', ?)
                      ) BETWEEN 0 AND 180
                    ORDER BY started_at
                    LIMIT 1
                    """,
                    (cid, source, str(row["started_at"] or "")),
                ).fetchone()
            if sib and is_desk_extension(str(sib["extension"] or "")):
                local = str(sib["extension"])
        if local != stored_ext or (source and source != str(row["source_phone"] or "")):
            with connect(path) as conn:
                conn.execute(
                    "UPDATE calls SET extension = ?, source_phone = ? WHERE id = ?",
                    (local, source, cid),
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
