"""Audit PBX outcomes that never become live MixMonitor recordings.

Outbound dials that end with NO ANSWER / BUSY / CANCEL still matter for CRM
and Tika ticket history — agents manually typed these into ticket notes before.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from server.crm import normalize_phone
from server.extension_aliases import is_desk_extension, normalize_extension

logger = logging.getLogger(__name__)

UNANSWERED_DIAL_STATUSES = {
    "NOANSWER",
    "NO ANSWER",
    "BUSY",
    "CANCEL",
    "CANCELLED",
    "CHANUNAVAIL",
    "CONGESTION",
    "DONTCALL",
    "INVALIDARGS",
}

_DIAL_PHONE_RE = re.compile(
    r"(?:SIP|PJSIP|IAX2|DAHDI)/[^/]+/(\+?\d{9,15})\b|exten[=:]?\s*(\+?\d{9,15})\b",
    re.IGNORECASE,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def dial_status_label(status: str) -> str:
    s = (status or "").strip().upper().replace(" ", "")
    if "NOANSWER" in s:
        return "לא עונה"
    if s == "BUSY":
        return "תפוס"
    if s in {"CANCEL", "CANCELLED"}:
        return "בוטל"
    if s in {"CHANUNAVAIL", "CONGESTION"}:
        return "לא זמין"
    return (status or "לא נענה").strip() or "לא נענה"


def extract_external_dial_target(*candidates: str) -> str:
    """Best-effort outside number from DialString / Exten / Destination fields.

    Prefer structured DialString forms like ``SIP/012/0509311042,300,`` over
    digit-stripping the whole string (which would glue trunk + phone + timeout).
    """
    for raw in candidates:
        text = str(raw or "").strip()
        if not text:
            continue
        for match in _DIAL_PHONE_RE.finditer(text):
            token = match.group(1) or match.group(2) or ""
            phone = normalize_phone(token)
            if len(phone) >= 9 and not is_desk_extension(phone):
                return phone
        # Digits after last slash, before comma/options: SIP/012/0509311042,300
        after_slash = re.search(
            r"/(\+?\d[\d\-\s]{7,18})(?:,|$)",
            text,
        )
        if after_slash:
            phone = normalize_phone(after_slash.group(1))
            if len(phone) >= 9 and not is_desk_extension(phone):
                return phone
        # Bare phone / Exten fields (no tech prefix)
        if "/" not in text and "," not in text:
            phone = normalize_phone(text)
            if len(phone) >= 9 and not is_desk_extension(phone):
                return phone
        # Trailing 9–15 digit run (e.g. ConnectedLineNum leftovers)
        tail = re.search(r"(\d{9,15})\s*(?:,|$)", text.replace("-", "").replace(" ", ""))
        if tail:
            phone = normalize_phone(tail.group(1))
            if len(phone) >= 9 and not is_desk_extension(phone):
                return phone
    return ""


def is_internal_to_external_dial(event: dict[str, str]) -> bool:
    """True when a desk extension is dialing an outside number.

    That call must not open a new Tika ticket. A later summary can still
    attach to a ticket that already exists for the number.
    """
    from server.call_summary import extension_from_channel

    ext = normalize_extension(extension_from_channel(event.get("Channel") or ""))
    if not ext:
        ext = normalize_extension(event.get("CallerIDNum") or "")
    if not is_desk_extension(ext):
        return False
    dest = event.get("Destination") or ""
    dest_ext = normalize_extension(extension_from_channel(dest)) if dest else ""
    if dest_ext and is_desk_extension(dest_ext):
        return False
    phone = extract_external_dial_target(
        event.get("DialString") or event.get("Dialstring") or "",
        event.get("ConnectedLineNum") or "",
        event.get("DestCallerIDNum") or "",
        event.get("Exten") or "",
        event.get("Destination") or "",
    )
    return bool(phone)


def unanswered_audit_text(*, extension: str, phone: str, status: str, when_local: str = "") -> str:
    label = dial_status_label(status)
    stamp = when_local or datetime.now().astimezone().strftime("%H:%M")
    ext = normalize_extension(extension) or (extension or "").strip() or "?"
    return f"{stamp} — {label} (חיוג יוצא) משלוחה {ext} אל {phone}"


def record_unanswered_outbound(
    *,
    call_id: str,
    extension: str,
    phone: str,
    status: str,
    started_at: str,
    ended_at: str = "",
    channel: str = "",
    uniqueid: str = "",
    duration_seconds: int | None = None,
    path: Path | None = None,
    push_tika: bool = True,
) -> Optional[dict[str, Any]]:
    """Persist an unanswered outbound dial and optionally push it to Tika."""
    from server.crm import get_call, save_analyzed_call
    from server.share_ids import ensure_call_share_uuid
    from server.tika_contacts import push_call_summary, store_call_tika

    phone_n = normalize_phone(phone)
    ext = normalize_extension(extension)
    if len(phone_n) < 9 or not is_desk_extension(ext):
        return None
    cid = (call_id or uniqueid or "").strip()
    if not cid:
        return None
    existing = get_call(cid, path=path)
    if existing and (existing.get("transcript") or existing.get("summary")):
        # Do not overwrite a real answered recording with an audit stub.
        summary = str(existing.get("summary") or "")
        is_audit = "חיוג יוצא" in summary or any(
            label in summary for label in ("לא עונה", "תפוס", "בוטל", "לא זמין")
        )
        if not is_audit:
            return existing

    try:
        start_dt = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=timezone.utc)
        when_local = start_dt.astimezone().strftime("%H:%M")
    except ValueError:
        start_dt = datetime.now(timezone.utc)
        when_local = start_dt.astimezone().strftime("%H:%M")

    audit = unanswered_audit_text(
        extension=ext, phone=phone_n, status=status, when_local=when_local
    )
    end_iso = (ended_at or "").strip() or _now_iso()
    if duration_seconds is None:
        try:
            end_dt = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
            if end_dt.tzinfo is None:
                end_dt = end_dt.replace(tzinfo=timezone.utc)
            duration_seconds = max(0, int((end_dt - start_dt).total_seconds()))
        except ValueError:
            duration_seconds = 0

    row = save_analyzed_call(
        call_id=cid,
        started_at=start_dt.isoformat(),
        ended_at=end_iso,
        extension=ext,
        source_phone=phone_n,
        channel=channel,
        uniqueid=uniqueid or cid,
        transcript=audit,
        summary=audit,
        language="he",
        speakers=[],
        audio={},
        path=path,
    )
    if not push_tika:
        return row

    share = str(row.get("share_uuid") or "").strip()
    if not share:
        share = ensure_call_share_uuid(cid, path=path) or ""
    try:
        from server.config import share_url

        recording = share_url(share) if share else ""
    except Exception:
        recording = ""
    tika = push_call_summary(
        external_id=cid,
        phone=phone_n,
        summary=audit,
        started_at=start_dt.isoformat(),
        duration_seconds=duration_seconds,
        direction="outbound",
        transcript=audit,
        call_uuid=share,
        recording_url=recording,
    )
    if tika:
        store_call_tika(cid, {**tika, "kind": "unanswered_outbound"}, path=path, merge=True)
        row = get_call(cid, path=path) or row
        logger.info(
            "unanswered outbound audit %s ext=%s phone…%s status=%s tika_linked=%s",
            cid,
            ext,
            phone_n[-4:],
            status,
            bool(tika.get("linked")),
        )
    else:
        logger.info(
            "unanswered outbound audit saved locally %s ext=%s phone…%s (tika push skipped/failed)",
            cid,
            ext,
            phone_n[-4:],
        )
    return row


def record_unanswered_outbound_from_ami(event: dict[str, str], *, path: Path | None = None) -> Optional[dict[str, Any]]:
    """Handle Asterisk Dial End events that never answered."""
    from server.call_summary import extension_from_channel

    status = (event.get("DialStatus") or event.get("Dialstatus") or "").strip().upper()
    if status.replace(" ", "") not in {s.replace(" ", "") for s in UNANSWERED_DIAL_STATUSES}:
        return None

    channel = event.get("Channel") or ""
    ext = normalize_extension(extension_from_channel(channel)) or normalize_extension(
        event.get("CallerIDNum") or ""
    )
    if not is_desk_extension(ext):
        return None

    phone = extract_external_dial_target(
        event.get("DialString") or event.get("Dialstring") or "",
        event.get("ConnectedLineNum") or "",
        event.get("DestCallerIDNum") or "",
        event.get("Exten") or "",
        event.get("Destination") or "",
        event.get("CallerIDNum") or "",
    )
    # Outbound: dialed party is external; ignore internal desk-to-desk misses.
    if not phone:
        return None

    uniqueid = (
        event.get("Uniqueid")
        or event.get("DestUniqueid")
        or event.get("Linkedid")
        or ""
    ).strip()
    if not uniqueid:
        return None
    # Stable id distinct from answered legs that may reuse related ids.
    call_id = f"{uniqueid}-noanswer"

    now = datetime.now(timezone.utc)
    # Dial End has no reliable start; approximate ring time from Duration if present.
    duration = None
    for key in ("Duration", "BillableSeconds", "RingTime"):
        raw = (event.get(key) or "").strip()
        if raw.isdigit():
            duration = int(raw)
            break
    started = now - timedelta(seconds=duration or 0)

    return record_unanswered_outbound(
        call_id=call_id,
        extension=ext,
        phone=phone,
        status=status,
        started_at=started.isoformat(),
        ended_at=now.isoformat(),
        channel=channel,
        uniqueid=uniqueid,
        duration_seconds=duration,
        path=path,
        push_tika=True,
    )
