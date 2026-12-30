"""Tika customer-contact directory and call sync.

The same TIKA_API_CONTACTS_QUERY key is sent only in the X-API-Key header.
It can look up, read, create, and update contacts, search customers, push
call summaries and reminders, and use the duplex call channel. A short
extension is not a phone and is never sent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from server.config import load_dotenv
from server.crm import normalize_phone
from server.db import connect

logger = logging.getLogger(__name__)

DEFAULT_CONTACTS_URL = "https://tika.trot.co.il/api/contacts/by-phone"
DEFAULT_SUMMARIES_URL = "https://tika.trot.co.il/api/calls/summaries"
DEFAULT_REMINDERS_URL = "https://tika.trot.co.il/api/calls/reminders"
_MIN_PHONE = 9


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split())


def contacts_api_key() -> str:
    """Read the key at call time so a .env edit is picked up without a restart."""
    load_dotenv()
    return os.getenv("TIKA_API_CONTACTS_QUERY", "").strip().strip("'").strip('"')


def contacts_api_url() -> str:
    load_dotenv()
    return (os.getenv("TIKA_CONTACTS_URL") or DEFAULT_CONTACTS_URL).strip()


def summaries_api_url() -> str:
    load_dotenv()
    return (os.getenv("TIKA_SUMMARIES_URL") or DEFAULT_SUMMARIES_URL).strip()


def reminders_api_url() -> str:
    load_dotenv()
    return (os.getenv("TIKA_REMINDERS_URL") or DEFAULT_REMINDERS_URL).strip()


def tika_origin() -> str:
    parsed = urlparse(contacts_api_url())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "https://tika.trot.co.il"


def tika_request(
    method: str,
    path: str,
    *,
    params: Optional[dict[str, Any]] = None,
    body: Optional[dict[str, Any]] = None,
    timeout: float = 12,
) -> tuple[int, Any]:
    """Call a Tika path. The API key stays in the header, never in the URL."""
    key = contacts_api_key()
    if not key:
        return 0, None
    query = {
        str(name): value
        for name, value in (params or {}).items()
        if value not in (None, "")
    }
    url = tika_origin() + path
    if query:
        url += "?" + urllib.parse.urlencode(query)
    data = None
    headers = {"X-API-Key": key, "Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            code = int(getattr(response, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"detail": raw[:240]}
        logger.warning("tika %s %s HTTP %s", method, path, exc.code)
        return int(exc.code), parsed
    except Exception:
        logger.warning("tika %s %s failed", method, path, exc_info=True)
        return 0, None
    if not raw:
        return code, {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return code, None
    return code, parsed


def fetch_permissions() -> dict[str, Any]:
    code, data = tika_request("GET", "/api/contacts/permissions")
    permissions = []
    channel: dict[str, Any] = {}
    if code == 200 and isinstance(data, dict):
        permissions = [str(item) for item in (data.get("permissions") or [])]
        channel = data.get("channel") if isinstance(data.get("channel"), dict) else {}
    return {
        "ok": code == 200,
        "permissions": permissions,
        "writable": "contacts.create" in permissions,
        "channel": channel,
    }


def search_customers(query: str) -> Optional[list[dict[str, Any]]]:
    text = _clean(query)
    if len(text) < 2:
        return []
    code, data = tika_request("GET", "/api/contacts/customers", params={"q": text})
    if code != 200 or not isinstance(data, dict):
        return None
    rows = data.get("customers")
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def customer_choices(*queries: str) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for query in queries:
        rows = search_customers(query)
        if not rows:
            continue
        for row in rows:
            key = str(row.get("id") or "")
            if key:
                found[key] = row
    return list(found.values())


def create_contact(payload: dict[str, Any]) -> tuple[int, Any]:
    return tika_request("POST", "/api/contacts", body=payload)


def update_contact(contact_id: Any, payload: dict[str, Any]) -> tuple[int, Any]:
    return tika_request("PATCH", f"/api/contacts/{contact_id}", body=payload)


def _contact_notes(company: str, notes: str) -> str:
    org = _clean(company)
    text = _clean(notes)
    if org and org not in text:
        return f"{org} · {text}" if text else org
    return text


def push_contact(
    *,
    name: str,
    phone: str,
    customer_id: Any = None,
    customer_name: str = "",
    company: str = "",
    notes: str = "",
    call_uuid: str = "",
) -> dict[str, Any]:
    """Create or update the Tika contact that owns this phone."""
    number = external_phone(phone)
    if not number:
        return {"ok": False, "reason": "no_phone", "writable": False}
    permissions = fetch_permissions()
    allowed = set(permissions.get("permissions") or [])
    if "contacts.create" not in allowed and "contacts.update" not in allowed:
        return {"ok": False, "reason": "not_writable", "writable": False}
    payload: dict[str, Any] = {
        "name": _clean(name),
        "phone": number,
        "notes": _contact_notes(company, notes),
    }
    token = _clean(call_uuid)
    if token:
        payload["call_uuid"] = token
    matches = lookup_matches(number, refresh=True)
    if matches is None:
        matches = []
    chosen = None
    if customer_id not in (None, ""):
        for match in matches:
            if str(match.get("customer_id") or "") == str(customer_id) and match.get("id"):
                chosen = match
                break
    if chosen is None and len(matches) == 1 and matches[0].get("id"):
        chosen = matches[0]
    if chosen is not None and "contacts.update" in allowed:
        code, data = update_contact(chosen["id"], payload)
        contact = data.get("contact") if isinstance(data, dict) else None
        if code == 200 and isinstance(contact, dict):
            lookup_matches(number, refresh=True)
            return {
                "ok": True,
                "action": "updated",
                "created": False,
                "reason": "",
                "status": code,
                "writable": True,
                "contact": contact,
                "customer_id": contact.get("customer_id") or chosen.get("customer_id"),
            }
        if code not in {404, 0}:
            return {
                "ok": False,
                "action": "updated",
                "created": False,
                "reason": "tika_failed",
                "status": code,
                "writable": True,
                "contact": {},
            }
    resolved = customer_id
    choices = customer_choices(customer_name, company)
    if resolved in (None, ""):
        if len(choices) == 1:
            resolved = choices[0].get("id")
        elif len(choices) > 1:
            return {
                "ok": False,
                "reason": "needs_customer",
                "writable": True,
                "customers": choices,
            }
        else:
            return {"ok": False, "reason": "no_customer", "writable": True, "customers": []}
    if "contacts.create" not in allowed:
        return {"ok": False, "reason": "not_writable", "writable": False}
    create_body = {**payload, "customer_id": int(resolved)}
    code, data = create_contact(create_body)
    contact = data.get("contact") if isinstance(data, dict) else None
    if code == 409:
        return {
            "ok": False,
            "reason": "needs_customer",
            "writable": True,
            "status": code,
            "customers": choices,
        }
    created = bool(data.get("created")) if isinstance(data, dict) else False
    if code == 200 and isinstance(contact, dict):
        lookup_matches(number, refresh=True)
    return {
        "ok": code == 200 and isinstance(contact, dict),
        "action": "created" if created else "updated",
        "created": created,
        "reason": "" if code == 200 else "tika_failed",
        "status": code,
        "writable": True,
        "contact": contact or {},
        "customer_id": (contact or {}).get("customer_id") or resolved,
        "customers": choices,
    }


def identity_from_matches(matches: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """One person when the number belongs to one contact, otherwise the company.

    A shorter duplicate of the same person (same company and email) is dropped.
    Several people on one switchboard stay under the company, with their names
    listed in ``contacts``.
    """
    people: list[dict[str, str]] = []
    for match in matches or []:
        person = _clean(
            f"{_clean(match.get('first_name'))} {_clean(match.get('last_name'))}"
        )
        people.append(
            {
                "person": person,
                "company": _clean(match.get("customer_name")),
                "email": _clean(match.get("email")),
            }
        )
    if not people:
        return None

    def _same_party(left: dict[str, str], right: dict[str, str]) -> bool:
        if left["company"] != right["company"]:
            return False
        if (
            left["email"]
            and right["email"]
            and left["email"].lower() != right["email"].lower()
        ):
            return False
        return True

    kept: list[dict[str, str]] = []
    for person in people:
        shorter = False
        for other in people:
            if other is person or not _same_party(person, other):
                continue
            if (
                person["person"]
                and other["person"]
                and person["person"] != other["person"]
                and person["person"] in other["person"]
                and len(other["person"]) > len(person["person"])
            ):
                shorter = True
                break
        if not shorter:
            kept.append(person)

    unique: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for person in kept:
        key = (person["person"], person["company"], person["email"].lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(person)

    companies: list[str] = []
    persons: list[str] = []
    for person in unique:
        if person["company"] and person["company"] not in companies:
            companies.append(person["company"])
        if person["person"] and person["person"] not in persons:
            persons.append(person["person"])

    if len(persons) == 1:
        email = next((item["email"] for item in unique if item["email"]), "")
        company = companies[0] if companies else ""
        return {
            "name": persons[0],
            "company": "" if company == persons[0] else company,
            "email": email,
            "contacts": persons,
        }

    label = companies[0] if len(companies) == 1 else (persons[0] if persons else "")
    if not label and companies:
        label = companies[0]
    if not label:
        return None
    return {
        "name": label,
        "company": companies[0] if len(companies) == 1 else "",
        "email": "",
        "contacts": persons,
    }


def _ensure_cache(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tika_contacts (
              phone TEXT PRIMARY KEY,
              matches_json TEXT NOT NULL,
              looked_up_at TEXT NOT NULL
            )
            """
        )


def _cached_matches(phone: str, path: Path | None = None) -> Optional[list[dict[str, Any]]]:
    _ensure_cache(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT matches_json FROM tika_contacts WHERE phone = ?",
            (phone,),
        ).fetchone()
    if row is None:
        return None
    try:
        data = json.loads(row["matches_json"])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


def _store_matches(
    phone: str, matches: list[dict[str, Any]], path: Path | None = None
) -> None:
    _ensure_cache(path)
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO tika_contacts(phone, matches_json, looked_up_at)
            VALUES (?, ?, ?)
            ON CONFLICT(phone) DO UPDATE SET
              matches_json = excluded.matches_json,
              looked_up_at = excluded.looked_up_at
            """,
            (phone, json.dumps(matches, ensure_ascii=False), _now()),
        )


def fetch_matches(phone: str) -> Optional[list[dict[str, Any]]]:
    """Query Tika. None means the request failed and must not be cached."""
    key = contacts_api_key()
    if not key:
        logger.info("tika contacts lookup skipped; TIKA_API_CONTACTS_QUERY is empty")
        return None
    url = contacts_api_url() + "?" + urllib.parse.urlencode({"phone": phone})
    request = urllib.request.Request(
        url,
        headers={"X-API-Key": key, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        logger.warning("tika contacts lookup HTTP %s for phone ending %s", exc.code, phone[-4:])
        return None
    except Exception:
        logger.warning("tika contacts lookup failed for phone ending %s", phone[-4:], exc_info=True)
        return None
    matches = payload.get("matches") if isinstance(payload, dict) else None
    if not isinstance(matches, list):
        return None
    return [item for item in matches if isinstance(item, dict)]


def lookup_matches(
    phone: str, *, path: Path | None = None, refresh: bool = False
) -> Optional[list[dict[str, Any]]]:
    """Cached Tika matches. None on failure, [] when the number is unknown.

    ``refresh`` skips the cache and stores whatever Tika returns now, so a
    contact added after the last lookup is visible.
    """
    normalized = normalize_phone(phone)
    if len(normalized) < _MIN_PHONE:
        return []
    if not refresh:
        cached = _cached_matches(normalized, path=path)
        if cached is not None:
            return cached
    matches = fetch_matches(normalized)
    if matches is None:
        return None
    _store_matches(normalized, matches, path=path)
    return matches


def lookup_identity(
    phone: str, *, path: Path | None = None, refresh: bool = False
) -> Optional[dict[str, Any]]:
    matches = lookup_matches(phone, path=path, refresh=refresh)
    if not matches:
        return None
    return identity_from_matches(matches)


def external_phone(source_phone: str = "", caller: str = "", connected_line: str = "") -> str:
    """The outside number on a call. An extension is not a customer phone."""
    for raw in (source_phone, caller, connected_line):
        phone = normalize_phone(raw)
        if len(phone) >= _MIN_PHONE:
            return phone
    return ""


def _duration_seconds(started_at: str, ended_at: str) -> int | None:
    def _parse(raw: str) -> Optional[datetime]:
        text = (raw or "").strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    start = _parse(started_at)
    end = _parse(ended_at)
    if not start or not end:
        return None
    secs = int((end - start).total_seconds())
    return secs if secs >= 0 else None


def push_call_summary(
    *,
    external_id: str,
    phone: str,
    summary: str,
    started_at: str = "",
    duration_seconds: int | None = None,
    direction: str = "inbound",
    transcript: str = "",
    call_uuid: str = "",
    recording_url: str = "",
) -> Optional[dict[str, Any]]:
    """POST a PBX call summary to Tika for open-ticket linking.

    Returns the parsed JSON body, or None when the request was skipped/failed.
    """
    key = contacts_api_key()
    if not key:
        logger.info("tika summary push skipped; TIKA_API_CONTACTS_QUERY is empty")
        return None
    phone_n = normalize_phone(phone)
    if len(phone_n) < _MIN_PHONE:
        logger.info(
            "tika summary push skipped; phone too short for %s",
            (external_id or "")[:24],
        )
        return None
    summary_s = (summary or "").strip()
    if not summary_s:
        return None
    payload: dict[str, Any] = {
        "external_id": (external_id or "").strip(),
        "phone": phone_n,
        "summary": summary_s,
        "direction": (direction or "inbound").strip() or "inbound",
    }
    if started_at:
        payload["started_at"] = started_at
    if duration_seconds is not None and duration_seconds >= 0:
        payload["duration_seconds"] = int(duration_seconds)
    transcript_s = (transcript or "").strip()
    if transcript_s:
        payload["transcript"] = transcript_s[:200_000]
    uuid_s = (call_uuid or "").strip()
    if uuid_s:
        payload["call_uuid"] = uuid_s
    url_s = (recording_url or "").strip()
    if url_s.startswith(("http://", "https://")):
        payload["recording_url"] = url_s

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        summaries_api_url(),
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": key,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        logger.warning(
            "tika summary push HTTP %s for %s phone…%s %s",
            exc.code,
            (external_id or "")[:24],
            phone_n[-4:],
            detail,
        )
        return None
    except Exception:
        logger.warning(
            "tika summary push failed for %s",
            (external_id or "")[:24],
            exc_info=True,
        )
        return None
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        logger.warning("tika summary push returned non-JSON for %s", external_id)
        return None
    return data if isinstance(data, dict) else None


def remind_at_from_event(event_at: str, *, lead_minutes: int = 5) -> str:
    """PBX API wants flash time (= event − 5m). Manual Tika UI uses event time."""
    from datetime import timedelta

    text = (event_at or "").strip()
    if not text:
        return ""
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    flash = when - timedelta(minutes=max(0, int(lead_minutes)))
    return flash.isoformat()


def push_ticket_reminder(
    *,
    external_id: str,
    ticket_id: int | str,
    message: str,
    remind_at: str = "",
    event_at: str = "",
    call_uuid: str = "",
) -> Optional[dict[str, Any]]:
    """POST a ticket reminder to Tika.

    For this PBX endpoint, ``remind_at`` is the **flash** time on signed-in
    pages (typically event − 5 minutes). Tika stores the real event as
    ``remind_at + 5 minutes`` and returns both ``remind_at`` / ``event_at``.
    Pass ``event_at`` alone to derive the flash time automatically.
    """
    key = contacts_api_key()
    if not key:
        logger.info("tika reminder push skipped; TIKA_API_CONTACTS_QUERY is empty")
        return None
    ext = (external_id or "").strip()
    msg = (message or "").strip()
    when = (remind_at or "").strip()
    if not when and (event_at or "").strip():
        when = remind_at_from_event(event_at)
    try:
        tid = int(ticket_id)
    except (TypeError, ValueError):
        tid = 0
    if not ext or not msg or not when or tid <= 0:
        logger.info("tika reminder push skipped; missing fields for %s", ext[:24])
        return None
    payload: dict[str, Any] = {
        "external_id": ext,
        "ticket_id": tid,
        "message": msg,
        "remind_at": when,
    }
    uuid_s = (call_uuid or "").strip()
    if uuid_s:
        payload["call_uuid"] = uuid_s

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        reminders_api_url(),
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-API-Key": key,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        logger.warning(
            "tika reminder push HTTP %s for ticket %s %s",
            exc.code,
            tid,
            detail,
        )
        return None
    except Exception:
        logger.warning(
            "tika reminder push failed for ticket %s",
            tid,
            exc_info=True,
        )
        return None
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        logger.warning("tika reminder push returned non-JSON for ticket %s", tid)
        return None
    return data if isinstance(data, dict) else None


_CLOSED_STATUSES = frozenset({"close", "closed", "סגורה", "סגור"})
_OPENISH_STATUSES = frozenset(
    {"open", "in_progress", "in-progress", "progress", "פתוחה", "פתוח", "בטיפול"}
)


def _ticket_status(raw: Any) -> str:
    return str(raw or "").strip().lower()


def _is_closed_ticket(ticket: dict[str, Any]) -> bool:
    return _ticket_status(ticket.get("status")) in _CLOSED_STATUSES


def normalize_tika_tickets(payload: dict[str, Any]) -> dict[str, Any]:
    """Split / merge ticket lists so closed tickets stay visible in the UI.

    Accepts ``open_tickets``, ``candidates``, ``tickets``, ``closed_tickets``,
    and ``recent_tickets``. Closed statuses are moved into ``closed_tickets``
    while open / in_progress stay in ``open_tickets`` / ``candidates``.
    """
    out = dict(payload or {})
    buckets = (
        out.get("open_tickets"),
        out.get("candidates"),
        out.get("tickets"),
        out.get("closed_tickets"),
        out.get("recent_tickets"),
    )
    by_id: dict[str, dict[str, Any]] = {}
    for group in buckets:
        if not isinstance(group, list):
            continue
        for item in group:
            if not isinstance(item, dict) or item.get("id") is None:
                continue
            key = str(item["id"])
            prev = by_id.get(key) or {}
            by_id[key] = {
                **prev,
                **item,
                "issue": item.get("issue") or prev.get("issue") or "",
                "status": item.get("status") or prev.get("status") or "",
            }
    openish: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    for ticket in by_id.values():
        status = _ticket_status(ticket.get("status"))
        if status in _CLOSED_STATUSES or (
            status and status not in _OPENISH_STATUSES and "close" in status
        ):
            closed.append(ticket)
        else:
            openish.append(ticket)
    openish.sort(key=lambda t: int(t["id"]) if str(t.get("id")).isdigit() else 0, reverse=True)
    closed.sort(key=lambda t: int(t["id"]) if str(t.get("id")).isdigit() else 0, reverse=True)
    # Preserve linked open_tickets order when Tika already chose winners.
    linked_raw = out.get("open_tickets") if isinstance(out.get("open_tickets"), list) else []
    linked_ids = {
        str(item.get("id"))
        for item in linked_raw
        if isinstance(item, dict) and item.get("id") is not None and not _is_closed_ticket(item)
    }
    linked = [t for t in openish if str(t.get("id")) in linked_ids] or [
        t for t in openish if out.get("linked") and len(openish) == 1
    ]
    candidates = list(openish)
    out["open_tickets"] = linked if out.get("linked") else [
        t for t in linked_raw if isinstance(t, dict) and not _is_closed_ticket(t)
    ]
    out["candidates"] = candidates
    out["closed_tickets"] = closed
    out["tickets"] = [*openish, *closed]
    return out


def store_call_tika(
    call_id: str,
    payload: dict[str, Any],
    *,
    path: Path | None = None,
    merge: bool = False,
) -> dict[str, Any]:
    """Persist Tika link result on the CRM call row."""
    from server.db import ensure_db

    ensure_db(path)
    cid = (call_id or "").strip()
    incoming = dict(payload or {})
    incoming_keys = set(incoming)
    stored = normalize_tika_tickets(incoming)
    if merge:
        with connect(path) as conn:
            row = conn.execute(
                "SELECT tika_json FROM calls WHERE id = ?", (cid,)
            ).fetchone()
        existing: dict[str, Any] = {}
        if row:
            try:
                existing = json.loads(row["tika_json"] or "{}")
            except json.JSONDecodeError:
                existing = {}
            if not isinstance(existing, dict):
                existing = {}
        merged = {**existing, **stored}
        # Nested reminder object replaces rather than deep-merging lists.
        if "reminder" in stored:
            merged["reminder"] = stored["reminder"]
        # A reminder-only update must not wipe tickets the summary already linked.
        # Keep a list when this payload did not mention it. An explicit empty
        # list still replaces. Closed tickets also survive a fresh push that
        # returns none.
        for key in ("closed_tickets", "tickets", "candidates", "open_tickets"):
            old = existing.get(key) if isinstance(existing.get(key), list) else []
            new = merged.get(key) if isinstance(merged.get(key), list) else []
            if key not in incoming_keys and old:
                merged[key] = old
            elif old and not new and key == "closed_tickets":
                merged[key] = old
        stored = normalize_tika_tickets(merged)
    stored["pushed_at"] = _now()
    with connect(path) as conn:
        conn.execute(
            "UPDATE calls SET tika_json = ? WHERE id = ?",
            (json.dumps(stored, ensure_ascii=False), cid),
        )
    return stored


def push_reminder_for_call(
    call_id: str,
    *,
    ticket_id: int | str | None = None,
    message: str = "",
    remind_at: str = "",
    event_at: str = "",
    path: Path | None = None,
) -> Optional[dict[str, Any]]:
    """Create/update a Tika ticket reminder for a linked CRM call.

    Prefer ``event_at`` (real action time); flash ``remind_at`` is derived as
    event − 5 minutes to match the PBX reminders API contract.
    """
    from server.crm import get_call
    from server.share_ids import ensure_call_share_uuid

    row = get_call(call_id, path=path)
    if not row:
        return None
    tika = row.get("tika") if isinstance(row.get("tika"), dict) else {}
    linked = tika.get("open_tickets") if isinstance(tika.get("open_tickets"), list) else []
    tid = ticket_id
    if tid is None and linked:
        tid = linked[0].get("id")
    if tid is None:
        logger.info("tika reminder skipped; no ticket for %s", call_id)
        return None
    share = str(row.get("share_uuid") or "").strip()
    if not share:
        share = ensure_call_share_uuid(str(row.get("id") or call_id), path=path) or ""
    msg = (message or "").strip()
    if not msg:
        company = str(tika.get("customer_name") or row.get("customer_company") or "").strip()
        subject = str(row.get("subject") or "").strip()
        msg = subject or (f"תזכורת לקריאה #{tid}" + (f" · {company}" if company else ""))
    when = (remind_at or "").strip()
    event = (event_at or "").strip()
    if not when and event:
        when = remind_at_from_event(event)
    if not when:
        logger.info(
            "tika reminder skipped; remind_at/event_at required for %s", call_id
        )
        return None
    # Stable upsert key: one active PBX reminder per ticket+call.
    external_id = f"pbx-reminder-{tid}-{str(row.get('id') or call_id)}"
    result = push_ticket_reminder(
        external_id=external_id,
        ticket_id=tid,
        message=msg,
        remind_at=when,
        call_uuid=share,
    )
    if not result:
        return None
    stored = store_call_tika(
        str(row.get("id") or call_id),
        {"reminder": result},
        path=path,
        merge=True,
    )
    return stored.get("reminder") if isinstance(stored.get("reminder"), dict) else result


def push_summary_for_call(
    call_id: str,
    *,
    path: Path | None = None,
    force: bool = False,
) -> Optional[dict[str, Any]]:
    """Push this call's Gemini summary to Tika and store open-ticket links."""
    from server.crm import get_call
    from server.extension_aliases import crm_phone_for_call

    row = get_call(call_id, path=path)
    if not row:
        return None
    from server.sentence_scores import call_quality_for_call, consistency_allows_tika

    quality = call_quality_for_call(str(row.get("id") or call_id))
    if not consistency_allows_tika(quality.get("consistency")):
        logger.info(
            "tika summary skipped for %s: consistency %.2f",
            call_id,
            float(quality["consistency"]),
        )
        return {
            "skipped": True,
            "reason": "low_consistency",
            "consistency": quality.get("consistency"),
            "asr_confidence": quality.get("asr_confidence"),
        }
    summary = str(row.get("summary") or "").strip()
    if not summary or summary.startswith("סיכום אוטומטי") or summary.lower().startswith(
        "auto summary:"
    ):
        return None
    existing = row.get("tika") if isinstance(row.get("tika"), dict) else {}
    if not existing:
        raw = row.get("tika_json")
        if isinstance(raw, str) and raw.strip():
            try:
                existing = json.loads(raw)
            except json.JSONDecodeError:
                existing = {}
    from server.config import share_url
    from server.share_ids import ensure_call_share_uuid

    share = str(row.get("share_uuid") or "").strip()
    if not share:
        share = ensure_call_share_uuid(str(row.get("id") or call_id), path=path) or ""
    recording = share_url(share) if share else ""
    summary_hash = hashlib.sha1(summary.encode("utf-8")).hexdigest()[:16]
    if (
        not force
        and isinstance(existing, dict)
        and existing.get("id") is not None
        and existing.get("summary_hash") == summary_hash
        and (not recording or existing.get("recording_url") == recording)
    ):
        return existing

    connected = ""
    direction = "inbound"
    try:
        from server.voice_catalog import CATALOG_ROOT

        safe = "".join(
            ch if ch.isalnum() or ch in "._-" else "-"
            for ch in str(row.get("id") or call_id)
        )
        manifest_path = CATALOG_ROOT / safe / "manifest.json"
        if manifest_path.exists():
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(man, dict):
                connected = str(man.get("connected_line") or man.get("caller") or "")
                stored_dir = str(man.get("direction") or "").strip()
                if stored_dir == "outbound":
                    direction = "outbound"
    except Exception:
        connected = ""
    phone = crm_phone_for_call(
        source_phone=str(row.get("source_phone") or ""),
        connected_line=connected,
        extension=str(row.get("extension") or ""),
        started_at=str(row.get("started_at") or ""),
        call_id=str(row.get("id") or call_id),
        path=path,
    )
    if len(normalize_phone(phone)) < _MIN_PHONE:
        phone = external_phone(
            str(row.get("source_phone") or ""),
            connected,
            str(row.get("extension") or ""),
        )
    duration = _duration_seconds(
        str(row.get("started_at") or ""),
        str(row.get("ended_at") or ""),
    )
    result = push_call_summary(
        external_id=str(row.get("id") or call_id),
        phone=phone,
        summary=summary,
        started_at=str(row.get("started_at") or ""),
        duration_seconds=duration,
        direction=direction,
        transcript=str(row.get("transcript") or ""),
        call_uuid=share,
        recording_url=recording,
    )
    if not result:
        return None
    result["summary_hash"] = summary_hash
    if share and not result.get("call_uuid"):
        result["call_uuid"] = share
    if recording and not result.get("recording_url"):
        result["recording_url"] = recording
    return store_call_tika(str(row.get("id") or call_id), result, path=path)


def _call_manifest(call_id: str) -> dict[str, Any]:
    from server.voice_catalog import CATALOG_ROOT

    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in call_id)
    file = CATALOG_ROOT / safe / "manifest.json"
    if not file.exists():
        return {}
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def query_call_contact(call_id: str, *, path: Path | None = None) -> dict[str, Any]:
    """Ask Tika again for this call's phone and link the contact."""
    from server.crm import get_call, refresh_call_counts, save_phone_identity

    cid = (call_id or "").strip()
    row = get_call(cid, path=path) if cid else None
    if not row:
        return {"ok": False, "reason": "missing"}
    manifest = _call_manifest(cid)
    phone = external_phone(
        str(row.get("source_phone") or ""),
        str(manifest.get("caller") or ""),
        str(manifest.get("connected_line") or ""),
    )
    if not phone:
        return {"ok": False, "reason": "no_phone"}
    matches = lookup_matches(phone, path=path, refresh=True)
    if matches is None:
        return {"ok": False, "reason": "tika_failed", "phone": phone}
    identity = identity_from_matches(matches) if matches else None
    if not identity:
        return {"ok": False, "reason": "not_found", "phone": phone}
    customer = save_phone_identity(phone, identity, path=path)
    if not customer:
        return {"ok": False, "reason": "not_found", "phone": phone}
    with connect(path) as conn:
        conn.execute(
            "UPDATE calls SET customer_id = ? WHERE id = ?",
            (customer["id"], cid),
        )
    refresh_call_counts(path=path)
    return {
        "ok": True,
        "reason": "linked",
        "phone": phone,
        "customer_id": customer.get("id"),
        "customer_name": customer.get("name") or "",
        "customer_company": customer.get("company") or "",
    }


def enrich_one_call_from_tika(
    call_id: str, *, path: Path | None = None, refresh: bool = False
) -> Optional[dict[str, Any]]:
    """Name + link one CRM call from Tika contacts (by outside phone)."""
    from server.crm import get_call, refresh_call_counts, save_phone_identity

    cid = (call_id or "").strip()
    if not cid:
        return None
    row = get_call(cid, path=path)
    if not row:
        return None
    manifest = _call_manifest(cid)
    phone = external_phone(
        str(row.get("source_phone") or ""),
        str(manifest.get("caller") or ""),
        str(manifest.get("connected_line") or ""),
    )
    if not phone:
        return None
    identity = lookup_identity(phone, path=path, refresh=refresh)
    if not identity:
        return None
    customer = save_phone_identity(phone, identity, path=path)
    if not customer:
        return None
    with connect(path) as conn:
        conn.execute(
            "UPDATE calls SET customer_id = ? WHERE id = ?",
            (customer["id"], cid),
        )
    refresh_call_counts(path=path)
    return {
        "call_id": cid,
        "phone": phone,
        "customer_id": customer.get("id"),
        "customer_name": customer.get("name"),
    }


def enrich_calls_from_tika(path: Path | None = None) -> dict[str, int]:
    """Name each call from Tika and point it at that customer."""
    from server.crm import refresh_call_counts, save_phone_identity

    _ensure_cache(path)
    with connect(path) as conn:
        calls = conn.execute(
            "SELECT id, source_phone FROM calls"
        ).fetchall()

    linked = 0
    named = 0
    missed = 0
    failed = 0
    seen: set[str] = set()
    for row in calls:
        manifest = _call_manifest(row["id"])
        phone = external_phone(
            row["source_phone"] or "",
            str(manifest.get("caller") or ""),
            str(manifest.get("connected_line") or ""),
        )
        if not phone:
            continue
        if phone not in seen:
            seen.add(phone)
            matches = lookup_matches(phone, path=path)
            if matches is None:
                failed += 1
                continue
            if not matches:
                missed += 1
                continue
            named += 1
        identity = lookup_identity(phone, path=path)
        if not identity:
            continue
        customer = save_phone_identity(phone, identity, path=path)
        if not customer:
            continue
        with connect(path) as conn:
            conn.execute(
                "UPDATE calls SET customer_id = ? WHERE id = ?",
                (customer["id"], row["id"]),
            )
        linked += 1
    refresh_call_counts(path=path)
    logger.info(
        "tika contacts: phones=%d named=%d missed=%d failed=%d calls=%d",
        len(seen),
        named,
        missed,
        failed,
        linked,
    )
    return {
        "phones": len(seen),
        "named": named,
        "missed": missed,
        "failed": failed,
        "calls": linked,
    }
