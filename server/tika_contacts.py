"""Look up a caller in the Tika CRM by full phone number.

The contacts endpoint accepts only TIKA_API_CONTACTS_QUERY in the X-API-Key
header. A short extension is not a phone and is never sent.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.config import load_dotenv
from server.crm import normalize_phone
from server.db import connect

logger = logging.getLogger(__name__)

DEFAULT_CONTACTS_URL = "https://tika.trot.co.il/api/contacts/by-phone"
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


def lookup_matches(phone: str, *, path: Path | None = None) -> Optional[list[dict[str, Any]]]:
    """Cached Tika matches. None on failure, [] when the number is unknown."""
    normalized = normalize_phone(phone)
    if len(normalized) < _MIN_PHONE:
        return []
    cached = _cached_matches(normalized, path=path)
    if cached is not None:
        return cached
    matches = fetch_matches(normalized)
    if matches is None:
        return None
    _store_matches(normalized, matches, path=path)
    return matches


def lookup_identity(phone: str, *, path: Path | None = None) -> Optional[dict[str, Any]]:
    matches = lookup_matches(phone, path=path)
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


def enrich_calls_from_tika(path: Path | None = None) -> dict[str, int]:
    """Name each call from Tika and point it at that customer."""
    from server.crm import refresh_call_counts, save_phone_identity
    from server.voice_catalog import CATALOG_ROOT

    def _manifest(call_id: str) -> dict[str, Any]:
        safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in call_id)
        file = CATALOG_ROOT / safe / "manifest.json"
        if not file.exists():
            return {}
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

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
        manifest = _manifest(row["id"])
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
