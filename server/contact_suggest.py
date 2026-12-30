"""Suggest a contact from the call, then save it on the local customer record.

Tika can be asked who owns a phone number. The current contacts key cannot
create a Tika contact, so a confirmed suggestion is stored locally and the
call is linked to that person.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable

logger = logging.getLogger(__name__)

_GARBAGE_NAMES = {
    "לא זוכרת",
    "לא זוכר",
    "אכתב איתך",
    "אני אכתב אותך",
    "אכתב אותך",
}
_HEBREW_WORD = r"[א-ת]{2,}"


def looks_unidentified(name: str, company: str = "") -> bool:
    person = " ".join(str(name or "").split())
    org = " ".join(str(company or "").split())
    if not person or person in _GARBAGE_NAMES or person.startswith("לקוח "):
        return True
    if "לא מזוהה" in person:
        return True
    if len(person.split()) > 4:
        return True
    if re.search(r"מחובר|מחוברת|אצטטל|ממוכשב|נתכם|אכתב|לא זוכר", person):
        return True
    if org and org == person:
        return False
    return False


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split())


def _normalize_company(company: str) -> str:
    org = _clean(company)
    if org.startswith("מ") and "טכנולוג" in org:
        return org[1:]
    return org


def _call_text(call: dict[str, Any]) -> str:
    parts = [
        str(call.get("summary") or ""),
        str(call.get("transcript") or call.get("text") or ""),
        str(call.get("subject") or ""),
    ]
    segments = call.get("segments") if isinstance(call.get("segments"), list) else []
    for seg in segments:
        if isinstance(seg, dict) and str(seg.get("text") or "").strip():
            parts.append(str(seg.get("text") or ""))
    return "\n".join(part for part in parts if part.strip())


def heuristic_suggestion(call: dict[str, Any]) -> dict[str, str]:
    text = _call_text(call)
    name = ""
    company = ""
    customer = ""
    match = re.search(
        rf"(?:זו|זה|שמי|מדברת|מדבר)\s+({_HEBREW_WORD}(?:\s+{_HEBREW_WORD})?)\s+מ({_HEBREW_WORD}(?:\s+{_HEBREW_WORD}){{0,3}})",
        text,
    )
    if match:
        name = _clean(match.group(1))
        company = _clean(match.group(2))
    if not name:
        greet = re.search(rf"(?:זו|זה|שמי)\s+({_HEBREW_WORD})\??", text)
        if greet:
            name = _clean(greet.group(1))
    if not company:
        company_match = re.search(
            rf"מ({_HEBREW_WORD}(?:\s+{_HEBREW_WORD}){{0,3}})",
            text,
        )
        if company_match:
            company = _clean(company_match.group(1))
    committee = re.search(rf"ועדת\s+({_HEBREW_WORD})", text)
    if committee:
        customer = f"ועדת {_clean(committee.group(1))}"
    elif re.search(r"הראל", text):
        customer = "הראל"
    notes = ""
    if customer and company and customer not in company:
        notes = f"פונה עבור {customer}"
    return {
        "name": name,
        "company": company,
        "customer": customer,
        "phone": _clean(call.get("source_phone")),
        "notes": notes,
        "source": "heuristic",
    }


def _parse_llm_json(content: str) -> dict[str, str]:
    text = str(content or "").strip()
    if not text:
        return {}
    fence = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not fence:
        return {}
    try:
        data = json.loads(fence.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        "name": _clean(data.get("name")),
        "company": _clean(data.get("company")),
        "customer": _clean(data.get("customer")),
        "notes": _clean(data.get("notes")),
    }


def _llm_suggestion(call: dict[str, Any]) -> dict[str, str]:
    import httpx

    from server.assistant import resolve_llm_config
    from server.call_summary import (
        DEFAULT_GEMINI_SUMMARY_MODEL,
        DEFAULT_OPENROUTER_SUMMARY_MODEL,
        OPENROUTER_CHAT_URL,
    )

    transcript = _call_text(call)[:6000]
    system = (
        "Extract the caller identity from a Hebrew support call. "
        "ASR often drops letters: מבר can be בר, אלי can be a shortened name. "
        "Return JSON only with keys name, company, customer, notes. "
        "name is the person speaking, not the support agent. "
        "company is the caller's own organization, without a leading מ. "
        "customer is the client they are calling about, such as ועדת הראל, if different. "
        "notes is one short Hebrew sentence about who they are. Empty string if unknown."
    )
    user = (
        f"Phone: {call.get('source_phone') or ''}\n"
        f"Current name: {call.get('customer_name') or ''}\n"
        f"Current company: {call.get('customer_company') or ''}\n"
        f"Transcript and summary:\n{transcript}"
    )
    cfg = resolve_llm_config()
    content = ""
    openrouter_key = str(cfg.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY") or "").strip()
    if openrouter_key:
        model = os.getenv("OPENROUTER_SUMMARY_MODEL") or DEFAULT_OPENROUTER_SUMMARY_MODEL
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": 400,
            "temperature": 0.1,
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                response = client.post(
                    OPENROUTER_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {openrouter_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
            raw = (((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
            content = str(raw or "")
        except Exception:
            logger.warning("contact suggestion via OpenRouter failed", exc_info=True)
    parsed = _parse_llm_json(content)
    if parsed.get("name") or parsed.get("company") or parsed.get("customer"):
        return parsed
    gemini_key = str(cfg.get("gemini_api_key") or "").strip()
    if not gemini_key:
        return {}
    model = os.getenv("GEMINI_SUMMARY_MODEL") or DEFAULT_GEMINI_SUMMARY_MODEL
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"maxOutputTokens": 400, "temperature": 0.1},
    }
    try:
        with httpx.Client(timeout=45.0) as client:
            response = client.post(
                url,
                json=payload,
                headers={"content-type": "application/json", "x-goog-api-key": gemini_key},
            )
            response.raise_for_status()
            data = response.json()
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        content = " ".join(str(part.get("text") or "") for part in parts)
    except Exception:
        logger.warning("contact suggestion via Gemini failed", exc_info=True)
        return {}
    return _parse_llm_json(content)


def suggest_contact_for_call(
    call_id: str,
    *,
    path=None,
    llm_fn: Callable[[dict[str, Any]], dict[str, str]] | None = None,
) -> dict[str, Any]:
    from server.crm import get_call
    from server.tika_contacts import customer_choices, external_phone, fetch_permissions, lookup_matches

    row = get_call(call_id, path=path)
    if not row:
        return {"ok": False, "reason": "missing"}
    phone = external_phone(str(row.get("source_phone") or ""))
    heuristic = heuristic_suggestion(row)
    extracted = (llm_fn or _llm_suggestion)(row) or {}
    name = _clean(extracted.get("name")) or heuristic["name"]
    company = _normalize_company(_clean(extracted.get("company")) or heuristic["company"])
    if heuristic["company"] and (
        not company or heuristic["company"] in company or company in heuristic["company"]
    ):
        company = heuristic["company"]
    customer = _clean(extracted.get("customer")) or heuristic["customer"]
    if heuristic["customer"] and (
        not customer or customer in heuristic["customer"]
    ):
        customer = heuristic["customer"]
    notes = _clean(extracted.get("notes"))
    if not notes or any(token in notes for token in ("תקלה", "פתרון", "סנטימנט")):
        notes = heuristic.get("notes") or notes
    if customer and company and customer not in company and customer not in notes:
        notes = notes or f"פונה עבור {customer}"
    tika_matches = lookup_matches(phone, path=path) if phone else []
    tika_found = bool(tika_matches)
    permissions = fetch_permissions()
    identified = not looks_unidentified(
        str(row.get("customer_name") or ""),
        str(row.get("customer_company") or ""),
    )
    return {
        "ok": True,
        "call_id": call_id,
        "phone": phone,
        "needed": bool(phone) and (not identified or not tika_found),
        "identified": identified,
        "tika_found": tika_found,
        "tika_writable": bool(permissions.get("writable")),
        "tika_customers": customer_choices(customer, company),
        "current_name": _clean(row.get("customer_name")),
        "current_company": _clean(row.get("customer_company")),
        "name": name,
        "company": company,
        "customer": customer,
        "notes": notes,
        "source": "llm" if extracted.get("name") or extracted.get("company") else heuristic["source"],
    }


def save_contact_for_call(
    call_id: str,
    *,
    name: str,
    company: str = "",
    phone: str = "",
    notes: str = "",
    customer: str = "",
    tika_customer_id: Any = None,
    path=None,
) -> dict[str, Any]:
    from server.crm import (
        create_customer,
        find_customer_by_phone,
        get_call,
        refresh_call_counts,
        update_customer,
    )
    from server.db import connect
    from server.tika_contacts import external_phone, push_contact, query_call_contact

    row = get_call(call_id, path=path)
    if not row:
        return {"ok": False, "reason": "missing"}
    phone = external_phone(phone or str(row.get("source_phone") or ""))
    name = _clean(name)
    company = _clean(company)
    customer = _clean(customer)
    notes = _clean(notes)
    if customer and customer not in notes:
        notes = (notes + " · " if notes else "") + f"פונה עבור {customer}"
    if not name and not phone:
        return {"ok": False, "reason": "name_or_phone"}
    existing = find_customer_by_phone(phone, path=path) if phone else None
    if existing:
        saved = update_customer(
            str(existing["id"]),
            name=name or str(existing.get("name") or ""),
            company=company,
            notes=notes or None,
            phone=phone,
            path=path,
        )
    else:
        saved = create_customer(
            name=name or f"לקוח {phone[-4:]}",
            company=company,
            phone=phone,
            notes=notes,
            path=path,
        )
    if not saved:
        return {"ok": False, "reason": "save_failed"}
    with connect(path) as conn:
        conn.execute(
            "UPDATE calls SET customer_id = ? WHERE id = ?",
            (saved["id"], call_id),
        )
        if phone:
            conn.execute(
                """
                UPDATE calls SET customer_id = ?
                WHERE source_phone = ? OR source_phone = ?
                """,
                (saved["id"], phone, str(row.get("source_phone") or "")),
            )
    refresh_call_counts(path=path)
    share = str(row.get("share_uuid") or "").strip()
    try:
        pushed = push_contact(
            name=name or str(saved.get("name") or ""),
            phone=phone,
            customer_id=tika_customer_id,
            customer_name=customer,
            company=company,
            notes=notes,
            call_uuid=share,
        )
    except Exception:
        logger.warning("Tika contact push failed", exc_info=True)
        pushed = {"ok": False, "reason": "tika_failed", "writable": False}
    if not pushed.get("ok") and pushed.get("reason") in {"", "not_writable", "tika_failed"}:
        try:
            looked = query_call_contact(call_id, path=path)
            if looked.get("ok"):
                pushed = {
                    "ok": True,
                    "action": "linked",
                    "created": False,
                    "reason": "linked",
                    "writable": bool(pushed.get("writable")),
                    "contact": {
                        "customer_name": looked.get("customer_company") or "",
                        "first_name": looked.get("customer_name") or "",
                    },
                }
        except Exception:
            logger.warning("Tika re-query after contact save failed", exc_info=True)
    updated = get_call(call_id, path=path) or {}
    return {
        "ok": True,
        "customer": saved,
        "call": updated,
        "tika": {
            "found": bool(pushed.get("ok")),
            "created": bool(pushed.get("created")),
            "action": pushed.get("action") or "",
            "reason": pushed.get("reason") or "",
            "writable": bool(pushed.get("writable")),
            "contact": pushed.get("contact") or {},
            "customers": pushed.get("customers") or [],
            "customer_id": pushed.get("customer_id"),
        },
    }
