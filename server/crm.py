"""CRM learning from PBX transcripts: customers, contacts, subjects, vibe, problems."""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.db import connect, row_to_dict

logger = logging.getLogger(__name__)

POSITIVE = (
    "תודה",
    "מעולה",
    "יופי",
    "סבבה",
    "נהדר",
    "מצוין",
    "אשמח",
    "thanks",
    "great",
    "perfect",
    "awesome",
)
# Short slang like "אש" / bare "שמח" false-hit inside "אשמח" — keep out.
NEGATIVE = (
    "כועס",
    "כועסת",
    "עצבני",
    "עצבנית",
    "גרוע",
    "בעיה",
    "תקלה",
    "לא עובד",
    "לא עובדים",
    "מאוכזב",
    "מאוכזבת",
    "תביעה",
    "לבטל",
    "לצעוק",
    "צועק",
    "צועקת",
    "צועקים",
    "צעקות",
    "צעקה",
    "מתלונן",
    "מתלוננת",
    "תלונה",
    "לא תחזרו",
    "לא חזרו",
    "לא חוזרים",
    "זכותי",
    "נראה לכם",
    "לא נותנים",
    "מזלזל",
    "מזלזלים",
    "חצוף",
    "חצופה",
    "angry",
    "terrible",
    "broken",
    "urgent",
    "complaint",
    "shout",
    "yelling",
)
# Conflict / raised-voice cues force a negative label even if the call ends politely.
STRONG_NEGATIVE = (
    "לצעוק",
    "צועק",
    "צועקת",
    "צועקים",
    "צעקות",
    "צעקה",
    "כועס",
    "כועסת",
    "עצבני",
    "עצבנית",
    "תביעה",
    "מאוכזב",
    "מאוכזבת",
    "תלונה",
    "מתלונן",
    "מתלוננת",
    "yelling",
    "shout",
)
PROBLEM_HINTS = (
    "תקלה",
    "לא עובד",
    "בעיה",
    "שגיאה",
    "נתק",
    "אינטרנט",
    "חשבונית",
    "תשלום",
    "משלוח",
    "איחור",
    "ביטול",
    "החזר",
    "תמיכה",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_phone(phone: str) -> str:
    digits = re.sub(r"\D+", "", phone or "")
    if digits.startswith("972") and len(digits) >= 11:
        digits = "0" + digits[3:]
    return digits


def normalize_problem(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return cleaned[:120]


def _phrase_hits(text: str, phrases: tuple[str, ...]) -> int:
    """Count phrase hits; require Hebrew/Latin boundaries for very short tokens."""
    hits = 0
    for phrase in phrases:
        p = (phrase or "").strip().lower()
        if not p:
            continue
        if len(p) <= 2:
            hits += len(
                re.findall(
                    rf"(?<![א-תa-z0-9]){re.escape(p)}(?![א-תa-z0-9])",
                    text,
                    flags=re.IGNORECASE,
                )
            )
        else:
            hits += text.count(p)
    return hits


def analyze_vibe(transcript: str) -> dict[str, Any]:
    text = (transcript or "").lower()
    pos = _phrase_hits(text, POSITIVE)
    neg = _phrase_hits(text, NEGATIVE)
    strong = _phrase_hits(text, STRONG_NEGATIVE)
    # Weight raised-voice / anger cues so a polite goodbye cannot mask them.
    weighted_neg = neg + strong
    score = 0.0
    if pos or weighted_neg:
        score = (pos - weighted_neg) / max(pos + weighted_neg, 1)
    if strong:
        score = min(score, -0.5)
    if score >= 0.35:
        label = "חיובי"
    elif score <= -0.35:
        label = "שלילי"
    else:
        label = "ניטרלי"
    return {
        "score": round(score, 3),
        "label": label,
        "positive_hits": pos,
        "negative_hits": neg,
        "strong_negative_hits": strong,
    }


def extract_subject(transcript: str, language: str = "he") -> str:
    lines = []
    for line in (transcript or "").splitlines() or [transcript or ""]:
        line = re.sub(r"^(?:נציג|לקוח|משולב)\s*:\s*", "", line).strip()
        if line:
            lines.append(line)
    text = re.sub(r"\s+", " ", " ".join(lines).strip())
    if not text:
        return "שיחה ללא תוכן" if language == "he" else "Empty call"
    parts = [part.strip(" -–—") for part in re.split(r"[.!?؟\n]+", text) if part.strip()]
    # Prefer a sentence that looks like the actual issue/request.
    for part in parts:
        low = part.lower()
        if len(part) >= 8 and any(hint in low for hint in PROBLEM_HINTS):
            return part[:80]
    for part in parts:
        if len(part) >= 12 and part not in {"שלום", "hello", "hi"}:
            return part[:80]
    for part in parts:
        if len(part) >= 8:
            return part[:80]
    return text[:80]


def extract_customer_name(transcript: str) -> str:
    patterns = [
        r"(?:שמי|שמי הוא|אני)\s+([א-ת]{2,}(?:\s+[א-ת]{2,}){0,2})",
        r"(?:קוראים לי|זה)\s+([א-ת]{2,}(?:\s+[א-ת]{2,}){0,2})",
        # Voicemail-style: "...יונתן שטרום, חברת ..."
        r"([א-ת]{2,}\s+[א-ת]{2,})\s*,\s*חבר[ת]?",
        r"(?:my name is|this is)\s+([A-Za-z]{2,}(?:\s+[A-Za-z]{2,}){0,2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, transcript or "", flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def extract_company(transcript: str) -> str:
    patterns = [
        r"חבר[ת]?\s+([א-תA-Za-z0-9]{2,}(?:\s+[א-תA-Za-z0-9]{2,}){0,2})",
        r"(?:company|from)\s+([A-Za-z0-9]{2,}(?:\s+[A-Za-z0-9]{2,}){0,2})",
    ]
    for pattern in patterns:
        match = re.search(pattern, transcript or "", flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,")
    return ""


def extract_problems(transcript: str) -> list[str]:
    text = transcript or ""
    found: list[str] = []
    for hint in PROBLEM_HINTS:
        if hint in text.lower():
            # Grab a short window around the hint.
            idx = text.lower().find(hint)
            window = text[max(0, idx - 20) : idx + 60].strip()
            window = re.sub(r"\s+", " ", window)
            if window and window not in found:
                found.append(window[:100])
    return found[:5]


def find_customer_by_phone(phone: str, path: Path | None = None) -> Optional[dict]:
    norm = normalize_phone(phone)
    if not norm:
        return None
    with connect(path) as conn:
        row = conn.execute(
            """
            SELECT c.* FROM customers c
            JOIN contacts ct ON ct.customer_id = c.id
            WHERE ct.phone = ?
            LIMIT 1
            """,
            (norm,),
        ).fetchone()
    return row_to_dict(row)


def upsert_customer_from_call(
    *,
    source_phone: str,
    transcript: str,
    path: Path | None = None,
) -> Optional[dict]:
    phone = normalize_phone(source_phone)
    if not phone:
        return None
    # Desk extensions are not customers — they collide every internal/agent-leg call.
    if 2 <= len(phone) <= 5:
        return None
    identity = _tika_identity(phone, path=path)
    if identity and identity.get("name"):
        name = str(identity["name"])
        company = str(identity.get("company") or "")
    else:
        name = extract_customer_name(transcript)
        company = extract_company(transcript)
    existing = find_customer_by_phone(phone, path=path)
    now = _now()
    with connect(path) as conn:
        if existing:
            customer_id = existing["id"]
            if identity and identity.get("name"):
                _apply_crm_identity(conn, customer_id, identity, now)
            else:
                cur_name = (existing.get("name") or "").strip()
                generic = bool(re.fullmatch(r"לקוח\s+\d+", cur_name))
                if name and (not cur_name or generic):
                    conn.execute(
                        "UPDATE customers SET name = ?, updated_at = ? WHERE id = ?",
                        (name, now, customer_id),
                    )
                if company and not (existing.get("company") or "").strip():
                    conn.execute(
                        "UPDATE customers SET company = ?, updated_at = ? WHERE id = ?",
                        (company, now, customer_id),
                    )
            conn.execute(
                "UPDATE customers SET call_count = call_count + 1, updated_at = ? WHERE id = ?",
                (now, customer_id),
            )
        else:
            customer_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO customers(id, name, company, notes, vibe_avg, vibe_count, call_count, created_at, updated_at)
                VALUES (?, ?, ?, '', 0, 0, 1, ?, ?)
                """,
                (
                    customer_id,
                    name or f"לקוח {phone[-4:]}",
                    company or "",
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO contacts(id, customer_id, phone, label, is_primary, created_at)
                VALUES (?, ?, ?, 'ראשי', 1, ?)
                """,
                (str(uuid.uuid4()), customer_id, phone, now),
            )
            if identity and identity.get("name"):
                _apply_crm_identity(conn, customer_id, identity, now)
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
    return row_to_dict(row)


def _tika_identity(phone: str, path: Path | None = None) -> Optional[dict]:
    if len(phone) < 9:
        return None
    try:
        from server.tika_contacts import lookup_identity

        return lookup_identity(phone, path=path)
    except Exception:
        logger.debug("tika contact lookup failed", exc_info=True)
        return None


def _apply_crm_identity(conn: Any, customer_id: str, identity: dict, now: str) -> None:
    """CRM person and company replace a name guessed from the transcript."""
    conn.execute(
        "UPDATE customers SET name = ?, updated_at = ? WHERE id = ?",
        (str(identity.get("name") or "").strip(), now, customer_id),
    )
    company = str(identity.get("company") or "").strip()
    if company:
        conn.execute(
            "UPDATE customers SET company = ?, updated_at = ? WHERE id = ?",
            (company, now, customer_id),
        )
    email = str(identity.get("email") or "").strip()
    if email:
        conn.execute(
            "UPDATE customers SET email = ?, updated_at = ? WHERE id = ?",
            (email, now, customer_id),
        )
    contacts = [str(item).strip() for item in (identity.get("contacts") or []) if str(item).strip()]
    if len(contacts) > 1:
        note = "אנשי קשר: " + " · ".join(contacts)
        current = conn.execute(
            "SELECT notes FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        existing_notes = str(current["notes"] or "").strip() if current else ""
        if not existing_notes or existing_notes.startswith("אנשי קשר:"):
            conn.execute(
                "UPDATE customers SET notes = ?, updated_at = ? WHERE id = ?",
                (note, now, customer_id),
            )


def save_phone_identity(
    phone: str, identity: dict, path: Path | None = None
) -> Optional[dict]:
    """Create or update the customer that owns this phone. Does not count a call."""
    normalized = normalize_phone(phone)
    if not normalized or not identity or not identity.get("name"):
        return None
    now = _now()
    existing = find_customer_by_phone(normalized, path=path)
    with connect(path) as conn:
        if existing:
            customer_id = existing["id"]
        else:
            customer_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO customers(id, name, company, notes, vibe_avg, vibe_count, call_count, created_at, updated_at)
                VALUES (?, ?, '', '', 0, 0, 0, ?, ?)
                """,
                (customer_id, str(identity["name"]), now, now),
            )
            conn.execute(
                """
                INSERT INTO contacts(id, customer_id, phone, label, is_primary, created_at)
                VALUES (?, ?, ?, 'ראשי', 1, ?)
                """,
                (str(uuid.uuid4()), customer_id, normalized, now),
            )
        _apply_crm_identity(conn, customer_id, identity, now)
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
    return row_to_dict(row)


def refresh_call_counts(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute(
            """
            UPDATE customers
            SET call_count = (
              SELECT COUNT(*) FROM calls WHERE calls.customer_id = customers.id
            )
            """
        )


def update_customer(
    customer_id: str,
    *,
    name: str | None = None,
    company: str | None = None,
    notes: str | None = None,
    phone: str | None = None,
    path: Path | None = None,
) -> Optional[dict]:
    """Manually edit customer fields used for ASR lexicon bias."""
    now = _now()
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
        if row is None:
            return None
        if name is not None:
            conn.execute(
                "UPDATE customers SET name = ?, updated_at = ? WHERE id = ?",
                (name.strip(), now, customer_id),
            )
        if company is not None:
            conn.execute(
                "UPDATE customers SET company = ?, updated_at = ? WHERE id = ?",
                (company.strip(), now, customer_id),
            )
        if notes is not None:
            conn.execute(
                "UPDATE customers SET notes = ?, updated_at = ? WHERE id = ?",
                (notes.strip(), now, customer_id),
            )
        if phone is not None:
            norm = normalize_phone(phone)
            if norm:
                existing = conn.execute(
                    "SELECT id FROM contacts WHERE phone = ?", (norm,)
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO contacts(id, customer_id, phone, label, is_primary, created_at)
                        VALUES (?, ?, ?, 'ראשי', 1, ?)
                        """,
                        (str(uuid.uuid4()), customer_id, norm, now),
                    )
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
    return row_to_dict(row)


def create_customer(
    *,
    name: str,
    company: str = "",
    phone: str = "",
    notes: str = "",
    path: Path | None = None,
) -> dict:
    now = _now()
    customer_id = str(uuid.uuid4())
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO customers(id, name, company, notes, vibe_avg, vibe_count, call_count, created_at, updated_at)
            VALUES (?, ?, ?, ?, 0, 0, 0, ?, ?)
            """,
            (
                customer_id,
                (name or "").strip() or "לקוח",
                (company or "").strip(),
                (notes or "").strip(),
                now,
                now,
            ),
        )
        norm = normalize_phone(phone)
        if norm:
            conn.execute(
                """
                INSERT OR IGNORE INTO contacts(id, customer_id, phone, label, is_primary, created_at)
                VALUES (?, ?, ?, 'ראשי', 1, ?)
                """,
                (str(uuid.uuid4()), customer_id, norm, now),
            )
        row = conn.execute(
            "SELECT * FROM customers WHERE id = ?", (customer_id,)
        ).fetchone()
    return row_to_dict(row) or {}


def update_customer_vibe(customer_id: str, vibe_score: float, path: Path | None = None) -> None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT vibe_avg, vibe_count FROM customers WHERE id = ?",
            (customer_id,),
        ).fetchone()
        if row is None:
            return
        count = int(row["vibe_count"]) + 1
        avg = ((float(row["vibe_avg"]) * int(row["vibe_count"])) + float(vibe_score)) / count
        conn.execute(
            "UPDATE customers SET vibe_avg = ?, vibe_count = ?, updated_at = ? WHERE id = ?",
            (avg, count, _now(), customer_id),
        )


def record_problems(
    *,
    customer_id: Optional[str],
    call_id: str,
    problems: list[str],
    path: Path | None = None,
) -> list[dict]:
    now = _now()
    saved: list[dict] = []
    with connect(path) as conn:
        for title in problems:
            norm = normalize_problem(title)
            if not norm:
                continue
            existing = conn.execute(
                """
                SELECT * FROM problems
                WHERE normalized = ? AND IFNULL(customer_id, '') = IFNULL(?, '')
                """,
                (norm, customer_id),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE problems
                    SET occurrence_count = occurrence_count + 1,
                        last_seen_at = ?,
                        example_call_id = ?
                    WHERE id = ?
                    """,
                    (now, call_id, existing["id"]),
                )
                row = conn.execute(
                    "SELECT * FROM problems WHERE id = ?", (existing["id"],)
                ).fetchone()
            else:
                pid = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO problems(id, customer_id, title, normalized, occurrence_count, last_seen_at, first_seen_at, example_call_id)
                    VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (pid, customer_id, title, norm, now, now, call_id),
                )
                row = conn.execute(
                    "SELECT * FROM problems WHERE id = ?", (pid,)
                ).fetchone()
            saved.append(row_to_dict(row) or {})
    return saved


def save_analyzed_call(
    *,
    call_id: str | None = None,
    started_at: str,
    ended_at: str,
    extension: str = "",
    source_phone: str = "",
    channel: str = "",
    uniqueid: str = "",
    transcript: str = "",
    summary: str = "",
    language: str = "he",
    speakers: Optional[list] = None,
    audio: Optional[dict] = None,
    segments: Optional[list] = None,
    connected_line: str = "",
    path: Path | None = None,
) -> dict:
    """Persist call + learn customer/contact/subject/vibe/problems."""
    cid = call_id or str(uuid.uuid4())
    try:
        from server.voice_catalog import duplicate_keeper

        keeper = duplicate_keeper(cid)
    except Exception:
        keeper = ""
    if keeper:
        logger.info("skip CRM save for duplicate bridge %s (kept %s)", cid, keeper)
        return {"id": cid, "duplicate_of": keeper}
    subject = extract_subject(transcript, language=language)
    vibe = analyze_vibe(transcript)
    from server.extension_aliases import crm_phone_for_call, is_desk_extension

    party_phone = crm_phone_for_call(
        source_phone=source_phone,
        connected_line=connected_line,
        extension=extension,
        started_at=started_at,
        call_id=cid,
        path=path,
    )
    # Persist the recovered outside number (not the transferring secretary desk).
    if party_phone and (
        not source_phone
        or is_desk_extension(source_phone)
        or len(normalize_phone(source_phone)) < 9
    ):
        source_phone = party_phone
    customer = upsert_customer_from_call(
        source_phone=party_phone, transcript=transcript, path=path
    )
    customer_id = customer["id"] if customer else None
    if customer_id:
        update_customer_vibe(customer_id, vibe["score"], path=path)

    tags = []
    if vibe["label"] == "שלילי":
        tags.append("tone:negative")
    elif vibe["label"] == "חיובי":
        tags.append("tone:positive")
    problems = extract_problems(transcript)
    if problems:
        tags.append("has_problem")

    speakers_list = list(speakers or [])
    audio_map = dict(audio or {})
    if segments:
        try:
            from server.voice_catalog import save_segments

            save_segments(cid, list(segments))
        except Exception:
            logger.debug("segment catalog save failed", exc_info=True)

    from server.share_ids import ensure_call_share_uuid, ensure_share_uuid_column, new_share_uuid

    ensure_share_uuid_column(path)
    share_uuid = ""
    with connect(path) as conn:
        existing = conn.execute(
            "SELECT share_uuid FROM calls WHERE id = ?", (cid,)
        ).fetchone()
        if existing is not None and (existing["share_uuid"] or "").strip():
            share_uuid = str(existing["share_uuid"]).strip()
        else:
            share_uuid = ensure_call_share_uuid(cid, path=path) or new_share_uuid()
        try:
            from server.storage import resolve_call_dir

            storage_path = str(resolve_call_dir(cid, create=False).resolve())
        except Exception:
            storage_path = ""
        conn.execute(
            """
            INSERT INTO calls(
              id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, customer_id, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at, speakers_json, audio_json, storage_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              ended_at=excluded.ended_at,
              subject=excluded.subject,
              transcript=excluded.transcript,
              summary=excluded.summary,
              vibe_score=excluded.vibe_score,
              vibe_label=excluded.vibe_label,
              tags=excluded.tags,
              speakers_json=excluded.speakers_json,
              audio_json=excluded.audio_json,
              storage_path=CASE
                WHEN excluded.storage_path IS NOT NULL AND excluded.storage_path != ''
                THEN excluded.storage_path
                ELSE calls.storage_path
              END,
              share_uuid=CASE
                WHEN calls.share_uuid IS NULL OR calls.share_uuid = ''
                THEN excluded.share_uuid
                ELSE calls.share_uuid
              END
            """,
            (
                cid,
                started_at,
                ended_at,
                extension,
                normalize_phone(source_phone),
                channel,
                uniqueid,
                share_uuid,
                customer_id,
                subject,
                transcript,
                summary,
                vibe["score"],
                vibe["label"],
                language,
                json.dumps(tags, ensure_ascii=False),
                _now(),
                json.dumps(speakers_list, ensure_ascii=False),
                json.dumps(audio_map, ensure_ascii=False),
                storage_path,
            ),
        )
    # Keep catalog manifest aligned with the durable share token.
    try:
        from server.voice_catalog import load_manifest, save_manifest

        man = load_manifest(cid) or {}
        if share_uuid and man.get("share_uuid") != share_uuid:
            save_manifest(cid, {**man, "share_uuid": share_uuid})
    except Exception:
        logger.debug("manifest share sync failed", exc_info=True)

    record_problems(
        customer_id=customer_id, call_id=cid, problems=problems, path=path
    )
    maybe_write_insights(path=path)
    row = get_call(cid, path=path) or {"id": cid}
    row["share_uuid"] = share_uuid or row.get("share_uuid") or ""
    row["share_path"] = f"/calls/{row['share_uuid']}" if row.get("share_uuid") else ""
    return row


def maybe_write_insights(path: Path | None = None) -> None:
    """Create lightweight recurring-problem insights for the admin dashboard."""
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT title, SUM(occurrence_count) AS total
            FROM problems
            GROUP BY normalized
            HAVING total >= 2
            ORDER BY total DESC
            LIMIT 5
            """
        ).fetchall()
        for row in rows:
            title = f"בעיה חוזרת: {row['title']}"
            exists = conn.execute(
                "SELECT id FROM insights WHERE kind = 'recurring_problem' AND title = ?",
                (title,),
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """
                INSERT INTO insights(id, kind, title, detail, score, created_at, payload)
                VALUES (?, 'recurring_problem', ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    title,
                    f"הופיעה {row['total']} פעמים בשיחות",
                    float(row["total"]),
                    _now(),
                    json.dumps({"count": row["total"]}, ensure_ascii=False),
                ),
            )


def get_call(call_id: str, path: Path | None = None) -> Optional[dict]:
    with connect(path) as conn:
        row = conn.execute(
            """
            SELECT calls.*, customers.name AS customer_name, customers.company AS customer_company
            FROM calls
            LEFT JOIN customers ON customers.id = calls.customer_id
            WHERE calls.id = ?
            """,
            (call_id,),
        ).fetchone()
    data = row_to_dict(row)
    if not data:
        return None

    def _parse(raw: Any, default: Any) -> Any:
        if isinstance(raw, str):
            try:
                return json.loads(raw) if raw else default
            except json.JSONDecodeError:
                return default
        return raw if raw is not None else default

    data["tags"] = _parse(data.get("tags"), [])
    data["speakers"] = _parse(data.get("speakers_json"), [])
    data["audio"] = _parse(data.get("audio_json"), {})
    data["tika"] = _parse(data.get("tika_json"), {})
    data.pop("speakers_json", None)
    data.pop("audio_json", None)
    data.pop("tika_json", None)
    data["call_id"] = data.get("id")
    try:
        from server.share_ids import ensure_call_share_uuid

        share = str(data.get("share_uuid") or "").strip()
        if not share:
            share = ensure_call_share_uuid(str(data.get("id") or ""), path=path)
            data["share_uuid"] = share
        data["share_path"] = f"/calls/{share}" if share else ""
    except Exception:
        data["share_uuid"] = data.get("share_uuid") or ""
        data["share_path"] = ""
    try:
        from server.voice_catalog import load_segments

        data["segments"] = load_segments(data["id"])
    except Exception:
        data["segments"] = []
    try:
        from server.speaker_names import known_names_for_phone, speaker_names

        phone = str(data.get("source_phone") or "")
        data["speaker_names"] = speaker_names(
            data.get("segments") or [],
            known_names_for_phone(phone),
        )
    except Exception:
        data["speaker_names"] = {}
    try:
        from server.extension_aliases import get_alias

        ext = str(data.get("extension") or "").strip()
        source = str(data.get("source_phone") or "").strip()
        data["extension_alias"] = get_alias(ext, path=path)
        data["remote_alias"] = get_alias(source, path=path)
    except Exception:
        data["extension_alias"] = ""
        data["remote_alias"] = ""
    return data


def delete_call(call_id: str, path: Path | None = None) -> None:
    """Remove one CRM row. The catalog audio is left on disk."""
    if not call_id:
        return
    with connect(path) as conn:
        conn.execute("DELETE FROM calls WHERE id = ?", (call_id,))


def update_call_summary(
    call_id: str,
    *,
    summary: str,
    subject: str | None = None,
    path: Path | None = None,
) -> None:
    """Persist Gemini/LLM summary (and optional subject) on a CRM call row."""
    cid = (call_id or "").strip()
    if not cid:
        return
    summary_s = (summary or "").strip()
    with connect(path) as conn:
        if subject is not None:
            conn.execute(
                "UPDATE calls SET summary = ?, subject = ? WHERE id = ?",
                (summary_s, (subject or "").strip()[:180], cid),
            )
        else:
            conn.execute(
                "UPDATE calls SET summary = ? WHERE id = ?",
                (summary_s, cid),
            )


_SPEAKER_LINE = re.compile(r"^(?:נציג|לקוח|משולב)\s*:\s*")


def _bridge_transcript(transcript: str) -> str:
    lines = []
    for line in (transcript or "").splitlines():
        bare = _SPEAKER_LINE.sub("", line).strip()
        if bare:
            lines.append(bare)
    return "\n".join(sorted(lines))


def _internal_extension(value: str) -> bool:
    digits = re.sub(r"\D+", "", value or "")
    return digits.isdigit() and 2 <= len(digits) <= 5


def _call_row_score(row: dict) -> int:
    score = 0
    if str(row.get("source_phone") or "").strip():
        score += 2
    name = str(row.get("customer_name") or "").strip()
    if name and "לא מזוהה" not in name:
        score += 2
    uniqueid = str(row.get("uniqueid") or "")
    if "." in uniqueid and uniqueid[:1].isdigit():
        score += 1
    return score


def _transcripts_compatible(left: str, right: str) -> bool:
    """True when two bridge transcripts are the same conversation.

    Live ASR and retranscribe split turns differently, so exact equality is too
    strict — word overlap catches the anonymous SIP-* twin of an identified leg.
    """
    a = _bridge_transcript(left)
    b = _bridge_transcript(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < 8 or len(b) < 8:
        return False
    wa = {tok for tok in re.findall(r"[\wא-ת]+", a.lower()) if len(tok) > 1}
    wb = {tok for tok in re.findall(r"[\wא-ת]+", b.lower()) if len(tok) > 1}
    if not wa or not wb:
        return False
    overlap = len(wa & wb) / float(min(len(wa), len(wb)))
    return overlap >= 0.45


def _same_internal_bridge(row: dict, prev: dict) -> bool:
    """Both CRM rows are the two MixMonitor legs of one internal call."""
    if not _internal_extension(str(row.get("extension") or "")):
        return False
    if not _internal_extension(str(prev.get("extension") or "")):
        return False
    row_src = str(row.get("source_phone") or "").strip()
    prev_src = str(prev.get("source_phone") or "").strip()
    # Two fully identified external-looking rows stay separate.
    if row_src and prev_src:
        row_ext = re.sub(r"\D+", "", str(row.get("extension") or ""))
        prev_ext = re.sub(r"\D+", "", str(prev.get("extension") or ""))
        row_peer = re.sub(r"\D+", "", row_src)
        prev_peer = re.sub(r"\D+", "", prev_src)
        cross = (row_ext == prev_peer and prev_ext == row_peer) or (
            row_ext == prev_peer or prev_ext == row_peer
        )
        if not cross:
            return False
    started = _parse_call_time(row.get("started_at"))
    prev_started = _parse_call_time(prev.get("started_at"))
    if (
        started is None
        or prev_started is None
        or abs((started - prev_started).total_seconds()) > 3
    ):
        return False
    return _transcripts_compatible(
        str(row.get("transcript") or ""), str(prev.get("transcript") or "")
    )


def collapse_duplicate_calls(rows: list[dict]) -> list[dict]:
    """One card when both extensions of an internal call were stored."""
    kept: list[dict] = []
    for row in rows:
        text = _bridge_transcript(str(row.get("transcript") or ""))
        if len(text) < 8 or not _internal_extension(str(row.get("extension") or "")):
            kept.append(row)
            continue
        match_at = None
        for index, prev in enumerate(kept):
            if not _same_internal_bridge(row, prev):
                continue
            match_at = index
            break
        if match_at is None:
            kept.append(row)
            continue
        if _call_row_score(row) > _call_row_score(kept[match_at]):
            kept[match_at] = row
    return kept


def _parse_call_time(value: Any) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _date_bound(value: str, *, end: bool = False) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    if "T" in raw:
        return raw
    return f"{raw}T23:59:59.999999" if end else f"{raw}T00:00:00"


def search_calls(
    *,
    q: str = "",
    customer: str = "",
    phone: str = "",
    subject: str = "",
    extension: str = "",
    vibe: str = "",
    date_from: str = "",
    date_to: str = "",
    limit: int = 50,
    path: Path | None = None,
) -> list[dict]:
    clauses: list[str] = []
    params: list[Any] = []
    if q:
        like = f"%{q.strip()}%"
        q_parts = [
            "calls.transcript LIKE ?",
            "calls.subject LIKE ?",
            "calls.summary LIKE ?",
            "calls.source_phone LIKE ?",
            "customers.name LIKE ?",
            "customers.company LIKE ?",
        ]
        params.extend([like, like, like, like, like, like])
        # Digit-normalized phone match so "050-123" / "+97250…" find 050123….
        q_digits = normalize_phone(q)
        if len(q_digits) >= 3:
            q_parts.append("calls.source_phone LIKE ?")
            params.append(f"%{q_digits}%")
            q_parts.append(
                "EXISTS ("
                "SELECT 1 FROM contacts ct "
                "WHERE ct.customer_id = calls.customer_id AND ct.phone LIKE ?"
                ")"
            )
            params.append(f"%{q_digits}%")
        clauses.append("(" + " OR ".join(q_parts) + ")")
    if customer:
        clauses.append("(customers.name LIKE ? OR customers.company LIKE ?)")
        like = f"%{customer}%"
        params.extend([like, like])
    if phone:
        phone_digits = normalize_phone(phone)
        phone_like = f"%{phone_digits or phone.strip()}%"
        phone_parts = ["calls.source_phone LIKE ?"]
        params.append(phone_like)
        if len(phone_digits) >= 3:
            phone_parts.append(
                "EXISTS ("
                "SELECT 1 FROM contacts ct "
                "WHERE ct.customer_id = calls.customer_id AND ct.phone LIKE ?"
                ")"
            )
            params.append(f"%{phone_digits}%")
        clauses.append("(" + " OR ".join(phone_parts) + ")")
    if subject:
        clauses.append("calls.subject LIKE ?")
        params.append(f"%{subject}%")
    if extension:
        clauses.append("calls.extension LIKE ?")
        params.append(f"%{extension}%")
    if vibe:
        clauses.append("calls.vibe_label = ?")
        params.append(vibe)
    start = _date_bound(date_from, end=False)
    if start:
        clauses.append("calls.started_at >= ?")
        params.append(start)
    end = _date_bound(date_to, end=True)
    if end:
        clauses.append("calls.started_at <= ?")
        params.append(end)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"""
        SELECT calls.*, customers.name AS customer_name, customers.company AS customer_company
        FROM calls
        LEFT JOIN customers ON customers.id = calls.customer_id
        {where}
        ORDER BY calls.started_at DESC
        LIMIT ?
    """
    params.append(max(1, min(int(limit), 500)))
    with connect(path) as conn:
        rows = conn.execute(sql, params).fetchall()
    try:
        from server.extension_aliases import aliases_map

        alias_by_ext = aliases_map(path)
    except Exception:
        alias_by_ext = {}
    out = []
    for row in rows:
        item = row_to_dict(row) or {}
        try:
            item["tags"] = json.loads(item.get("tags") or "[]")
        except json.JSONDecodeError:
            item["tags"] = []
        try:
            item["tika"] = json.loads(item.get("tika_json") or "{}")
        except json.JSONDecodeError:
            item["tika"] = {}
        item.pop("tika_json", None)
        ext = str(item.get("extension") or "").strip()
        source = str(item.get("source_phone") or "").strip()
        item["extension_alias"] = alias_by_ext.get(ext) or ""
        item["remote_alias"] = alias_by_ext.get(source) or ""
        out.append(item)
    return collapse_duplicate_calls(out)


def list_customers(q: str = "", limit: int = 100, path: Path | None = None) -> list[dict]:
    params: list[Any] = []
    where = ""
    if q:
        where = "WHERE customers.name LIKE ? OR customers.company LIKE ? OR contacts.phone LIKE ?"
        like = f"%{q}%"
        params.extend([like, like, f"%{normalize_phone(q)}%"])
    sql = f"""
        SELECT customers.*,
               GROUP_CONCAT(contacts.phone, ',') AS phones
        FROM customers
        LEFT JOIN contacts ON contacts.customer_id = customers.id
        {where}
        GROUP BY customers.id
        ORDER BY customers.updated_at DESC
        LIMIT ?
    """
    params.append(max(1, min(int(limit), 500)))
    with connect(path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [row_to_dict(row) or {} for row in rows]


def list_problems(limit: int = 50, path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT problems.*, customers.name AS customer_name
            FROM problems
            LEFT JOIN customers ON customers.id = problems.customer_id
            ORDER BY problems.occurrence_count DESC, problems.last_seen_at DESC
            LIMIT ?
            """,
            (max(1, min(int(limit), 200)),),
        ).fetchall()
    return [row_to_dict(row) or {} for row in rows]


def list_insights(limit: int = 20, path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM insights
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (max(1, min(int(limit), 100)),),
        ).fetchall()
    return [row_to_dict(row) or {} for row in rows]


def dashboard_stats(path: Path | None = None) -> dict[str, Any]:
    with connect(path) as conn:
        calls = conn.execute("SELECT COUNT(*) AS n FROM calls").fetchone()["n"]
        customers = conn.execute("SELECT COUNT(*) AS n FROM customers").fetchone()["n"]
        problems = conn.execute("SELECT COUNT(*) AS n FROM problems").fetchone()["n"]
        neg = conn.execute(
            "SELECT COUNT(*) AS n FROM calls WHERE vibe_label = 'שלילי'"
        ).fetchone()["n"]
    return {
        "calls": calls,
        "customers": customers,
        "problems": problems,
        "negative_calls": neg,
    }
