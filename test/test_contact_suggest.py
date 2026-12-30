from __future__ import annotations

from pathlib import Path

from server.contact_suggest import (
    heuristic_suggestion,
    looks_unidentified,
    save_contact_for_call,
    suggest_contact_for_call,
)
from server.crm import get_call, save_analyzed_call
from server.db import ensure_db


HAREL_CALL = {
    "source_phone": "0546689544",
    "customer_name": "אכתב איתך",
    "customer_company": "לאראל",
    "summary": "הלקוחה מדווחת על תקלה בחיבור לשער של הראל.",
    "transcript": (
        "לקוח: בוקר טוב, זו אלי?\n"
        "לקוח: זו גן מבר טכנולוגיות. יש לנו בעיה להתחבר להראל.\n"
        "נציג: תכתבי את מי את יכולה לכתב מוועדת הראל?"
    ),
}


def test_garbage_local_name_is_unidentified():
    assert looks_unidentified("אכתב איתך", "לאראל")
    assert looks_unidentified("לא זוכרת", "")
    assert not looks_unidentified("אלינה", "בר טכנולוגיות")


def test_heuristic_reads_vendor_and_served_customer():
    guessed = heuristic_suggestion(HAREL_CALL)
    assert guessed["phone"] == "0546689544"
    assert guessed["company"] == "בר טכנולוגיות"
    assert guessed["customer"] == "ועדת הראל"
    assert "ועדת הראל" in guessed["notes"]


def test_suggestion_prefers_llm_identity(tmp_path: Path, monkeypatch):
    db = tmp_path / "c.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="harel-1",
        started_at="2026-12-30T06:55:00+00:00",
        ended_at="2026-12-30T07:05:00+00:00",
        extension="209",
        source_phone="0546689544",
        channel="SIP/209-1",
        uniqueid="harel-1",
        transcript=HAREL_CALL["transcript"],
        summary=HAREL_CALL["summary"],
        path=db,
    )
    monkeypatch.setattr(
        "server.tika_contacts.lookup_matches",
        lambda phone, path=None, refresh=False: [],
    )
    monkeypatch.setattr(
        "server.tika_contacts.fetch_permissions",
        lambda: {"ok": True, "permissions": ["contacts.create"], "writable": True},
    )
    monkeypatch.setattr(
        "server.tika_contacts.customer_choices",
        lambda *queries: [{"id": 19, "name": "הועדה הראל", "hebrew_name": "ועדת הראל"}],
    )
    suggested = suggest_contact_for_call(
        "harel-1",
        path=db,
        llm_fn=lambda call: {
            "name": "אלינה",
            "company": "בר טכנולוגיות",
            "customer": "ועדת הראל",
            "notes": "ספקית שירות של ועדת הראל",
        },
    )
    assert suggested["ok"] is True
    assert suggested["needed"] is True
    assert suggested["tika_found"] is False
    assert suggested["name"] == "אלינה"
    assert suggested["company"] == "בר טכנולוגיות"
    assert suggested["customer"] == "ועדת הראל"
    assert suggested["phone"] == "0546689544"
    assert suggested["tika_writable"] is True
    assert suggested["tika_customers"][0]["id"] == 19


def test_save_contact_links_the_call_and_requeries_tika(tmp_path: Path, monkeypatch):
    db = tmp_path / "s.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="harel-2",
        started_at="2026-12-30T06:55:00+00:00",
        ended_at="2026-12-30T07:05:00+00:00",
        extension="209",
        source_phone="0546689544",
        channel="SIP/209-1",
        uniqueid="harel-2",
        transcript=HAREL_CALL["transcript"],
        path=db,
    )
    seen = {}

    def fake_push(**kwargs):
        seen.update(kwargs)
        return {
            "ok": True,
            "action": "created",
            "created": True,
            "writable": True,
            "contact": {"id": 21, "customer_id": 19},
            "customer_id": 19,
        }

    monkeypatch.setattr("server.tika_contacts.push_contact", fake_push)
    saved = save_contact_for_call(
        "harel-2",
        name="אלינה",
        company="בר טכנולוגיות",
        customer="ועדת הראל",
        phone="0546689544",
        notes="ספקית שירות",
        tika_customer_id=19,
        path=db,
    )
    assert saved["ok"] is True
    assert saved["customer"]["name"] == "אלינה"
    assert saved["customer"]["company"] == "בר טכנולוגיות"
    assert "ועדת הראל" in str(saved["customer"].get("notes") or "")
    assert saved["tika"]["action"] == "created"
    assert seen["customer_id"] == 19
    assert seen["name"] == "אלינה"
    row = get_call("harel-2", path=db)
    assert row["customer_name"] == "אלינה"
    assert row["customer_company"] == "בר טכנולוגיות"
