from __future__ import annotations

from pathlib import Path

from server.crm import (
    analyze_vibe,
    extract_subject,
    list_customers,
    save_analyzed_call,
    search_calls,
)
from server.db import ensure_db
from server.settings_store import get_all_settings, update_settings


def test_analyze_vibe_and_subject():
    vibe = analyze_vibe("תודה רבה היה מעולה")
    assert vibe["label"] == "חיובי"
    bad = analyze_vibe("יש תקלה חמורה ואני כועס")
    assert bad["label"] == "שלילי"
    shout = analyze_vibe(
        "טוב בסדר את לא צריכה לצעוק. בסוף יופי תודה רבה ביי"
    )
    assert shout["label"] == "שלילי"
    assert shout["strong_negative_hits"] >= 1
    # Polite "אשמח" must not count as slang "אש" / bare "שמח".
    polite = analyze_vibe("בסדר? אז אני אשמח מאוד.")
    assert polite["positive_hits"] >= 1
    assert polite["label"] in {"חיובי", "ניטרלי"}
    subject = extract_subject("שלום. יש בעיה בחשבונית של החודש. תודה")
    assert "חשבונית" in subject or "בעיה" in subject


def test_save_call_learns_customer_and_search(tmp_path: Path):
    db = tmp_path / "t.db"
    ensure_db(db)
    row = save_analyzed_call(
        started_at="2026-12-07T05:00:00+00:00",
        ended_at="2026-12-07T05:05:00+00:00",
        extension="100",
        source_phone="052-1234567",
        channel="SIP/100-1",
        uniqueid="1.1",
        transcript="שלום שמי יונתן. יש תקלה באינטרנט ולא עובד.",
        language="he",
        path=db,
    )
    assert row["subject"]
    assert row["source_phone"] == "0521234567"
    assert row["vibe_label"] in {"שלילי", "ניטרלי", "חיובי"}

    found = search_calls(q="אינטרנט", path=db)
    assert len(found) == 1
    assert found[0]["extension"] == "100"

    by_subject = search_calls(subject="תקלה", path=db)
    assert len(by_subject) >= 1

    by_day = search_calls(date_from="2026-12-07", date_to="2026-12-07", path=db)
    assert len(by_day) == 1
    assert search_calls(date_from="2026-12-08", path=db) == []
    by_tone = search_calls(vibe=row["vibe_label"], customer="יונתן", path=db)
    assert len(by_tone) >= 1

    customers = list_customers(q="052", path=db)
    assert len(customers) == 1
    assert "0521234567" in (customers[0].get("phones") or "")

    # Free-text and phone filter match digit-normalized external numbers.
    by_phone_q = search_calls(q="052-123-4567", path=db)
    assert len(by_phone_q) == 1
    by_phone_field = search_calls(phone="052 1234567", path=db)
    assert len(by_phone_field) == 1


def test_settings_roundtrip(tmp_path: Path):
    db = tmp_path / "settings.db"
    ensure_db(db)
    all_settings = get_all_settings(path=db)
    assert "models" in all_settings["groups"]
    assert "pbx" in all_settings["groups"]
    updated = update_settings(
        {"whisper_model": "test-model", "asterisk_host": "15.21.17.199"},
        path=db,
    )
    assert updated["flat"]["whisper_model"] == "test-model"
    assert updated["flat"]["asterisk_host"] == "15.21.17.199"
