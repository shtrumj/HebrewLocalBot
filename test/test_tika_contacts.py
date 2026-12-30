from __future__ import annotations

import json
from pathlib import Path

from server.crm import save_analyzed_call, search_calls
from server.db import ensure_db
from server.tika_contacts import (
    enrich_calls_from_tika,
    external_phone,
    identity_from_matches,
    normalize_tika_tickets,
    push_call_summary,
    push_reminder_for_call,
    push_summary_for_call,
    push_ticket_reminder,
    remind_at_from_event,
)


def test_normalize_tika_tickets_keeps_closed_visible():
    normalized = normalize_tika_tickets(
        {
            "linked": False,
            "open_tickets": [],
            "candidates": [
                {"id": 100, "status": "in_progress", "issue": "פתוח"},
                {"id": 9471, "status": "closed", "issue": "צבי רענן"},
            ],
            "closed_tickets": [],
        }
    )
    assert [t["id"] for t in normalized["candidates"]] == [100]
    assert normalized["closed_tickets"][0]["id"] == 9471
    assert {t["id"] for t in normalized["tickets"]} == {100, 9471}



def test_one_contact_is_the_person_and_the_company():
    identity = identity_from_matches(
        [
            {
                "customer_name": "אינג'ניריקה",
                "email": "",
                "first_name": "משה",
                "last_name": "פרץ",
            }
        ]
    )
    assert identity["name"] == "משה פרץ"
    assert identity["company"] == "אינג'ניריקה"


def test_shorter_duplicate_contact_collapses():
    identity = identity_from_matches(
        [
            {
                "customer_name": "מעיינות המשולש",
                "email": "mothna@yanabea.co.il",
                "first_name": "מותנא",
                "last_name": "מנסור",
            },
            {
                "customer_name": "מעיינות המשולש",
                "email": "mothna@yanabea.co.il",
                "first_name": "מנסור",
                "last_name": "",
            },
        ]
    )
    assert identity["name"] == "מותנא מנסור"
    assert identity["contacts"] == ["מותנא מנסור"]


def test_shared_line_keeps_the_company_and_lists_people():
    identity = identity_from_matches(
        [
            {
                "customer_name": "מי מודיעין",
                "email": "elad@mei-modiin.co.il",
                "first_name": "אלעד",
                "last_name": "נבון",
            },
            {
                "customer_name": "מי מודיעין",
                "email": "edig@Mei-modiin.co.il",
                "first_name": "אדי",
                "last_name": "גחטמן",
            },
        ]
    )
    assert identity["name"] == "מי מודיעין"
    assert identity["contacts"] == ["אלעד נבון", "אדי גחטמן"]
    assert identity["email"] == ""


def test_extension_is_not_a_customer_phone():
    assert external_phone("209", "209", "0504576428") == "0504576428"
    assert external_phone("0509080174", "209", "201") == "0509080174"
    assert external_phone("201", "201", "209") == ""


def test_enrich_names_the_call_from_the_other_party(tmp_path: Path, monkeypatch):
    db = tmp_path / "t.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="ext-209",
        started_at="2026-12-08T08:00:00+00:00",
        ended_at="2026-12-08T08:05:00+00:00",
        extension="209",
        source_phone="209",
        channel="SIP/209-1",
        uniqueid="ext-209",
        transcript="שלום. יש תקלה באינטרנט.",
        path=db,
    )
    catalog = tmp_path / "voice_catalog" / "ext-209"
    catalog.mkdir(parents=True)
    (catalog / "manifest.json").write_text(
        '{"caller":"209","connected_line":"0509080174"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "server.voice_catalog.CATALOG_ROOT", tmp_path / "voice_catalog"
    )

    def fake_matches(phone: str, *, path: Path | None = None, refresh: bool = False):
        if phone.endswith("0509080174"):
            return [
                {
                    "customer_name": "אינג'ניריקה",
                    "email": "moshe@example.com",
                    "first_name": "משה",
                    "last_name": "פרץ",
                }
            ]
        return []

    monkeypatch.setattr("server.tika_contacts.lookup_matches", fake_matches)

    stats = enrich_calls_from_tika(path=db)
    assert stats["named"] == 1
    assert stats["calls"] == 1
    found = search_calls(path=db)
    assert found[0]["customer_name"] == "משה פרץ"
    assert found[0]["customer_company"] == "אינג'ניריקה"


def test_enrich_one_call_from_tika(tmp_path: Path, monkeypatch):
    from server.tika_contacts import enrich_one_call_from_tika

    db = tmp_path / "one.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="one-call",
        started_at="2026-12-08T08:00:00+00:00",
        ended_at="2026-12-08T08:05:00+00:00",
        extension="209",
        source_phone="0509080174",
        channel="SIP/209-1",
        uniqueid="one-call",
        transcript="שלום.",
        path=db,
    )
    monkeypatch.setattr(
        "server.tika_contacts.lookup_identity",
        lambda phone, *, path=None, refresh=False: {
            "name": "משה פרץ",
            "company": "אינג'ניריקה",
            "email": "moshe@example.com",
        }
        if phone.endswith("0509080174")
        else None,
    )
    out = enrich_one_call_from_tika("one-call", path=db)
    assert out and out["customer_name"] == "משה פרץ"
    found = search_calls(path=db)
    assert found[0]["customer_name"] == "משה פרץ"


def test_query_call_contact_refreshes_a_cached_miss(tmp_path: Path, monkeypatch):
    from server.tika_contacts import _store_matches, query_call_contact

    db = tmp_path / "refresh.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="roza-call",
        started_at="2026-12-15T13:50:00+00:00",
        ended_at="2026-12-15T13:51:00+00:00",
        extension="209",
        source_phone="0504882345",
        channel="SIP/209-1",
        uniqueid="roza-call",
        transcript="רוזה.",
        path=db,
    )
    _store_matches("0504882345", [], path=db)
    monkeypatch.setattr(
        "server.tika_contacts.fetch_matches",
        lambda phone: [
            {
                "customer_name": "טרוט",
                "email": "roza@example.com",
                "first_name": "רוזה",
                "last_name": "כהן",
            }
        ]
        if phone == "0504882345"
        else [],
    )
    out = query_call_contact("roza-call", path=db)
    assert out["ok"] is True
    assert out["customer_name"] == "רוזה כהן"
    assert out["customer_company"] == "טרוט"
    found = search_calls(path=db)
    assert found[0]["customer_name"] == "רוזה כהן"


def test_push_call_summary_posts_json_with_api_key_header(monkeypatch):
    captured: dict = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "id": 9,
                    "external_id": "pbx-1",
                    "linked": True,
                    "open_tickets": [{"id": 8839, "status": "open", "issue": "Outlook"}],
                    "candidates": [{"id": 8839, "status": "open", "issue": "Outlook"}],
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setenv("TIKA_API_CONTACTS_QUERY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    result = push_call_summary(
        external_id="pbx-1",
        phone="+972501234567",
        summary="הלקוחה לא מצליחה לפתוח את Outlook.",
        started_at="2026-12-13T09:30:00+02:00",
        duration_seconds=180,
        transcript="שלום",
        call_uuid="c5cb937a5dc3560ae46d8d8a6efa24f1",
        recording_url="http://15.19.16.191:8000/calls/c5cb937a5dc3560ae46d8d8a6efa24f1",
    )
    assert result["linked"] is True
    assert result["open_tickets"][0]["id"] == 8839
    assert captured["method"] == "POST"
    assert "key=" not in captured["url"].lower()
    assert captured["headers"].get("x-api-key") == "test-key"
    assert captured["body"]["phone"] in {"0501234567", "972501234567", "+972501234567"}
    assert "Outlook" in captured["body"]["summary"]
    assert captured["body"]["call_uuid"] == "c5cb937a5dc3560ae46d8d8a6efa24f1"
    assert captured["body"]["recording_url"].startswith("http://")
    assert captured["body"]["recording_url"].endswith(
        "/calls/c5cb937a5dc3560ae46d8d8a6efa24f1"
    )


def test_push_summary_skips_tika_when_call_consistency_is_low(tmp_path: Path, monkeypatch):
    db = tmp_path / "tika-low.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="sum-low",
        started_at="2026-12-13T07:00:00+00:00",
        ended_at="2026-12-13T07:03:00+00:00",
        extension="201",
        source_phone="0501234567",
        channel="SIP/201-1",
        uniqueid="sum-low",
        transcript="לקוח: גיבוב",
        summary="בעיה\nלא ברור\nלא צוין",
        path=db,
    )
    monkeypatch.setattr(
        "server.sentence_scores.call_quality_for_call",
        lambda _call_id: {"consistency": 0.41, "asr_confidence": 0.5},
    )

    def fail_push(**_kwargs):
        raise AssertionError("low consistency must not contact Tika")

    monkeypatch.setattr("server.tika_contacts.push_call_summary", fail_push)
    stored = push_summary_for_call("sum-low", path=db, force=True)
    assert stored["skipped"] is True
    assert stored["reason"] == "low_consistency"


def test_push_summary_for_call_stores_tika_json(tmp_path: Path, monkeypatch):
    db = tmp_path / "tika-sum.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="sum-1",
        started_at="2026-12-13T07:00:00+00:00",
        ended_at="2026-12-13T07:03:00+00:00",
        extension="201",
        source_phone="0501234567",
        channel="SIP/201-1",
        uniqueid="sum-1",
        transcript="לקוח: יש בעיה ב-Outlook\nנציג: נבדוק",
        summary="בעיית Outlook\nנפתחה בדיקה\nיחזרו ללקוח",
        path=db,
    )

    captured: dict = {}

    def fake_push(**kwargs):
        captured.update(kwargs)
        return {
            "id": 3,
            "external_id": kwargs["external_id"],
            "call_uuid": kwargs.get("call_uuid") or "",
            "recording_url": kwargs.get("recording_url") or "",
            "linked": False,
            "open_tickets": [],
            "candidates": [
                {"id": 100, "status": "open", "issue": "Outlook לא נפתח"}
            ],
            "customer_name": "Example Ltd",
        }

    monkeypatch.setattr("server.tika_contacts.push_call_summary", fake_push)
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://15.19.16.191:8000")
    stored = push_summary_for_call("sum-1", path=db, force=True)
    assert stored["id"] == 3
    assert stored["candidates"][0]["id"] == 100
    assert captured.get("call_uuid")
    assert captured.get("direction") == "inbound"
    assert captured.get("recording_url", "").startswith("http://15.19.16.191:8000/calls/")
    from server.crm import get_call

    row = get_call("sum-1", path=db)
    assert row["tika"]["candidates"][0]["issue"].startswith("Outlook")
    assert row["tika"]["recording_url"].startswith("http://")


def test_outbound_summary_stays_outbound(tmp_path: Path, monkeypatch):
    db = tmp_path / "tika-out.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="sum-out",
        started_at="2026-12-13T07:00:00+00:00",
        ended_at="2026-12-13T07:03:00+00:00",
        extension="209",
        source_phone="0501234567",
        channel="SIP/209-1",
        uniqueid="sum-out",
        transcript="נציג: מתקשרים אליך לגבי הקריאה",
        summary="שיחה יוצאת אל לקוח עם קריאה פתוחה",
        path=db,
    )
    catalog = tmp_path / "catalog" / "sum-out"
    catalog.mkdir(parents=True)
    (catalog / "manifest.json").write_text(
        '{"direction": "outbound", "connected_line": "0501234567"}',
        encoding="utf-8",
    )
    captured: dict = {}

    def fake_push(**kwargs):
        captured.update(kwargs)
        return {"id": 4, "linked": True, "open_tickets": [{"id": 1}]}

    monkeypatch.setattr("server.tika_contacts.push_call_summary", fake_push)
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://127.0.0.1:8000")
    push_summary_for_call("sum-out", path=db, force=True)
    assert captured.get("direction") == "outbound"


def test_remind_at_from_event_is_five_minutes_before():
    assert (
        remind_at_from_event("2026-12-13T12:00:00+02:00")
        == "2026-12-13T11:55:00+02:00"
    )


def test_push_ticket_reminder_posts_json_with_api_key_header(monkeypatch):
    captured: dict = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "id": 1,
                    "external_id": "pbx-reminder-9437",
                    "ticket_id": 9437,
                    "message": "ביצוע ריסטרט לשרתי העמותה לקידום מקצועי",
                    "remind_at": "2026-12-13T09:55:00+00:00",
                    "remind_at_display": "13/12/2026 11:55",
                    "event_at": "2026-12-13T10:00:00+00:00",
                    "event_at_display": "13/12/2026 12:00",
                    "call_uuid": "b69c3360daa56f9d067f8259afd98910",
                    "ticket_url": "/support/edit/9437",
                    "source": "pbx",
                    "status": "active",
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setenv("TIKA_API_CONTACTS_QUERY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    # Prefer event_at → PBX flash remind_at (= event − 5m).
    result = push_ticket_reminder(
        external_id="pbx-reminder-9437",
        ticket_id=9437,
        message="ביצוע ריסטרט לשרתי העמותה לקידום מקצועי",
        event_at="2026-12-13T12:00:00+02:00",
        call_uuid="b69c3360daa56f9d067f8259afd98910",
    )
    assert result["ticket_id"] == 9437
    assert result["event_at_display"] == "13/12/2026 12:00"
    assert result["source"] == "pbx"
    assert result["status"] == "active"
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/api/calls/reminders")
    assert "key=" not in captured["url"].lower()
    assert captured["headers"].get("x-api-key") == "test-key"
    assert captured["body"]["ticket_id"] == 9437
    assert captured["body"]["remind_at"].startswith("2026-12-13T11:55")
    assert "event_at" not in captured["body"]  # PBX API sends flash time only


def test_push_reminder_for_call_stores_on_tika_json(tmp_path: Path, monkeypatch):
    db = tmp_path / "tika-rem.db"
    ensure_db(db)
    save_analyzed_call(
        call_id="rem-1",
        started_at="2026-12-13T07:00:00+00:00",
        ended_at="2026-12-13T07:03:00+00:00",
        extension="201",
        source_phone="0501234567",
        channel="SIP/201-1",
        uniqueid="rem-1",
        transcript="ריסטרט ב-12",
        summary="תיאום ריסטרט שרתים ב-12\nהוסכם\nהמשך",
        path=db,
    )
    from server.tika_contacts import store_call_tika

    store_call_tika(
        "rem-1",
        {
            "id": 6,
            "linked": True,
            "open_tickets": [{"id": 9437, "status": "in_progress", "issue": "עדכון"}],
        },
        path=db,
    )

    captured: dict = {}

    def fake_push(**kwargs):
        captured.update(kwargs)
        return {
            "id": 1,
            "external_id": kwargs["external_id"],
            "ticket_id": kwargs["ticket_id"],
            "message": kwargs["message"],
            "remind_at": "2026-12-13T09:55:00+00:00",
            "remind_at_display": "13/12/2026 11:55",
            "event_at": "2026-12-13T10:00:00+00:00",
            "event_at_display": "13/12/2026 12:00",
            "call_uuid": kwargs.get("call_uuid") or "",
            "ticket_url": "/support/edit/9437",
            "source": "pbx",
            "status": "active",
        }

    monkeypatch.setattr("server.tika_contacts.push_ticket_reminder", fake_push)
    stored = push_reminder_for_call(
        "rem-1",
        message="ביצוע ריסטרט לשרתי העמותה לקידום מקצועי",
        event_at="2026-12-13T12:00:00+02:00",
        path=db,
    )
    assert stored["ticket_id"] == 9437
    assert captured["remind_at"].startswith("2026-12-13T11:55")
    from server.crm import get_call

    row = get_call("rem-1", path=db)
    assert row["tika"]["reminder"]["remind_at_display"] == "13/12/2026 11:55"
    assert row["tika"]["reminder"]["event_at_display"] == "13/12/2026 12:00"
    assert row["tika"]["open_tickets"][0]["id"] == 9437


def test_create_contact_sends_key_in_header(monkeypatch):
    from server.tika_contacts import create_contact

    captured = {}

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "created": True,
                    "contact": {"id": 21, "customer_id": 19, "first_name": "אלינה"},
                }
            ).encode()

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode())
        return _Resp()

    monkeypatch.setenv("TIKA_API_CONTACTS_QUERY", "test-key")
    monkeypatch.setenv("TIKA_CONTACTS_URL", "https://tika.trot.co.il/api/contacts/by-phone")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    code, data = create_contact(
        {"customer_id": 19, "name": "אלינה", "phone": "0546689544"}
    )
    assert code == 200
    assert data["created"] is True
    assert captured["method"] == "POST"
    assert captured["url"] == "https://tika.trot.co.il/api/contacts"
    assert "test-key" not in captured["url"]
    assert captured["headers"]["x-api-key"] == "test-key"
    assert captured["body"]["name"] == "אלינה"


def test_push_contact_updates_an_existing_match(monkeypatch):
    from server.tika_contacts import push_contact

    monkeypatch.setattr(
        "server.tika_contacts.fetch_permissions",
        lambda: {
            "ok": True,
            "permissions": ["contacts.create", "contacts.update"],
            "writable": True,
        },
    )
    monkeypatch.setattr(
        "server.tika_contacts.lookup_matches",
        lambda phone, path=None, refresh=False: [
            {"id": 21, "customer_id": 19, "first_name": "אלינה"}
        ],
    )
    seen = {}

    def fake_update(contact_id, payload):
        seen["id"] = contact_id
        seen["payload"] = payload
        return 200, {"contact": {"id": 21, "customer_id": 19, "first_name": "אלינה"}}

    monkeypatch.setattr("server.tika_contacts.update_contact", fake_update)
    result = push_contact(
        name="אלינה",
        phone="0546689544",
        company="בר טכנולוגיות",
        notes="ספקית שירות",
        call_uuid="a3797ed07d7c68dd700d4aa985a43555",
    )
    assert result["ok"] is True
    assert result["action"] == "updated"
    assert seen["id"] == 21
    assert "בר טכנולוגיות" in seen["payload"]["notes"]
    assert seen["payload"]["call_uuid"] == "a3797ed07d7c68dd700d4aa985a43555"
