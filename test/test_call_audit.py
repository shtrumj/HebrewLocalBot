from __future__ import annotations

from pathlib import Path

from server.call_audit import (
    extract_external_dial_target,
    is_internal_to_external_dial,
    record_unanswered_outbound,
    record_unanswered_outbound_from_ami,
)
from server.asterisk_ami import CallSummaryService
from server.crm import get_call
from server.db import ensure_db


def test_internal_to_external_does_not_look_like_an_inbound_ticket():
    outbound = {
        "Event": "Dial",
        "Channel": "SIP/209-0001",
        "CallerIDNum": "209",
        "DialString": "SIP/012/0509311042,300,",
        "Uniqueid": "u-out",
        "DestUniqueid": "u-trunk",
    }
    inbound = {
        "Event": "Dial",
        "Channel": "SIP/012-0009",
        "Destination": "SIP/209-0002",
        "CallerIDNum": "0501234567",
        "Uniqueid": "u-in",
    }
    internal = {
        "Event": "Dial",
        "Channel": "SIP/209-0003",
        "Destination": "SIP/201-0004",
        "Exten": "201",
        "Uniqueid": "u-int",
    }
    assert is_internal_to_external_dial(outbound)
    assert not is_internal_to_external_dial(inbound)
    assert not is_internal_to_external_dial(internal)

    svc = CallSummaryService(config={"host": "127.0.0.1"})
    svc._remember_outbound_dial(outbound)
    svc._remember_outbound_dial(inbound)
    svc._remember_outbound_dial(internal)
    assert svc._leg_is_outbound("SIP/209-0001", "u-out")
    assert not svc._leg_is_outbound("SIP/209-0002", "u-in")
    assert not svc._leg_is_outbound("SIP/201-0004", "u-int")


def test_extract_external_dial_target_from_dialstring():
    assert (
        extract_external_dial_target("SIP/012/0509311042,300,") == "0509311042"
    )
    assert extract_external_dial_target("209") == ""


def test_record_unanswered_outbound_saves_and_pushes(tmp_path: Path, monkeypatch):
    db = tmp_path / "audit.db"
    ensure_db(db)
    captured: dict = {}

    def fake_push(**kwargs):
        captured.update(kwargs)
        return {
            "id": 9,
            "external_id": kwargs["external_id"],
            "linked": True,
            "open_tickets": [{"id": 9470, "status": "open", "issue": "Office"}],
            "candidates": [{"id": 9470, "status": "open", "issue": "Office"}],
        }

    monkeypatch.setattr("server.tika_contacts.push_call_summary", fake_push)
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://127.0.0.1:8000")

    row = record_unanswered_outbound(
        call_id="1797165804.37509-noanswer",
        extension="201",
        phone="0509311042",
        status="NO ANSWER",
        started_at="2026-12-13T12:43:24+00:00",
        ended_at="2026-12-13T12:44:00+00:00",
        channel="SIP/201-000038ae",
        uniqueid="1797165804.37509",
        duration_seconds=36,
        path=db,
        push_tika=True,
    )
    assert row is not None
    assert "לא עונה" in (row.get("summary") or "")
    assert "חיוג יוצא" in (row.get("summary") or "")
    assert captured.get("direction") == "outbound"
    assert captured.get("phone") in {"0509311042", "972509311042"}
    stored = get_call("1797165804.37509-noanswer", path=db)
    assert stored["source_phone"] == "0509311042"
    assert stored["tika"]["open_tickets"][0]["id"] == 9470


def test_ami_event_unanswered_outbound(tmp_path: Path, monkeypatch):
    db = tmp_path / "ami-audit.db"
    ensure_db(db)
    monkeypatch.setattr(
        "server.call_audit.record_unanswered_outbound",
        lambda **kwargs: kwargs,
    )
    event = {
        "Event": "Dial",
        "SubEvent": "End",
        "DialStatus": "NOANSWER",
        "Channel": "SIP/201-000038ae",
        "CallerIDNum": "201",
        "DialString": "SIP/012/0509311042,300,",
        "Uniqueid": "1797165804.37509",
    }
    # Patch path through record_unanswered_outbound_from_ami → record_unanswered_outbound
    captured: dict = {}

    def fake_record(**kwargs):
        captured.update(kwargs)
        return {"id": kwargs["call_id"]}

    monkeypatch.setattr("server.call_audit.record_unanswered_outbound", fake_record)
    out = record_unanswered_outbound_from_ami(event, path=db)
    assert out["id"].endswith("-noanswer")
    assert captured["extension"] == "201"
    assert captured["phone"] == "0509311042"
    assert captured["status"] == "NOANSWER"
