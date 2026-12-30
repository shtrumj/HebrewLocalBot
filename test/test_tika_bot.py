"""Tika duplex bot contract: hello, live ticket, transcript, ticket.opened."""

import json

from server.tika_bot import TikaBotBridge, bot_events_url, bot_hello_url, bot_ws_url
from server.tika_contacts import external_phone, fetch_matches


class _Resp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._raw


def _capture(monkeypatch, replies: list[dict]):
    captured: list[dict] = []

    def fake_urlopen(request, timeout=0):
        captured.append(
            {
                "url": request.full_url,
                "method": request.get_method(),
                "headers": {k.lower(): v for k, v in request.header_items()},
                "body": json.loads(request.data.decode("utf-8")) if request.data else None,
            }
        )
        payload = replies[min(len(captured) - 1, len(replies) - 1)]
        return _Resp(payload)

    monkeypatch.setenv("TIKA_API_CONTACTS_QUERY", "contacts-query-key")
    monkeypatch.setenv("TIKA_CONTACTS_URL", "https://devtika.trot.co.il/api/contacts/by-phone")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return captured


def test_contact_lookup_sends_key_in_header_not_url(monkeypatch):
    captured = _capture(
        monkeypatch,
        [{"matches": [{"customer_name": "Example Ltd", "email": "ada@example.com", "first_name": "Ada", "last_name": "Lovelace"}]}],
    )
    matches = fetch_matches("+972501234567")
    assert matches[0]["first_name"] == "Ada"
    assert "contacts-query-key" not in captured[0]["url"]
    assert captured[0]["headers"]["x-api-key"] == "contacts-query-key"
    assert "phone=%2B972501234567" in captured[0]["url"] or "phone=+972501234567" in captured[0]["url"]


def test_local_and_972_are_the_same_full_number():
    assert external_phone("050-123-4567") == external_phone("+972501234567")
    assert external_phone("050") == ""


def test_live_ticket_is_opened_and_transcribed(monkeypatch):
    captured = _capture(
        monkeypatch,
        [
            {"type": "hello.ack", "accepted_version": 1, "session_id": "s1", "settings": {"transcript_push_interval_ms": 2000}},
            {"type": "call.arrived.ack", "pending": {"create_ticket_url": "/support/create?call_uuid=abc"}},
            {"type": "transcript.update.ack"},
            {"type": "transcript.final.ack"},
            {"type": "call.ended.ack"},
        ],
    )
    bridge = TikaBotBridge()
    arrived = bridge.call_arrived(
        call_id="call-1",
        call_uuid="c5cb937a5dc3560ae46d8d8a6efa24f1",
        phone="+972501234567",
        started_at="2026-12-15T09:00:00+02:00",
        caller_name="Ada Lovelace",
    )
    assert arrived["pending"]["create_ticket_url"].startswith("/support/create")
    assert bridge.transcript(
        call_uuid="c5cb937a5dc3560ae46d8d8a6efa24f1",
        transcript="שלום, יש לי בעיה עם Outlook שלא נפתח.",
        summary="הלקוחה לא מצליחה לפתוח את Outlook.",
    )
    # Inside the push interval the next partial is dropped.
    assert (
        bridge.transcript(
            call_uuid="c5cb937a5dc3560ae46d8d8a6efa24f1",
            transcript="שלום, יש לי בעיה עם Outlook שלא נפתח. שוב.",
        )
        is None
    )
    bridge.call_ended(
        call_uuid="c5cb937a5dc3560ae46d8d8a6efa24f1",
        transcript="שלום, יש לי בעיה עם Outlook שלא נפתח.",
    )

    hello, event, update, final, ended = captured
    assert hello["url"] == bot_hello_url()
    assert hello["headers"]["x-api-key"] == "contacts-query-key"
    assert hello["body"]["client"] == "HebrewPBXBOT"
    assert hello["body"]["protocol_version"] == 1
    assert event["url"] == bot_events_url()
    assert event["body"]["type"] == "call.arrived"
    assert event["body"]["phone"] == "0501234567"
    assert update["body"]["type"] == "transcript.update"
    assert "Outlook" in update["body"]["transcript"]
    assert final["body"]["type"] == "transcript.final"
    assert ended["body"]["type"] == "call.ended"
    assert "api_key=contacts-query-key" in bot_ws_url()
    assert "contact.create" in hello["body"]["capabilities"]
    assert "contact.update" in hello["body"]["capabilities"]


def test_contact_created_is_stored_locally(monkeypatch):
    stored = {}

    def fake_save(phone, identity, path=None):
        stored["phone"] = phone
        stored["identity"] = identity
        return {"id": "c1"}

    monkeypatch.setattr("server.crm.save_phone_identity", fake_save)
    bridge = TikaBotBridge()
    bridge.handle_message(
        {
            "type": "contact.created",
            "source": "tika",
            "contact": {
                "id": 21,
                "customer_name": "הועדה הראל",
                "first_name": "אלינה",
                "last_name": "",
                "phone": "0546689544",
            },
        }
    )
    assert stored["phone"] == "0546689544"
    assert stored["identity"]["name"] == "אלינה"
    assert stored["identity"]["company"] == "הועדה הראל"


def test_ticket_opened_is_remembered(monkeypatch):
    monkeypatch.setattr("server.tika_contacts.store_call_tika", lambda *a, **k: {})
    bridge = TikaBotBridge()
    bridge._tickets["abc"] = {"call_id": "missing-row"}
    bridge.handle_message(
        {
            "type": "ticket.opened",
            "call_uuid": "abc",
            "ticket_id": 9501,
            "ticket_url": "/support/edit/9501",
        }
    )
    remembered = bridge.ticket_for("abc")
    assert remembered["ticket_id"] == 9501
    assert remembered["ticket_url"] == "/support/edit/9501"


def test_outbound_call_does_not_open_pending_ticket(monkeypatch):
    from types import SimpleNamespace

    from server.tika_bot import notify_call_arrived

    opened: list[dict] = []

    def _arrived(**kwargs):
        opened.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr("server.tika_bot.bot_bridge.call_arrived", _arrived)
    notify_call_arrived(
        SimpleNamespace(
            call_id="out-1",
            caller="0501234567",
            connected_line="0501234567",
            started_at="2026-12-15T09:00:00+00:00",
            direction="outbound",
        )
    )
    assert opened == []

    notify_call_arrived(
        SimpleNamespace(
            call_id="in-1",
            caller="0501234567",
            connected_line="",
            started_at="2026-12-15T09:00:00+00:00",
            direction="inbound",
        )
    )
    assert opened[0]["direction"] == "inbound"
    assert opened[0]["phone"] == "0501234567"
