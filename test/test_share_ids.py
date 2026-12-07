from __future__ import annotations

from pathlib import Path

from server.crm import get_call, save_analyzed_call
from server.db import ensure_db
from server.share_ids import (
    SHARE_UUID_MIN_LEN,
    ensure_call_share_uuid,
    get_call_id_by_share_uuid,
    is_valid_share_uuid,
    new_share_uuid,
    public_call_payload,
)


def test_new_share_uuid_is_long_and_valid():
    token = new_share_uuid()
    assert len(token) >= SHARE_UUID_MIN_LEN
    assert is_valid_share_uuid(token)
    assert not is_valid_share_uuid("short")
    assert not is_valid_share_uuid("abc")


def test_save_call_gets_share_uuid_and_public_lookup(tmp_path: Path, monkeypatch):
    db = tmp_path / "share.db"
    ensure_db(db)
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")

    row = save_analyzed_call(
        call_id="call-share-1",
        started_at="2026-12-07T12:00:00+00:00",
        ended_at="2026-12-07T12:01:00+00:00",
        extension="209",
        source_phone="0521234567",
        channel="SIP/209-1",
        uniqueid="1.2",
        transcript="שלום. יש תקלה באינטרנט ולא עובד.",
        language="he",
        speakers=["agent", "caller"],
        segments=[
            {
                "speaker": "agent",
                "text": "טרוט שלום",
                "t0": 0.0,
                "t1": 1.0,
                "final": True,
            }
        ],
        path=db,
    )
    assert len(row.get("share_uuid") or "") >= SHARE_UUID_MIN_LEN
    assert row.get("share_path") == f"/calls/{row['share_uuid']}"

    again = save_analyzed_call(
        call_id="call-share-1",
        started_at="2026-12-07T12:00:00+00:00",
        ended_at="2026-12-07T12:02:00+00:00",
        transcript="שלום. יש תקלה באינטרנט ולא עובד. תודה.",
        language="he",
        path=db,
    )
    assert again["share_uuid"] == row["share_uuid"]

    found = get_call_id_by_share_uuid(row["share_uuid"], path=db)
    assert found == "call-share-1"
    payload = public_call_payload("call-share-1", path=db)
    assert payload is not None
    assert payload["share_uuid"] == row["share_uuid"]
    assert payload["segments"]

    loaded = get_call("call-share-1", path=db)
    assert loaded is not None
    assert loaded["share_uuid"] == row["share_uuid"]


def test_ensure_share_uuid_for_catalog_only(tmp_path: Path, monkeypatch):
    db = tmp_path / "share2.db"
    ensure_db(db)
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    from server.voice_catalog import save_manifest

    save_manifest("only-catalog", {"started_at": "2026-12-07T12:00:00+00:00"})
    token = ensure_call_share_uuid("only-catalog", path=db)
    assert len(token) >= SHARE_UUID_MIN_LEN
    assert get_call_id_by_share_uuid(token, path=db) == "only-catalog"
