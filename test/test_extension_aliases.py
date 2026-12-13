from __future__ import annotations

from pathlib import Path

from server.crm import save_analyzed_call, search_calls, upsert_customer_from_call
from server.db import ensure_db
from server.extension_aliases import (
    crm_phone_for_call,
    external_phone_from_secretary_transfer,
    get_alias,
    is_desk_extension,
    repair_extension_customer_links,
    resolve_call_parties,
    upsert_alias,
)
from server.voice_catalog import save_manifest


def test_extension_is_not_a_customer(tmp_path: Path, monkeypatch):
    db = tmp_path / "e.db"
    ensure_db(db)
    assert upsert_customer_from_call(source_phone="202", transcript="אני זהבה גלאון", path=db) is None
    assert crm_phone_for_call("202", "0504576428") == "0504576428"
    assert crm_phone_for_call("202", "200") == ""


def test_remote_party_is_connected_line_not_own_extension():
    # Monitored SIP/202 with CallerID 202 and peer 200 (internal).
    parties = resolve_call_parties(
        channel="SIP/202-0000356b",
        channel_extension="202",
        caller="202",
        connected_line="200",
    )
    assert parties["local_extension"] == "202"
    assert parties["remote"] == "200"
    assert parties["is_internal"] is True
    assert parties["external_phone"] == ""

    # Same desk, outside caller on ConnectedLineNum.
    outside = resolve_call_parties(
        channel="SIP/202-00003565",
        channel_extension="202",
        caller="202",
        connected_line="0504576428",
    )
    assert outside["remote"] == "0504576428"
    assert outside["external_phone"] == "0504576428"
    assert outside["is_internal"] is False


def test_trunk_peer_012_is_not_a_desk():
    assert not is_desk_extension("012")
    assert is_desk_extension("209")
    assert is_desk_extension("202")

    # Inbound on SIP/012 with desk 209 answered and outside CallerID.
    trunk = resolve_call_parties(
        channel="SIP/012-00003511",
        channel_extension="012",
        caller="0504576428",
        connected_line="209",
    )
    assert trunk["local_extension"] == "209"
    assert trunk["remote"] == "0504576428"
    assert trunk["external_phone"] == "0504576428"
    assert trunk["is_internal"] is False

    # Trunk + desk connected, but CallerID still the trunk peer — no fake remote 012.
    ivr = resolve_call_parties(
        channel="SIP/012-00003511",
        channel_extension="012",
        caller="012",
        connected_line="209",
    )
    assert ivr["local_extension"] == "209"
    assert ivr["remote"] == ""
    assert ivr["is_internal"] is False


def test_alias_and_repair_relinks_external_party(tmp_path: Path, monkeypatch):
    db = tmp_path / "r.db"
    catalog = tmp_path / "catalog"
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", catalog)
    ensure_db(db)

    # Old bug path: extension contact absorbed a spoken name.
    upsert_customer_from_call(
        source_phone="0504576428",
        transcript="מדברת אולגה מג'בוטינסקי",
        path=db,
    )
    # Force a fake extension customer the way the old code did.
    from server.db import connect
    import uuid

    now = "2026-12-08T10:00:00+00:00"
    bad_id = str(uuid.uuid4())
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO customers(id, name, company, notes, vibe_avg, vibe_count, call_count, created_at, updated_at)
            VALUES (?, 'זהבה גלאון', '', '', 0, 0, 1, ?, ?)
            """,
            (bad_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO contacts(id, customer_id, phone, label, is_primary, created_at)
            VALUES (?, ?, '202', 'ראשי', 1, ?)
            """,
            (str(uuid.uuid4()), bad_id, now),
        )
        conn.execute(
            """
            INSERT INTO calls(id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, customer_id, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at)
            VALUES (?, ?, ?, '202', '202', 'SIP/202-x', '1.1', '', ?, 'נושא', 'טקסט', '', 0, 'ניטרלי', 'he', '[]', ?)
            """,
            ("call-202", now, now, bad_id, now),
        )
    (catalog / "call-202").mkdir(parents=True)
    save_manifest("call-202", {"connected_line": "0504576428", "caller": "202"})

    stats = repair_extension_customer_links(path=db)
    assert stats["contacts_removed"] >= 1
    assert stats["relinked"] >= 1

    upsert_alias("202", "אליזבת", path=db)
    assert get_alias("202", path=db) == "אליזבת"
    rows = search_calls(extension="202", path=db)
    assert rows
    assert rows[0]["extension_alias"] == "אליזבת"
    assert rows[0]["customer_name"] != "זהבה גלאון"


def test_secretary_transfer_inherits_outside_phone(tmp_path: Path):
    """Customer→secretary→technician: second leg must keep the outside CLI."""
    db = tmp_path / "xfer.db"
    ensure_db(db)
    from server.db import connect

    t0 = "2026-12-13T08:47:29+00:00"
    t1 = "2026-12-13T08:48:16+00:00"
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls(id, started_at, ended_at, extension, source_phone, channel, uniqueid,
              share_uuid, customer_id, subject, transcript, summary, vibe_score, vibe_label,
              language, tags, created_at)
            VALUES
              ('sec-leg', ?, ?, '209', '0506707707', 'SIP/209-a', '1', '', NULL, '', '', '', 0, 'ניטרלי', 'he', '[]', ?),
              ('tech-leg', ?, ?, '201', '209', 'SIP/201-b', '2', '', NULL, '', '', '', 0, 'ניטרלי', 'he', '[]', ?)
            """,
            (t0, t0, t0, t1, t1, t1),
        )

    assert (
        external_phone_from_secretary_transfer(
            remote_extension="209",
            started_at=t1,
            call_id="tech-leg",
            path=db,
        )
        == "0506707707"
    )
    assert (
        crm_phone_for_call(
            "209",
            "209",
            "201",
            started_at=t1,
            call_id="tech-leg",
            path=db,
        )
        == "0506707707"
    )

    stats = repair_extension_customer_links(path=db)
    assert stats["rewritten"] >= 1
    with connect(db) as conn:
        row = dict(
            conn.execute(
                "SELECT source_phone, customer_id FROM calls WHERE id='tech-leg'"
            ).fetchone()
        )
    assert row["source_phone"] == "0506707707"
    assert row["customer_id"]
