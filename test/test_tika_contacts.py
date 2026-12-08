from __future__ import annotations

from pathlib import Path

from server.crm import save_analyzed_call, search_calls
from server.db import ensure_db
from server.tika_contacts import (
    enrich_calls_from_tika,
    external_phone,
    identity_from_matches,
)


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

    def fake_matches(phone: str, *, path: Path | None = None):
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
