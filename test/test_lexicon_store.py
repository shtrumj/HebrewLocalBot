from __future__ import annotations

from pathlib import Path

from server.asr_enhance import domain_lexicon, enhance_transcript
from server.lexicon_store import (
    add_term,
    custom_lexicon_terms,
    delete_term,
    list_terms,
    update_term,
)


def test_custom_lexicon_roundtrip(tmp_path: Path, monkeypatch):
    db = tmp_path / "lex.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    row = add_term("טרוט שלום", kind="brand", notes="greeting", path=db)
    assert row["term"] == "טרוט שלום"
    terms = custom_lexicon_terms(path=db)
    assert "טרוט שלום" in terms
    assert "טרוט" in terms
    assert any(t["term"] == "טרוט שלום" for t in list_terms(path=db))
    updated = update_term(row["id"], term="כל המועצה", kind="phrase", path=db)
    assert updated["term"] == "כל המועצה"
    assert delete_term(row["id"], path=db) is True


def test_domain_lexicon_includes_custom(monkeypatch):
    monkeypatch.setattr(
        "server.lexicon_store.custom_lexicon_terms",
        lambda path=None: ["קול המועצה", "קול", "המועצה"],
    )
    assert "קול המועצה" in domain_lexicon()


def test_brand_greeting_still_repairs():
    fixed = enhance_transcript("תודה שלום", use_bert=False)
    assert "טרוט שלום" in fixed
