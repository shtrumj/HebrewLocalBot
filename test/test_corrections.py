"""ASR gold corrections and stutter helpers."""

from pathlib import Path

import numpy as np

from server.corrections import apply_correction, correction_stats, list_corrections
from server.voice_catalog import (
    catalog_dir,
    collapse_stutter_text,
    save_manifest,
    save_segments,
    write_wav_pcm16,
)


def test_collapse_stutter_drops_adjacent_and_fragment():
    assert collapse_stutter_text("מה נשמע? נשמע?") == "מה נשמע?"
    assert collapse_stutter_text("ניסיתי ניסיתי לחזור לחזור") == "ניסיתי לחזור"
    laugh = "אני זוכרת אצלכם. חה תשאיר לי את היום. " + ("ה" * 40) + " מה איתך?"
    assert collapse_stutter_text(laugh) == "אני זוכרת אצלכם. (צחוק) תשאיר לי את היום. (צחוק) מה איתך?"
    assert collapse_stutter_text("חה " + ("ח" * 29) + " חה תפסיק") == "(צחוק) תפסיק"
    assert collapse_stutter_text("שהוא פה רק כמה ימים") == "שהוא פה רק כמה ימים"
    assert collapse_stutter_text("החברה הטלפון") == "החברה הטלפון"


def test_apply_correction_writes_gold_clip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr(
        "server.corrections._promote_lexicon", lambda after_text: None
    )

    call_id = "call-fix"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 2, 500, dtype="<i2").tobytes()
    write_wav_pcm16(base / "agent.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-07T09:47:52+00:00", "channel": "SIP/209"})
    save_segments(
        call_id,
        [
            {
                "speaker": "agent",
                "text": "עוד שלום",
                "t0": 0.0,
                "t1": 1.0,
                "final": True,
            }
        ],
    )

    result = apply_correction(
        call_id,
        text="טרוט שלום",
        speaker="agent",
        t0=0.0,
        t1=1.0,
        path=db,
    )
    assert result["segments"][0]["text"] == "טרוט שלום"
    clip = tmp_path / result["correction"]["clip_path"]
    assert clip.exists()
    rows = list_corrections(call_id=call_id, path=db)
    assert len(rows) == 1
    assert rows[0]["after_text"] == "טרוט שלום"
    stats = correction_stats(path=db)
    assert stats["count"] == 1

    # Re-saving the same gold text must not stack duplicate rows.
    again = apply_correction(
        call_id,
        text="טרוט שלום",
        speaker="agent",
        t0=0.0,
        t1=1.0,
        path=db,
    )
    assert again.get("deduped") is True
    rows2 = list_corrections(call_id=call_id, path=db)
    assert len(rows2) == 1

    # A real rewrite on the same window replaces the previous gold row.
    rewritten = apply_correction(
        call_id,
        text="טרוט שלום אושר",
        speaker="agent",
        t0=0.0,
        t1=1.0,
        path=db,
    )
    assert rewritten.get("deduped") is False
    rows3 = list_corrections(call_id=call_id, path=db)
    assert len(rows3) == 1
    assert rows3[0]["after_text"] == "טרוט שלום אושר"


def test_correction_keeps_the_other_speaker(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections._promote_lexicon", lambda after_text: None)

    call_id = "call-two"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 4, 500, dtype="<i2").tobytes()
    write_wav_pcm16(base / "mixed.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-07T13:58:49+00:00", "channel": "SIP/202"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "תשאיר לי את היום.", "t0": 12.8, "t1": 14.6, "final": True},
            {"speaker": "agent", "text": "מה איתך? הכל טוב?", "t0": 16.4, "t1": 20.0, "final": True},
            {"speaker": "caller", "text": "נראה אותך כבר.", "t0": 26.0, "t1": 28.0, "final": True},
        ],
    )
    result = apply_correction(
        call_id,
        text="עשית לי את היום.",
        speaker="caller",
        t0=12.8,
        t1=26.0,
        path=db,
    )
    texts = [(seg["speaker"], seg["text"]) for seg in result["segments"]]
    assert ("agent", "מה איתך? הכל טוב?") in texts
    assert ("caller", "עשית לי את היום.") in texts
    assert ("caller", "נראה אותך כבר.") in texts


def test_approved_suggestion_drops_only_that_mark(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections._promote_lexicon", lambda after_text: None)

    call_id = "call-approve"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 2, 500, dtype="<i2").tobytes()
    write_wav_pcm16(base / "mixed.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-07T13:58:49+00:00", "channel": "SIP/202"})
    save_segments(
        call_id,
        [
            {
                "speaker": "caller",
                "text": "תשאיר לי את היום. אצלכם.",
                "t0": 12.8,
                "t1": 14.6,
                "final": True,
                "loose": [
                    {"text": "תשאיר לי את היום", "alt": "עשית לי את היום", "level": "call"},
                    {"text": "אצלכם", "level": "word"},
                ],
            }
        ],
    )
    result = apply_correction(
        call_id,
        text="עשית לי את היום. אצלכם.",
        speaker="caller",
        t0=12.8,
        t1=14.6,
        path=db,
    )
    loose = result["segments"][0].get("loose") or []
    assert [mark["text"] for mark in loose] == ["אצלכם"]
    assert result["segments"][0]["text"] == "עשית לי את היום. אצלכם."
