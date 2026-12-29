"""ASR gold corrections and stutter helpers."""

from pathlib import Path

import numpy as np

from server.corrections import (
    apply_correction,
    correction_stats,
    list_corrections,
    reassign_turn_speaker,
)
from server.voice_catalog import (
    catalog_dir,
    collapse_stutter_text,
    save_manifest,
    save_segments,
    write_wav_pcm16,
)


def test_global_correction_pairs_do_not_rewrite_unrelated_words(monkeypatch):
    from server import corrections

    monkeypatch.setattr(
        corrections,
        "correction_pairs",
        lambda limit=60, path=None: [
            ("אני", "אני אחזור אליך בעוד דקה, שירן"),
            ("מה", "אוקיי."),
            ("לא", "כן"),
            ("לא, סלקו.", "לא, סלקום."),
        ],
    )
    assert corrections.apply_correction_pairs("אני עובר מחשב.") == "אני עובר מחשב."
    assert corrections.apply_correction_pairs("תהיה אותו סיסמה אבל.") == "תהיה אותו סיסמה אבל."
    assert corrections.apply_correction_pairs("אתה מבין מה אני אומר?") == "אתה מבין מה אני אומר?"
    assert corrections.apply_correction_pairs("הוא לא עובד") == "הוא לא עובד"
    assert corrections.apply_correction_pairs("לא, סלקו.") == "לא, סלקום."

    from server.asr_enhance import enhance_transcript

    long_turn = (
        "הוא לא, הוא עדיין לוחץ עליי. אבל היה לי רעיון. "
        "אני בכל מקרה עובר מחשב פה במשרד שלי. אני עובר מחשב. "
        "אז אולי כבר תתקינו את זה מחדש. אני לא חוזר על המחשב הקודם. "
        "אתה מבין מה אני אומר?"
    )
    enhanced = enhance_transcript(long_turn, language="he", use_bert=False)
    assert "עובר" in enhanced and "מחשב" in enhanced
    assert "אני אחזור אליך בעוד דקה" not in enhanced


def test_unvoiced_burst_is_not_marked_as_laughter():
    import numpy as np

    from server.voice_catalog import drop_unvoiced_laughter

    rate = 16_000
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 6000, int(0.5 * rate)).astype(np.float32)
    assert drop_unvoiced_laughter("(צחוק).", noise, 0.0, 0.45, sample_rate=rate) == ""

    t = np.arange(int(0.8 * rate), dtype=np.float32) / rate
    voiced = (5000 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    assert drop_unvoiced_laughter("(צחוק)", voiced, 0.0, 0.7, sample_rate=rate) == "(צחוק)"
    assert drop_unvoiced_laughter("הלו.", noise, 0.0, 0.45, sample_rate=rate) == "הלו."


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


def test_silence_on_a_turn_drops_that_line_and_keeps_the_other(tmp_path: Path, monkeypatch):
    def isolated(call_id: str, create: bool = True) -> Path:
        folder = tmp_path / "catalog" / call_id
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return folder

    monkeypatch.setattr("server.storage.resolve_call_dir", isolated)
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections._promote_lexicon", lambda after_text: None)

    call_id = "call-quiet-turn"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 30, 800, dtype="<i2").tobytes()
    write_wav_pcm16(base / "caller.wav", pcm)
    write_wav_pcm16(base / "agent.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-16T07:29:09+00:00", "channel": "SIP/209"})
    save_segments(
        call_id,
        [
            {"speaker": "agent", "text": "אופק אלבז ואילן בתמיכה מרחוק.", "t0": 23.06, "t1": 25.70, "final": True},
            {"speaker": "caller", "text": "נדבר עם אילן.", "t0": 23.36, "t1": 24.26, "final": True},
            {"speaker": "caller", "text": "אוקיי, תודה.", "t0": 25.74, "t1": 27.22, "final": True},
        ],
    )
    from server.corrections import export_training_rows

    result = apply_correction(
        call_id,
        text="",
        speaker="caller",
        t0=23.36,
        t1=24.26,
        silence=True,
        path=db,
    )
    texts = [(seg["speaker"], seg["text"]) for seg in result["segments"]]
    assert ("caller", "נדבר עם אילן.") not in texts
    assert ("agent", "אופק אלבז ואילן בתמיכה מרחוק.") in texts
    assert ("caller", "אוקיי, תודה.") in texts
    assert result["correction"]["status"] == "silence"
    assert result["correction"]["after_text"] == ""
    rows = export_training_rows(path=db)
    assert rows[0]["silence"] is True
    assert rows[0]["sentence"] == ""


def test_silence_drops_a_fifty_millisecond_hello(tmp_path: Path, monkeypatch):
    def isolated(call_id: str, create: bool = True) -> Path:
        folder = tmp_path / "catalog" / call_id
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return folder

    monkeypatch.setattr("server.storage.resolve_call_dir", isolated)
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections._promote_lexicon", lambda after_text: None)

    call_id = "call-short-hello"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 4, 200, dtype="<i2").tobytes()
    write_wav_pcm16(base / "caller.wav", pcm)
    write_wav_pcm16(base / "agent.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-27T08:26:14+00:00", "channel": "SIP/206"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "הלו.", "t0": 0.0, "t1": 0.05, "final": True},
            {"speaker": "agent", "text": "בוקר טוב.", "t0": 1.74, "t1": 2.5, "final": True},
        ],
    )

    result = apply_correction(
        call_id,
        text="",
        speaker="caller",
        from_speaker="caller",
        t0=0.0,
        t1=0.1,
        silence=True,
        path=db,
    )
    texts = [(seg["speaker"], seg["text"]) for seg in result["segments"]]
    assert ("caller", "הלו.") not in texts
    assert ("agent", "בוקר טוב.") in texts
    assert result["correction"]["status"] == "silence"
    assert result["correction"]["before_text"] == "הלו."


def test_reassigning_a_turn_moves_only_that_speaker(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections._promote_lexicon", lambda after_text: None)

    call_id = "call-reassign"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 60, 700, dtype="<i2").tobytes()
    write_wav_pcm16(base / "caller.wav", pcm)
    write_wav_pcm16(base / "agent.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-16T08:49:14+00:00", "channel": "SIP/207"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "כי התדירות שלהם", "t0": 44.8, "t1": 49.2, "final": True},
            {"speaker": "agent", "text": "זה רק בבוקר", "t0": 48.2, "t1": 51.1, "final": True},
        ],
    )
    result = apply_correction(
        call_id,
        text="כי התדירות שלהם",
        speaker="agent",
        from_speaker="caller",
        t0=44.8,
        t1=49.2,
        path=db,
    )
    rows = [(seg["speaker"], seg["text"]) for seg in result["segments"]]
    assert ("caller", "כי התדירות שלהם") not in rows
    assert ("agent", "כי התדירות שלהם") in rows
    assert ("agent", "זה רק בבוקר") in rows


def test_reassign_speaker_leaves_a_grazing_neighbor(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)

    call_id = "call-swap"
    base = catalog_dir(call_id)
    pcm = np.full(16_000 * 8, 400, dtype="<i2").tobytes()
    write_wav_pcm16(base / "caller.wav", pcm)
    write_wav_pcm16(base / "agent.wav", pcm)
    save_manifest(call_id, {"started_at": "2026-12-16T12:32:31+00:00", "channel": "SIP/209"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "טוב, סבבה.", "t0": 69.5, "t1": 70.24, "final": True},
            {
                "speaker": "agent",
                "text": "אני יכולה לעשות לו חניה.",
                "t0": 70.17,
                "t1": 74.18,
                "final": True,
            },
        ],
    )
    result = reassign_turn_speaker(
        call_id,
        t0=69.5,
        t1=70.24,
        from_speaker="caller",
        speaker="agent",
    )
    rows = [(seg["speaker"], seg["text"], round(float(seg["t1"]), 2)) for seg in result["segments"]]
    assert ("agent", "טוב, סבבה.", 70.24) in rows
    assert ("agent", "אני יכולה לעשות לו חניה.", 74.18) in rows
    back = reassign_turn_speaker(
        call_id,
        t0=69.5,
        t1=70.24,
        from_speaker="agent",
        speaker="caller",
    )
    rows = [(seg["speaker"], seg["text"]) for seg in back["segments"]]
    assert ("caller", "טוב, סבבה.") in rows
    assert ("agent", "אני יכולה לעשות לו חניה.") in rows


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
    assert loose == []
    assert result["segments"][0]["text"] == "עשית לי את היום. אצלכם."


def test_update_correction_text_drops_words(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    call_id = "call-edit"
    save_manifest(call_id, {"channel": "SIP/209"})
    save_segments(
        call_id,
        [
            {
                "speaker": "caller",
                "text": "יאללה. טלי מסגם, מי זו?",
                "t0": 6.3,
                "t1": 7.54,
                "final": True,
            }
        ],
    )
    from server.corrections import ensure_corrections_table, update_correction_text
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (?, ?, 'caller', 6.3, 7.54, ?, ?, '', 'applied', '', 'now')
            """,
            ("c1", call_id, "יאללה. טלי", "יאללה. טלי מסגם, מי זו?"),
        )
    item = update_correction_text("c1", "טלי מסגם, מי זו?", path=db)
    assert item["after_text"] == "טלי מסגם, מי זו?"
    assert item["status"] == "applied"
    from server.voice_catalog import load_segments

    assert load_segments(call_id)[0]["text"] == "טלי מסגם, מי זו?"


def test_silence_mark_drops_the_turn_and_trains_empty(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    monkeypatch.setattr("server.db.DB_PATH", tmp_path / "test.db")
    db = tmp_path / "test.db"
    call_id = "call-quiet"
    save_manifest(call_id, {"channel": "SIP/206"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "אוקיי, אז אין", "t0": 79.2, "t1": 80.1, "final": True},
            {"speaker": "agent", "text": "אין מה לעשות", "t0": 79.4, "t1": 81.5, "final": True},
        ],
    )
    clip = tmp_path / "quiet.wav"
    import wave

    with wave.open(str(clip), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 8000)
    from server.corrections import (
        ensure_corrections_table,
        export_training_rows,
        update_correction_text,
    )
    from server.db import connect
    from server.voice_catalog import load_segments

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (?, ?, 'caller', 79.2, 80.1, ?, ?, ?, 'applied', '', 'now')
            """,
            ("quiet", call_id, "אוקיי, אז אין מה לעשות", "אוקיי, אז אין", "quiet.wav"),
        )
    item = update_correction_text("quiet", "", path=db, silence=True)
    assert item["status"] == "silence"
    assert item["after_text"] == ""
    speakers = [seg["speaker"] for seg in load_segments(call_id)]
    assert speakers == ["agent"]
    rows = export_training_rows(path=db)
    assert rows[0]["silence"] is True
    assert rows[0]["sentence"] == ""


def test_approve_correction_leaves_default_queue(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.db.DB_PATH", tmp_path / "test.db")
    db = tmp_path / "test.db"
    from server.corrections import ensure_corrections_table, list_corrections, update_correction_text
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('keep', 'call-a', 'caller', 0, 1, 'לפני', 'אחרי', '', 'applied', '', 'now'),
              ('done', 'call-b', 'agent', 1, 2, 'לפני', 'טיוטה', '', 'applied', '', 'now')
            """
        )
    item = update_correction_text("done", "טלי מסגם", path=db, approve=True)
    assert item["status"] == "approved"
    assert item["after_text"] == "טלי מסגם"
    visible = list_corrections(path=db, include_approved=False)
    assert [row["id"] for row in visible] == ["keep"]
    stored = list_corrections(path=db)
    assert {row["id"] for row in stored} == {"keep", "done"}


def test_approving_one_fix_closes_the_whole_call(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.db.DB_PATH", tmp_path / "test.db")
    db = tmp_path / "test.db"
    from server.corrections import (
        correction_stats,
        ensure_corrections_table,
        list_corrections,
        update_correction_text,
    )
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('a1', 'call-a', 'caller', 0, 1, 'לפני ארוך', 'אחרי ארוך', '', 'applied', '', '1'),
              ('a2', 'call-a', 'agent', 1, 2, 'עוד לפני', 'עוד אחרי', '', 'applied', '', '2'),
              ('b1', 'call-b', 'caller', 0, 1, 'אחר', 'נשאר', '', 'applied', '', '3')
            """
        )
    assert correction_stats(path=db)["unverified_calls"] == 2
    update_correction_text("a1", "אחרי מתוקן", path=db, approve=True)
    stats = correction_stats(path=db)
    assert stats["unverified_calls"] == 1
    assert stats["unverified_corrections"] == 1
    assert stats["approved_calls"] == 1
    visible = list_corrections(path=db, include_approved=False)
    assert [row["id"] for row in visible] == ["b1"]


def test_silence_correction_leaves_default_queue(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    monkeypatch.setattr("server.db.DB_PATH", tmp_path / "test.db")
    db = tmp_path / "test.db"
    call_id = "call-quiet-queue"
    save_manifest(call_id, {"channel": "SIP/206"})
    save_segments(
        call_id,
        [
            {"speaker": "caller", "text": "אוקיי, אז אין", "t0": 79.2, "t1": 80.1, "final": True},
            {"speaker": "agent", "text": "אין מה לעשות", "t0": 79.4, "t1": 81.5, "final": True},
        ],
    )
    from server.corrections import ensure_corrections_table, update_correction_text
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('quiet', ?, 'caller', 79.2, 80.1, 'אוקיי, אז אין', 'אוקיי, אז אין', '', 'applied', '', '1'),
              ('keep', 'call-keep', 'agent', 1, 2, 'לפני', 'אחרי', '', 'applied', '', '2')
            """,
            (call_id,),
        )
    assert correction_stats(path=db)["unverified_corrections"] == 2
    item = update_correction_text("quiet", "", path=db, silence=True)
    assert item["status"] == "silence"
    visible = list_corrections(path=db, include_approved=False)
    assert [row["id"] for row in visible] == ["keep"]
    stored = list_corrections(path=db)
    assert {row["id"] for row in stored} == {"quiet", "keep"}
    stats = correction_stats(path=db)
    assert stats["unverified_calls"] == 1
    assert stats["unverified_corrections"] == 1


def test_long_gold_clip_is_split_into_whisper_windows(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.corrections.GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    from server.corrections import (
        ensure_corrections_table,
        export_training_rows,
        split_gold_for_whisper,
    )
    from server.db import connect
    from server.voice_catalog import write_wav_pcm16

    clip = tmp_path / "long.wav"
    write_wav_pcm16(clip, b"\x00\x10" * (16_000 * 32))
    heard = [
        {"text": "שלום", "t0": 0.2, "t1": 1.0},
        {"text": "נאוה", "t0": 16.0, "t1": 17.0},
        {"text": "תודה", "t0": 29.0, "t1": 30.5},
    ]
    chunks = split_gold_for_whisper(
        {"id": "long", "audio": str(clip), "sentence": "שלום נאוה תודה", "call_id": "c"},
        heard_words=heard,
    )
    assert [chunk["sentence"] for chunk in chunks] == ["שלום", "נאוה", "תודה"]
    assert all(Path(item["audio"]).exists() for item in chunks)
    assert all(item["split_t1"] - item["split_t0"] <= 30 for item in chunks)

    short = tmp_path / "short.wav"
    write_wav_pcm16(short, b"\x00\x10" * 16_000)
    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (
              'marked', 'call-bidi', 'caller', 0, 1,
              'תודה.', '\u202bכן.', 'short.wav', 'applied', '', 'now'
            )
            """
        )
    rows = export_training_rows(path=db)
    assert rows[0]["sentence"] == "כן."


def test_gold_text_keeps_one_digit_form():
    from server.corrections import canonical_gold_text, trim_window_to_gold

    assert canonical_gold_text("ב -1476, נכון? לא, 334-6121") == "ב 1476, נכון? לא, 3346121"
    heard = [
        {"text": "אני", "t0": 0.1, "t1": 0.4},
        {"text": "היום", "t0": 0.45, "t1": 0.8},
        {"text": "מהבית", "t0": 0.85, "t1": 1.3},
        {"text": "ובמחשב", "t0": 1.6, "t1": 2.2},
        {"text": "נייד", "t0": 2.25, "t1": 2.7},
        {"text": "שלי", "t0": 2.75, "t1": 3.1},
    ]
    window = trim_window_to_gold("ובמחשב נייד שלי", heard, 3.4)
    assert window is not None
    assert window[0] > 1.2
    assert window[1] >= 3.1
    assert trim_window_to_gold("משפט אחר לגמרי כאן", heard, 3.4) is None
