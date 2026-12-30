from collections import Counter

from server import asr_score
from server.asr_candidates import rank_candidates
from server.corrections import canonical_gold_text, ensure_corrections_table, same_gold_text, update_correction_text
from server.db import connect
from server.lexicon_store import add_term, custom_lexicon_terms, protected_words
from server.voice_catalog import group_words_into_turns, write_wav_pcm16


def _insert(db, cid, t0, t1, text, clip="", status="applied"):
    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """INSERT INTO asr_corrections(id, call_id, speaker, t0, t1, before_text, after_text,
               clip_path, status, adapter_id, created_at)
               VALUES (?, 'call-x', 'caller', ?, ?, '', ?, ?, ?, '', 'now')""",
            (cid, t0, t1, text, clip, status),
        )


def test_numbers_in_words_match_digits():
    assert asr_score.text_match_score("עשרים וחמש דקות", "25 דקות") == 100
    assert asr_score.text_match_score("בשלוש", "ב-3") == 100
    assert asr_score.text_match_score("עשרים דקות", "30 דקות") < 100
    assert asr_score.word_errors("בוודאי", "בודאי")[0] == 0
    assert asr_score.text_match_score("אההההההה טוב", "אהה טוב") == 100


def test_canonical_text_keeps_structured_numbers():
    assert canonical_gold_text("הכתובת 192-168-1-20") == "הכתובת 192.168.1.20"
    assert canonical_gold_text("בתאריך 12/05/2026") == "בתאריך 12/05/2026"
    assert canonical_gold_text("050-123-4567") == "0501234567"
    assert canonical_gold_text("מה קורה ?") == "מה קורה?"
    assert same_gold_text("מה קורה ?", "מה קורה?")


def test_approving_keeps_silence_rows(tmp_path, monkeypatch):
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    db = tmp_path / "t.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    _insert(db, "a", 0, 2, "שלום לך")
    _insert(db, "b", 3, 5, "", status="silence")
    update_correction_text("a", "שלום לך", approve=True, path=db)
    with connect(db) as conn:
        assert conn.execute("SELECT status FROM asr_corrections WHERE id='b'").fetchone()[0] == "silence"


def test_measurement_skips_clips_under_half_a_second(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    monkeypatch.setattr(asr_score, "load_gold_calls", lambda: ["call-x"])
    for cid, secs in (("short", 0.3), ("long", 2.0)):
        clip = tmp_path / f"{cid}.wav"
        write_wav_pcm16(clip, b"\x10\x00" * int(16000 * secs))
        _insert(db, cid, 0, secs, "שלום", clip=str(clip))
    assert [r["id"] for r in asr_score.select_gold_rows(path=db)] == ["long"]


def test_auto_collected_words_only_protect(tmp_path):
    db = tmp_path / "l.db"
    add_term("טרוט", kind="brand", path=db)
    add_term("טרוט", kind="name", notes="from ASR correction", path=db)
    add_term("ועכשיו", kind="name", notes="from ASR correction", path=db)
    assert custom_lexicon_terms(path=db) == ["טרוט"]
    add_term("טייכר", kind="name", notes="confirmed detected ASR term", path=db)
    assert protected_words(path=db) == {"טייכר"}


def test_turns_can_keep_spoken_repeats():
    words = [{"text": "ביי", "speaker": "agent", "t0": 0.0, "t1": 0.3},
             {"text": "ביי", "speaker": "agent", "t0": 0.4, "t1": 0.7}]
    assert group_words_into_turns(words, keep_repeats=True)[0]["text"] == "ביי ביי"
    assert group_words_into_turns(words)[0]["text"] == "ביי"


def test_candidates_spread_across_extensions():
    segs = [{"t0": i * 10.0, "t1": i * 10.0 + 5, "speaker": "caller",
             "text": "יש לי בעיה עם המחשב במשרד מאז אתמול בבוקר"} for i in range(5)]
    calls = [{"id": str(i), "extension": "200" if i < 4 else "207", "source_phone": f"05000000{i}",
              "segments": segs} for i in range(5)]
    out = rank_candidates(calls, Counter({"200": 100.0}))
    assert out[0]["extension"] == "207"
    assert sum(c["extension"] == "200" for c in out) == 2
    assert len(out[0]["turns"]) == 3


def test_review_queue_flags_old_rewrite_leftovers(tmp_path):
    from server.asr_review import build_review_queue

    db = tmp_path / "t.db"
    _insert(db, "a", 0, 3, "למה אני שצריך אותך?")
    _insert(db, "b", 4, 7, "אני אכתב אותם במייל")
    queue = build_review_queue(path=db, score={}, progress_path=tmp_path / "p.json",
                               state_path=tmp_path / "s.json", gold_calls=["call-x"])
    assert [(c["id"], c["kinds"]) for c in queue["clips"]] == [("a", ["leftover"])]
