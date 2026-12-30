import struct
import wave
from pathlib import Path

from server.asr_score import is_significant_correction, measure_active_model, text_match_score


def test_score_history_keeps_every_measurement(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.asr_score.SCORE_PATH", tmp_path / "score.json")
    from server.asr_score import load_score_history, record_score_history

    record_score_history(
        {
            "model_score": 48.9,
            "old_score": 16.9,
            "gain": 32.0,
            "measured": 6,
            "measured_at": "2026-12-15T10:47:19Z",
            "adapter": "data/asr_adapters/first",
        }
    )
    record_score_history(
        {
            "model_score": 51.1,
            "old_score": 16.9,
            "gain": 34.2,
            "measured": 6,
            "measured_at": "2026-12-15T10:51:37Z",
            "adapter": "data/asr_adapters/second",
        }
    )
    record_score_history(
        {
            "model_score": 51.1,
            "measured_at": "2026-12-15T10:51:37Z",
            "adapter": "data/asr_adapters/second",
        }
    )
    points = load_score_history()
    assert [point["model_score"] for point in points] == [48.9, 51.1]
    assert points[0]["adapter"] == "first"


def test_training_history_counts_clips_and_finished_runs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.db.DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr("server.asr_score.SCORE_PATH", tmp_path / "score.json")
    from server.asr_score import training_history
    from server.corrections import ensure_corrections_table
    from server.db import connect

    ensure_corrections_table(tmp_path / "test.db")
    with connect(tmp_path / "test.db") as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('a', 'c', 'caller', 0, 1, 'לפני', 'אחרי', '', 'applied', '', '2026-12-07T01:00:00Z'),
              ('b', 'c', 'caller', 0, 1, 'לפני', 'אחרי', '', 'applied', '', '2026-12-08T01:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO asr_train_jobs(
              id, status, progress, adapter_path, correction_count, error, created_at, updated_at
            ) VALUES
              ('ok', 'done', '', 'data/asr_adapters/demo', 2, '', '2026-12-08T02:00:00Z', '2026-12-08T03:00:00Z'),
              ('bad', 'error', '', '', 2, 'x', '2026-12-08T04:00:00Z', '2026-12-08T04:00:00Z')
            """
        )
    history = training_history(path=tmp_path / "test.db")
    assert [(row["t"], row["total"]) for row in history["clips"]] == [
        ("2026-12-07", 1),
        ("2026-12-08", 2),
    ]
    assert history["trains"] == [{"t": "2026-12-08T03:00:00Z", "clips": 2, "adapter": "demo"}]
    assert history["scores"] == []


def test_match_score_rewards_the_gold_text():
    assert text_match_score("טרוט שלום", "טרוט שלום") == 100
    assert text_match_score("334-6121", "3346121") == 100
    assert text_match_score("שלוש שלוש ארבע שש אחת שתיים אחת", "3346121") == 100
    assert text_match_score("יש אחת", "יש אחת") == 100
    weak = text_match_score("יאללה טלי מפגע", "טלי מסגם")
    assert weak < 88
    assert is_significant_correction("יאללה טלי מפגע מי זו", "טלי מסגם מי זו")
    assert not is_significant_correction("טרוט שלום", "טרוט שלום")


def test_spelled_letters_match_across_scripts():
    from server.asr_score import _comparable, word_errors

    gold = "רגע, חכי s.u.p.p"
    for heard in ("רגע, חכי S.U.P.P", "רגע חכי S U P P", "רגע, חכי s-u-p-p", "רגע, חכי אס יו פי פי", "רגע חכי אס.יו.פי.פי"):
        assert text_match_score(heard, gold) == 100
        assert word_errors(heard, gold) == (0, 3)
    assert text_match_score("נקודה סי או נקודה איי אל?", "נקודה CO נקודה IL?") == 100
    assert text_match_score("איי בי סי", "abc") == 100
    assert text_match_score("זה וי-פי-אן", "זה VPN") == 100
    assert text_match_score("דאבל יו ג׳י אייץ׳", "w.g.h") == 100
    assert not is_significant_correction("טי אר או טי", "T.R.O.T")
    # A wrong letter still costs, and a neighboring Hebrew word stays Hebrew.
    assert 80 < text_match_score("רגע, חכי אס יו פי בי", gold) < 100
    assert text_match_score("או אס יו פי", "או s.u.p") == 100
    assert text_match_score("רגע, חכים. איפה פיפיס?", gold) == 37.5
    # Ordinary Hebrew is untouched.
    for left, right in (("או אם תרצה", "או אף תרצה"), ("יש VPN או אם", "יש VPN או אף"), ("אס", "s")):
        assert _comparable(left, right) == (left.lower(), right.lower())


def test_measure_scores_model_against_gold(tmp_path: Path, monkeypatch):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack("<h", 0) * 16000)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    monkeypatch.setattr("server.asr_score.SCORE_PATH", tmp_path / "score.json")
    monkeypatch.setattr("server.asr_score.EVAL_PATH", tmp_path / "eval.json")
    monkeypatch.setattr("server.asr_score.GOLD_PATH", tmp_path / "gold.json")
    from server.corrections import ensure_corrections_table
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (
              'c1', 'call-1', 'caller', 0, 2,
              'יאללה טלי מפגע מי זו', 'טלי מסגם מי זו',
              'clip.wav', 'approved', '', 'now'
            )
            """
        )

    monkeypatch.setattr(
        "server.asr_train.inference.EvalDecoder",
        lambda adapter="": (lambda _audio: "טלי מסגם מי זו" if adapter else "יאללה טלי מפגע מי זו"),
    )
    monkeypatch.setattr(
        "server.asr_train.inference.active_adapter_path",
        lambda: "data/asr_adapters/demo",
    )
    report = measure_active_model(path=db)
    assert report["measured"] == 1
    assert report["model_score"] == 100
    assert report["old_score"] < report["model_score"]
    assert report["gain"] > 0
    assert report["samples"][0]["model_text"] == "טלי מסגם מי זו"


def test_eval_call_is_measured_even_when_the_edit_is_small(tmp_path: Path, monkeypatch):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack("<h", 0) * 16000)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    monkeypatch.setattr("server.asr_score.SCORE_PATH", tmp_path / "score.json")
    monkeypatch.setattr("server.asr_score.EVAL_PATH", tmp_path / "eval.json")
    monkeypatch.setattr("server.asr_score.GOLD_PATH", tmp_path / "gold.json")
    from server.asr_score import call_correction_benchmark, measure_active_model, set_eval_call
    from server.corrections import ensure_corrections_table
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (
              'small', 'call-eval', 'caller', 0, 1,
              'מה הם צריכים? הרשעת מנהלת.',
              'מה הם צריכים? הרשאת מנהל.',
              'clip.wav', 'applied', '', 'now'
            )
            """
        )
    set_eval_call("call-eval", True)
    bench = call_correction_benchmark("call-eval", path=db)
    assert bench["enabled"] is True
    assert bench["corrections"] == 1
    assert bench["before_score"] == bench["turns"][0]["before_score"]
    assert bench["before_score"] < 100
    assert bench["full_score"] == bench["before_score"]

    monkeypatch.setattr(
        "server.asr_train.inference.EvalDecoder",
        lambda adapter="": (lambda _audio: "מה הם צריכים? הרשאת מנהל." if adapter else "יאללה טלי מפגע מי זו"),
    )
    monkeypatch.setattr(
        "server.asr_train.inference.active_adapter_path",
        lambda: "data/asr_adapters/demo",
    )
    report = measure_active_model(path=db)
    assert report["measured"] == 1
    assert report["samples"][0]["eval"] is True
    assert report["samples"][0]["model_score"] == 100
    assert report["eval_calls"] == ["call-eval"]
    assert report["verified"] is False


def test_gold_calls_are_the_only_score_and_stay_out_of_training(tmp_path: Path, monkeypatch):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(struct.pack("<h", 0) * 16000)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    monkeypatch.setattr("server.asr_score.SCORE_PATH", tmp_path / "score.json")
    monkeypatch.setattr("server.asr_score.EVAL_PATH", tmp_path / "eval.json")
    monkeypatch.setattr("server.asr_score.GOLD_PATH", tmp_path / "gold.json")
    monkeypatch.setattr("server.asr_score.GOLD_PATH", tmp_path / "gold.json")
    from server.asr_score import measure_active_model, set_gold_call
    from server.corrections import ensure_corrections_table, export_training_rows
    from server.db import connect

    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('gold-row', 'verified', 'caller', 0, 1, 'לפני ארוך מאוד', 'אחרי המתוקן', 'clip.wav', 'applied', '', 'now'),
              ('train-row', 'ordinary', 'caller', 0, 1, 'יאללה טלי מפגע מי זו', 'טלי מסגם מי זו', 'clip.wav', 'approved', '', 'now')
            """
        )
    assert set_gold_call("verified", True) == ["verified"]
    assert set_gold_call("second", True) == ["verified", "second"]

    rows = export_training_rows(path=db)
    assert [row["call_id"] for row in rows] == ["ordinary"]

    monkeypatch.setattr(
        "server.asr_train.inference.EvalDecoder",
        lambda adapter="": (lambda _audio: "אחרי המתוקן" if adapter else "יאללה טלי מפגע מי זו"),
    )
    monkeypatch.setattr(
        "server.asr_train.inference.active_adapter_path",
        lambda: "data/asr_adapters/demo",
    )
    report = measure_active_model(path=db)
    assert report["verified"] is True
    assert report["gold_calls"] == ["verified", "second"]
    assert report["measured"] == 1
    assert report["samples"][0]["call_id"] == "verified"
    assert report["samples"][0]["gold"] is True

    from server.call_summary import retranscribe_call

    try:
        retranscribe_call("verified")
    except RuntimeError as exc:
        assert "תקן זהב" in str(exc)
    else:
        raise AssertionError("gold call was retranscribed")
