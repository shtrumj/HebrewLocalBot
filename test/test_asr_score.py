import struct
import wave
from pathlib import Path

from server.asr_score import is_significant_correction, measure_active_model, text_match_score


def test_match_score_rewards_the_gold_text():
    assert text_match_score("טרוט שלום", "טרוט שלום") == 100
    weak = text_match_score("יאללה טלי מפגע", "טלי מסגם")
    assert weak < 88
    assert is_significant_correction("יאללה טלי מפגע מי זו", "טלי מסגם מי זו")
    assert not is_significant_correction("טרוט שלום", "טרוט שלום")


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
        "server.asr_train.inference.transcribe_with_active_model",
        lambda *_args, **_kwargs: {"text": "טלי מסגם מי זו"},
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
