import json
import wave
from pathlib import Path

import numpy as np
import pytest

from server.asr_train import loop
from server.asr_train.quality import AlignCache, assess_clip


def tone(seconds, amp=0.1):
    t = np.arange(int(16000 * seconds)) / 16000
    return (amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


def test_trim_keeps_side_with_unmatched_gold_word():
    from server.corrections import trim_window_to_gold

    heard = [
        {"text": "ליזבת", "t0": 0.0, "t1": 0.8},
        {"text": "היי", "t0": 1.0, "t1": 1.3},
        {"text": "מה", "t0": 1.4, "t1": 1.7},
        {"text": "שלומך", "t0": 1.8, "t1": 2.4},
        {"text": "מיותר", "t0": 3.0, "t1": 3.6},
    ]
    assert trim_window_to_gold("אליזבת היי מה שלומך", heard[:4], 2.6) is None
    t0, t1 = trim_window_to_gold("אליזבת היי מה שלומך", heard, 4.0)
    assert t0 == 0.0 and t1 < 3.0


def test_quality_filter():
    assert assess_clip(tone(3), "שלום מה נשמע היום בבוקר")["action"] == "keep"
    assert assess_clip(tone(3, 0.0001), "שלום")["action"] == "drop"
    assert assess_clip(tone(0.3), "כן")["action"] == "drop"
    assert assess_clip(tone(0.6), "עשית לי בלאגן פה עם הטלפון ברוך")["action"] == "drop"
    assert assess_clip(tone(3, 0.0), "", silence=True)["action"] == "keep"
    assert assess_clip(tone(10), "בסדר")["action"] == "flag"
    assert assess_clip(tone(10), "בסדר", approved=True)["action"] == "keep"


def test_align_cache(tmp_path):
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"one")
    calls = []

    def decode(_):
        calls.append(1)
        return [{"text": "כן", "t0": 0, "t1": 1}]

    cache = AlignCache(tmp_path / "c.json", "m")
    cache.heard(clip, decode)
    cache.save()
    AlignCache(tmp_path / "c.json", "m").heard(clip, decode)
    assert len(calls) == 1
    AlignCache(tmp_path / "c.json", "other").heard(clip, decode)
    assert len(calls) == 2


class Tok:
    sot_sequence_including_notimestamps = (1, 2, 3, 4)
    eot = 9

    def encode(self, text):
        assert text.startswith(" ")
        return [5, 6]


def test_labels():
    assert loop.build_labels(Tok(), "שלום") == ([1, 2, 3, 4, 5, 6], [-100, -100, -100, 5, 6, 9])
    assert loop.build_labels(Tok(), "") == ([1, 2, 3, 4], [-100, -100, -100, 9])


def test_shuffle_schedule_split():
    a, b = loop.pass_order(50, 0), loop.pass_order(50, 1)
    assert a == loop.pass_order(50, 0) and a != b and sorted(a) == list(range(50))
    assert loop.learning_rate_at(9, 100, 1.0) == 1.0
    assert loop.learning_rate_at(0, 100, 1.0) < 0.2
    assert loop.learning_rate_at(99, 100, 1.0) < 0.01
    samples = [{"call_id": str(i % 20), "id": str(i)} for i in range(200)]
    train, val = loop.split_validation(samples)
    assert 15 <= len(val) <= 24 and len(train) + len(val) == 200
    assert not {s["call_id"] for s in train} & {s["call_id"] for s in val}


class Fake:
    def __init__(self, vals, loss=1.0):
        self.vals, self.loss, self.n, self.w = iter(vals), loss, 0, 0

    def accumulate(self, _):
        return self.loss

    def update(self, count, lr):
        self.w += 1

    def eval_loss(self, _):
        return next(self.vals)

    def snapshot(self):
        return self.w

    def restore(self, w):
        self.w = w


def test_best_pass_restored():
    fake = Fake([3, 2, 1, 1.5])
    out = loop.run_passes(fake, [{}] * 5, [{}], passes=3, accum=4, peak_lr=1e-5)
    assert out["best_pass"] == 2 and fake.w == 4 and out["steps"] == 6
    assert out["clip_losses"][0] == [1.0, 1.0, 1.0]
    with pytest.raises(RuntimeError):
        loop.run_passes(Fake([], float("nan")), [{}], [], passes=1, accum=4, peak_lr=1e-5)


def test_hard_clips_match_review_format(tmp_path):
    from server.asr_review import hard_training_clips
    from server.asr_train.train import hard_clip_lines

    samples = [{"id": "a", "call_id": "c1", "sentence": "קשה"}, {"id": "b", "call_id": "c2", "sentence": "קל"}]
    lines = hard_clip_lines(samples, [[3, 3, 3], [0.5, 0.5, 0.5]], [1, 1, 1])
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"log": lines}))
    assert [h["call_id"] for h in hard_training_clips(path)] == ["c1"]


def test_decode_format(tmp_path):
    from server.asr_train.inference import decode_options

    assert decode_options(tmp_path) == {}
    (tmp_path / "train_meta.json").write_text('{"decode_format": "notimestamps"}')
    assert decode_options(tmp_path) == {"return_timestamps": False}


def _gold_db(tmp_path, monkeypatch):
    from server import asr_score
    from server.corrections import ensure_corrections_table
    from server.db import connect

    with wave.open(str(tmp_path / "c.wav"), "wb") as h:
        h.setnchannels(1)
        h.setsampwidth(2)
        h.setframerate(16000)
        h.writeframes(b"\0\0" * 16000)
    db = tmp_path / "t.db"
    monkeypatch.setattr("server.db.DB_PATH", db)
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    for name in ("SCORE_PATH", "EVAL_PATH", "GOLD_PATH"):
        monkeypatch.setattr(asr_score, name, tmp_path / f"{name}.json")
    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            "INSERT INTO asr_corrections(id, call_id, speaker, t0, t1, before_text, after_text,"
            " clip_path, status, adapter_id, created_at) VALUES"
            " ('g','gold','caller',0,1,'אחר','שלום עולם','c.wav','approved','','now')"
        )
    asr_score.set_gold_call("gold", True)
    return db


def test_candidate_gate(tmp_path, monkeypatch):
    from server import asr_score

    db = _gold_db(tmp_path, monkeypatch)
    state = {"active": ""}
    texts = {"": "שלום", "good": "שלום עולמ", "bad": "לא", "best": "שלום עולם"}
    calls = []

    def decoder(adapter=""):
        def run(_):
            calls.append(adapter)
            return texts[adapter]
        return run

    monkeypatch.setattr("server.asr_train.inference.EvalDecoder", decoder)
    monkeypatch.setattr("server.asr_train.inference.active_adapter_path", lambda: state["active"])
    monkeypatch.setattr("server.asr_train.inference.set_active_adapter", lambda p: state.update(active=p))

    assert asr_score.evaluate_candidate("good", path=db)["activated"]
    assert not asr_score.evaluate_candidate("bad", path=db)["activated"]
    assert state["active"] == "good" and asr_score.load_score_report()["adapter"] == "good"
    assert "error" in asr_score.evaluate_candidate("broken", path=db)
    assert state["active"] == "good"
    assert asr_score.evaluate_candidate("best", path=db)["activated"]
    report = asr_score.load_score_report()
    assert report["baseline"] == "base_model" and report["wer"] == 0 and report["base_wer"] == 50
    assert report["comparison"]["adapter"] == "good" and report["historical_score"] < 50
    assert calls.count("") == 1
    assert asr_score.measure_active_model(path=db)["comparison"]["adapter"] == "good"


def test_review_shows_screened(tmp_path):
    from server.asr_review import build_review_queue
    from test_asr_review import _db

    db = _db(tmp_path)
    (tmp_path / "asr_train_quality.json").write_text(
        json.dumps({"clips": [{"id": "fine-0", "action": "drop", "reason": "שקט."}]})
    )
    queue = build_review_queue(path=db, score={}, progress_path=tmp_path / "p.json",
                               state_path=tmp_path / "s.json", gold_calls=["gold"])
    item = next(c for c in queue["clips"] if c["id"] == "fine")
    assert "quality" in item["kinds"]
