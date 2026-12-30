import json

import pytest

from server import asr_review, asr_score
from server.asr_train import inference
from server.asr_train.quality import clip_digest, extra_edge_words, hard_hits
from server.config import MODEL
from server.corrections import export_training_rows
from server.db import connect
from test_asr_review import _db
from test_asr_train_pipeline import _gold_db


def _run(root, name, clips, means=(0.9, 0.6, 0.5), validation=()):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "clip_report.json").write_text(json.dumps({"clips": clips}, ensure_ascii=False))
    (folder / "train_meta.json").write_text(json.dumps({
        "passes": [{"train_loss": m} for m in means], "validation_calls": list(validation),
    }))
    return str(folder)


def _add(db, cid, call, text="שלום עולם"):
    with connect(db) as conn:
        conn.execute(
            "INSERT INTO asr_corrections(id, call_id, speaker, t0, t1, before_text, after_text,"
            " clip_path, status, adapter_id, created_at) VALUES (?,?,'caller',0,1,'אחר',?,'c.wav','approved','','now')",
            (cid, call, text),
        )


def test_trained_call_cannot_become_gold(tmp_path, monkeypatch):
    _gold_db(tmp_path, monkeypatch)
    run = _run(tmp_path / "runs", "r1", [{"id": "x", "call_id": "seen"}], validation=["val"])
    monkeypatch.setattr(inference, "active_adapter_path", lambda: run)
    for call in ("seen", "val"):
        with pytest.raises(asr_score.GoldCallBlocked):
            asr_score.set_gold_call(call, True)
    assert asr_score.call_correction_benchmark("seen")["gold_blocked"]
    assert "fresh" in asr_score.set_gold_call("fresh", True)
    asr_score.save_gold_calls(["gold", "seen"])
    assert asr_score.set_gold_call("seen", False) == ["gold"]


def test_measurement_skips_calls_either_model_trained_on(tmp_path, monkeypatch):
    db = _gold_db(tmp_path, monkeypatch)
    _add(db, "l1", "leak1")
    _add(db, "l2", "leak2")
    asr_score.save_gold_calls(["gold", "leak1", "leak2"])
    old = _run(tmp_path / "runs", "old", [{"id": "x", "call_id": "leak1"}])
    new = _run(tmp_path / "runs", "new", [{"id": "y", "call_id": "leak2"}])
    state = {"active": old}
    monkeypatch.setattr(inference, "active_adapter_path", lambda: state["active"])
    monkeypatch.setattr(inference, "set_active_adapter", lambda p: state.update(active=p))
    monkeypatch.setattr(inference, "EvalDecoder", lambda a="": lambda _: "שלום עולם" if a == new else "שלום")

    report = asr_score.measure_active_model(path=db)
    assert report["measured"] == 2 and report["excluded_calls"] == ["leak1"]

    decision = asr_score.evaluate_candidate(new, path=db, activate=False)
    assert decision["measured"] == 1 and decision["excluded_calls"] == ["leak1", "leak2"]
    assert not decision["activated"] and state["active"] == old
    assert asr_score.evaluate_candidate(new, path=db)["activated"]

    asr_score.save_gold_calls(["leak2"])
    report = asr_score.measure_active_model(path=db)
    assert report["measured"] == 0 and "שיחות חדשות" in report["message"]


def test_gain_must_clear_noise():
    old = [80.0] * 100
    assert asr_score.judge_gain([80.3] * 100, old)["verdict"] == "within_noise"
    noisy = [80.0 + (21 if i % 2 else -19) for i in range(20)]
    assert asr_score.judge_gain(noisy, [80.0] * 20)["verdict"] == "within_noise"
    assert asr_score.judge_gain([82.0] * 100, old)["verdict"] == "better"
    assert asr_score.judge_gain([79.0] * 100, old)["verdict"] == "not_better"


def test_detection_rules():
    assert hard_hits([2.0, 1.4, 1.35], [0.9, 0.6, 0.5]) == [1.4, 1.35]
    assert hard_hits([2.0, 1.4, 1.0], [0.9, 0.6, 0.5]) == []
    assert extra_edge_words("הלו. רומן מה שלומך? בסדר מה נשמע?", "הלו.")["words"] == 6
    assert extra_edge_words("אני רוצה לבדוק את המחשב שלי", "אני רוצה לבדוק את המחשב") is None
    assert extra_edge_words("טרוט שלום", "תודה רבה") is None
    assert extra_edge_words("המספר הוא מאה עשרים ושלוש ארבע", "המספר הוא 1234") is None


def test_held_call_waits_for_review(tmp_path, monkeypatch):
    db = _gold_db(tmp_path, monkeypatch)
    _add(db, "h1", "held")
    monkeypatch.setattr(asr_review, "REVIEW_PATH", tmp_path / "review.json")
    asr_score.save_held_calls(["held"])
    assert export_training_rows(path=db) == []
    queue = asr_review.build_review_queue(path=db, score={}, progress_path=tmp_path / "p.json")
    assert "held" in next(c for c in queue["clips"] if c["id"] == "h1")["kinds"]
    asr_review.save_review_decision("h1", "checked")
    assert [r["id"] for r in export_training_rows(path=db)] == ["h1"]


def test_queue_reads_report_and_moves_past_checked(tmp_path, monkeypatch):
    db = _db(tmp_path)
    monkeypatch.setattr("server.corrections.ROOT", tmp_path)
    (tmp_path / "c.wav").write_bytes(b"audio")
    text = "אני לא יודעת אם אולי זה קשור לזה. ועכשיו"
    _run(tmp_path / "asr_adapters", "20260101", [
        {"id": "hard", "call_id": "train", "sentence": text, "losses": [2, 1.5, 1.4]},
        {"id": "fine", "call_id": "train4", "sentence": "טקסט ישן", "losses": [3, 3, 3]},
    ])
    words = [{"text": w} for w in "אני לא יודעת".split()]
    (tmp_path / "asr_align_cache.json").write_text(json.dumps({f"{MODEL}|{clip_digest(tmp_path / 'c.wav')}": words}))
    kwargs = dict(path=db, score={}, progress_path=tmp_path / "p.json", state_path=tmp_path / "s.json", gold_calls=["gold"])
    clips = asr_review.build_review_queue(**kwargs)["clips"]
    assert clips[0]["id"] == "hard" and clips[0]["kinds"] == ["training", "mismatch"]
    assert clips[0]["model_text"] == "אני לא יודעת"
    assert "fine" not in [c["id"] for c in clips]
    assert asr_review.build_review_queue(**kwargs, limit=1)["remaining"] == 0
    for status in ("skipped", "checked"):
        asr_review.save_review_decision("hard", status, path=tmp_path / "s.json")
        assert asr_review.build_review_queue(**kwargs, limit=1)["clips"][0]["id"] == "long"


def test_training_run_records_mismatches(tmp_path, monkeypatch):
    import sys
    import types
    import wave

    import numpy as np

    from server.asr_train import loop, progress, quality, train

    clip = tmp_path / "a.wav"
    with wave.open(str(clip), "wb") as h:
        h.setnchannels(1); h.setsampwidth(2); h.setframerate(16000)
        h.writeframes((3000 * np.sin(np.arange(16000 * 5) / 10)).astype("<i2").tobytes())
    rows = [{"id": str(i), "call_id": "c", "audio": str(clip), "sentence": "הלו רומן מה שלומך היום בבוקר"} for i in range(6)]
    fake = types.SimpleNamespace(from_pretrained=lambda m: (None, None), get_peft_model=lambda m, **k: m)
    monkeypatch.setitem(sys.modules, "mlx_tune", types.SimpleNamespace(FastSTTModel=fake))
    backend = types.SimpleNamespace(tokenizer=None, accumulate=lambda s: 1.0, update=lambda *a: None,
                                    eval_loss=lambda s: 1.0, snapshot=lambda: 0, restore=lambda w: None)
    monkeypatch.setattr(loop, "MlxBackend", lambda *a, **k: backend)
    monkeypatch.setattr(quality, "ALIGN_CACHE_PATH", tmp_path / "align.json")
    monkeypatch.setattr(quality, "QUALITY_PATH", tmp_path / "quality.json")
    monkeypatch.setattr(progress, "note_train_message", lambda *a, **k: None)
    monkeypatch.setattr(progress, "note_train_step", lambda *a, **k: None)
    monkeypatch.setattr(train, "update_train_job", lambda *a, **k: None)
    monkeypatch.setattr(train, "ADAPTERS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(train, "_heard_words", lambda p: [{"text": "הלו", "t0": 0, "t1": 0.5}])
    monkeypatch.setattr(train, "_adapter_weights_present", lambda p: True)
    monkeypatch.setattr(asr_review, "REVIEW_PATH", tmp_path / "review.json")
    asr_review.save_review_decision("0", "checked")

    out = train._run_lora(rows, job_id="j", passes=1)
    noted = json.loads((tmp_path / "quality.json").read_text())["clips"]
    assert [n["id"] for n in noted if n.get("kind") == "mismatch"] == ["1", "2", "3", "4", "5"]
    assert train.latest_run_summary(str(out))["flagged"] == 5
    assert json.loads((out / "clip_report.json").read_text())["clips"][0]["heard"] == "הלו"
    assert inference.trained_calls(out) == {"c"}
