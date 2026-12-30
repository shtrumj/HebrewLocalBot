import json
from pathlib import Path

from server.asr_review import build_review_queue, hard_training_clips, save_review_decision
from server.corrections import ensure_corrections_table
from server.db import connect


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "review.db"
    ensure_corrections_table(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES
              ('gold-bad', 'gold', 'caller', 0, 2, 'סבה.', 'סבבה.', 'a.wav', 'approved', '', '1'),
              ('gold-good', 'gold', 'caller', 3, 5, 'לא', 'כן', 'b.wav', 'approved', '', '2'),
              ('hard', 'train', 'caller', 0, 8, 'לפני', 'אני לא יודעת אם אולי זה קשור לזה. ועכשיו', 'c.wav', 'approved', '', '3'),
              ('long', 'train2', 'caller', 0, 90, 'ארוך', 'משפט ארוך מאוד', 'd.wav', 'approved', '', '4'),
              ('short', 'train3', 'caller', 1, 1.4, 'של פעם.', 'פרט', 'e.wav', 'approved', '', '5'),
              ('fine', 'train4', 'caller', 0, 6, 'שלום', 'שלום לכולם', 'f.wav', 'approved', '', '6')
            """
        )
    return db


def test_wizard_picks_relevant_clips_in_order(tmp_path: Path):
    db = _db(tmp_path)
    progress = tmp_path / "progress.json"
    progress.write_text(
        json.dumps(
            {
                "log": [
                    "קליפים שחזרו עם loss גבוה ביותר מפעם אחת. כדאי לבדוק שהשמע תואם למשפט:",
                    "train · 3 פעמים · loss 3.06 · «אני לא יודעת אם אולי זה קשור לזה. ו…»",
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    score = {
        "model_score": 90,
        "samples": [
            {"id": "gold-bad", "model_score": 25, "gain": -50, "model_text": "תודה."},
            {"id": "gold-good", "model_score": 100, "gain": 100, "model_text": "כן."},
        ],
    }
    state = tmp_path / "state.json"
    queue = build_review_queue(
        path=db,
        score=score,
        progress_path=progress,
        state_path=state,
        gold_calls=["gold"],
    )
    ids = [clip["id"] for clip in queue["clips"]]
    assert ids == ["gold-bad", "hard", "long", "short"]
    assert queue["clips"][0]["model_text"] == "תודה."
    assert "gold" in queue["clips"][0]["kinds"]
    assert "training" in queue["clips"][1]["kinds"]

    save_review_decision("gold-bad", "checked", path=state)
    save_review_decision("hard", "skipped", path=state)
    queue = build_review_queue(
        path=db,
        score=score,
        progress_path=progress,
        state_path=state,
        gold_calls=["gold"],
    )
    assert queue["checked"] == 1
    assert queue["skipped"] == 1
    assert queue["pending"] == 2
    assert len(hard_training_clips(progress)) == 1


def test_wizard_offers_full_model_text(tmp_path: Path, monkeypatch):
    from server import asr_score

    db = _db(tmp_path)
    monkeypatch.setattr(asr_score, "SCORE_PATH", tmp_path / "score.json")
    full = ("שלום עולם " * 15).strip()
    (tmp_path / "asr_decodes").mkdir()
    (tmp_path / "asr_decodes" / "run1.json").write_text(
        json.dumps({"gold-bad:abc": full}, ensure_ascii=False), encoding="utf-8"
    )
    cut = asr_score._snip(full)
    score = {
        "adapter": "/x/run1",
        "samples": [
            {"id": "gold-bad", "model_score": 25, "gain": 0, "model_text": cut},
            {"id": "gold-good", "model_score": 30, "gain": 0, "model_text": cut},
        ],
    }
    queue = build_review_queue(
        path=db,
        score=score,
        progress_path=tmp_path / "progress.json",
        state_path=tmp_path / "state.json",
        gold_calls=["gold"],
    )
    clips = {clip["id"]: clip for clip in queue["clips"]}
    assert clips["gold-bad"]["model_text"] == full
    assert clips["gold-bad"]["model_text_cut"] is False
    assert clips["gold-good"]["model_text"] == cut
    assert clips["gold-good"]["model_text_cut"] is True
