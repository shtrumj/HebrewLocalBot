from pathlib import Path

from server import history


def test_save_and_list_turns(tmp_path: Path, monkeypatch):
    path = tmp_path / "conversations.jsonl"
    monkeypatch.setattr(history, "HISTORY_PATH", path)

    saved = history.save_turn(
        {
            "question": "מה השעה?",
            "answer": "אני לא יודע את השעה המדויקת.",
            "language": "he",
            "provider": "fallback",
        }
    )
    assert saved["id"]
    assert path.exists()

    updated = history.update_turn(
        saved["id"],
        {"tts_voice": "Carmit", "tts_lang": "he-IL", "tts_spoken": True},
    )
    assert updated is not None
    assert updated["tts_voice"] == "Carmit"

    items = history.list_turns(limit=10)
    assert len(items) == 1
    assert items[0]["question"] == "מה השעה?"
    assert items[0]["tts_spoken"] is True
