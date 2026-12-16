from pathlib import Path

from server.call_intake import accept_new_calls, set_accept_new_calls
from server.db import ensure_db


def test_intake_defaults_to_accepting_and_persists_a_pause(tmp_path: Path):
    db = tmp_path / "intake.db"
    ensure_db(db)
    assert accept_new_calls(path=db) is True
    assert set_accept_new_calls(False, path=db) is False
    assert accept_new_calls(path=db) is False
    assert set_accept_new_calls(True, path=db) is True
