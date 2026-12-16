"""Whether LineNote accepts newly answered PBX calls."""

from __future__ import annotations

from pathlib import Path

from server.settings_store import get_setting, update_settings

SETTING = "accept_new_calls"


def accept_new_calls(path: Path | None = None) -> bool:
    return get_setting(SETTING, "1", path=path) != "0"


def set_accept_new_calls(enabled: bool, path: Path | None = None) -> bool:
    update_settings({SETTING: "1" if enabled else "0"}, path=path)
    return accept_new_calls(path=path)


def intake_status(path: Path | None = None) -> dict[str, bool]:
    return {"accept_new_calls": accept_new_calls(path=path)}
