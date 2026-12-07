from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTUP = ROOT / "startup.sh"


def test_startup_script_exists_and_executable():
    assert STARTUP.exists()
    mode = STARTUP.stat().st_mode
    assert mode & stat.S_IXUSR


def test_startup_script_mentions_prereqs_and_asterisk():
    text = STARTUP.read_text(encoding="utf-8")
    assert "graphify" in text
    assert ".env" in text
    assert "15.21.17.199" in text
    assert "BlueTTS" in text
    assert "ASTERISK" in text
    assert "python -m server.app" in text


def test_env_example_has_pbx_defaults():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ASTERISK_HOST=15.21.17.199" in example
    assert "ASTERISK_AMI_PORT=5038" in example
    assert "GRAPHIFY_INSTALL=1" in example


def test_startup_help():
    env = os.environ.copy()
    result = subprocess.run(
        ["bash", str(STARTUP), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert result.returncode == 0
    assert "Usage" in result.stdout
