from __future__ import annotations

import os
from pathlib import Path

from server.config import load_asterisk_config, load_credentials, load_dotenv, share_url


def test_load_dotenv_sets_defaults(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ASTERISK_HOST=15.21.17.199\nASTERISK_ENABLED=1\nHOST=0.0.0.0\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ASTERISK_HOST", raising=False)
    monkeypatch.delenv("ASTERISK_ENABLED", raising=False)
    monkeypatch.delenv("HOST", raising=False)

    loaded = load_dotenv(env_file)
    assert loaded["ASTERISK_HOST"] == "15.21.17.199"
    assert os.environ["ASTERISK_HOST"] == "15.21.17.199"
    assert os.environ["HOST"] == "0.0.0.0"


def test_load_asterisk_config_pbx_defaults(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("ASTERISK_ENABLED", "1")
    monkeypatch.setenv("ASTERISK_HOST", "15.21.17.199")
    monkeypatch.setenv("ASTERISK_AMI_PORT", "5038")
    monkeypatch.setenv("ASTERISK_AMI_USER", "hebrewbot")
    monkeypatch.setenv("ASTERISK_RECORDINGS_LOCAL_DIR", str(tmp_path / "recs"))

    cfg = load_asterisk_config()
    assert cfg["enabled"] is True
    assert cfg["host"] == "15.21.17.199"
    assert cfg["ami_port"] == 5038
    assert cfg["ami_user"] == "hebrewbot"
    assert cfg["recordings_local_dir"] == tmp_path / "recs"
    assert "Hangup" in cfg["listen_events"]


def test_load_credentials_env_overrides(tmp_path: Path, monkeypatch):
    creds = tmp_path / "credentials.json"
    creds.write_text(
        '{"host":"127.0.0.1","port":8000,"language":"he","model":"x"}',
        encoding="utf-8",
    )
    monkeypatch.setenv("HOST", "10.0.0.2")
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("LANGUAGE", "en")
    monkeypatch.delenv("WHISPER_MODEL", raising=False)

    data = load_credentials(creds)
    assert data["host"] == "10.0.0.2"
    assert data["port"] == 9001
    assert data["language"] == "en"
    assert data["model"] == "x"


def test_share_url_uses_the_network_address(monkeypatch):
    monkeypatch.setenv("PUBLIC_BASE_URL", "http://15.19.16.101:8000/")
    assert share_url("a18c0213484fe2a3d361d3d0eaf20d47") == (
        "http://15.19.16.101:8000/calls/a18c0213484fe2a3d361d3d0eaf20d47"
    )
    assert share_url("") == ""
