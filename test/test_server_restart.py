"""Idle gate for the admin server restart. These tests never signal the live server."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

import server.server_restart as restart


@pytest.fixture(autouse=True)
def _reset_restart_state():
    restart._pending = False
    restart._pcm_sizes.clear()
    restart._scan_running = False
    restart._last_growing = False
    restart._last_scan_at = 0.0
    yield
    restart._pending = False
    restart._pcm_sizes.clear()
    restart._scan_running = False
    restart._last_growing = False
    restart._last_scan_at = 0.0


def _quiet(monkeypatch):
    monkeypatch.setattr(restart, "live_call_busy", lambda: False)
    monkeypatch.setattr(restart, "growing_mixed_pcm", lambda **_kwargs: False)
    monkeypatch.setattr(restart, "file_asr_busy", lambda: False)
    monkeypatch.setattr(restart, "training_is_busy", lambda: False)
    monkeypatch.setattr(restart, "score_is_busy", lambda: False)


class _FakeProc:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.terminated = False
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout=None):
        return 0


def test_live_call_rejects_without_spawn(monkeypatch):
    _quiet(monkeypatch)
    monkeypatch.setattr(restart, "live_call_busy", lambda: True)
    spawned: list[int] = []
    monkeypatch.setattr(restart, "spawn_replacement", lambda: spawned.append(1))
    with pytest.raises(restart.RestartRejected, match="שיחה חיה"):
        restart.begin_restart()
    assert spawned == []


def test_training_rejects_without_spawn(monkeypatch):
    _quiet(monkeypatch)
    monkeypatch.setattr(restart, "training_is_busy", lambda: True)
    spawned: list[int] = []
    monkeypatch.setattr(restart, "spawn_replacement", lambda: spawned.append(1))
    with pytest.raises(restart.RestartRejected, match="אימון רץ"):
        restart.begin_restart()
    assert spawned == []


def test_score_run_rejects(monkeypatch):
    _quiet(monkeypatch)
    monkeypatch.setattr(restart, "score_is_busy", lambda: True)
    status = restart.restart_status()
    assert status["allowed"] is False
    assert status["reason"] == "מדידה רצה"


def test_growing_mixed_pcm_rejects(tmp_path: Path, monkeypatch):
    call = tmp_path / "1797410947.40034"
    call.mkdir()
    pcm = call / "mixed.pcm"
    pcm.write_bytes(b"\x01\x02" * 80)
    monkeypatch.setattr(restart, "live_call_busy", lambda: False)
    monkeypatch.setattr(restart, "file_asr_busy", lambda: False)
    monkeypatch.setattr(restart, "training_is_busy", lambda: False)
    monkeypatch.setattr(restart, "score_is_busy", lambda: False)
    monkeypatch.setattr(restart, "restart_pcm_roots", lambda: [tmp_path])
    status = restart.restart_status()
    assert status["allowed"] is False
    assert status["reason"] == "שיחה חיה"


def test_nested_volume_pcm_counts_as_live(tmp_path: Path):
    pcm = tmp_path / "bucket" / "1797" / "mixed.pcm"
    pcm.parent.mkdir(parents=True)
    pcm.write_bytes(b"\x00\x01" * 40)
    assert restart.growing_mixed_pcm(roots=[tmp_path], memory={}) is True


def test_settled_pcm_stays_idle(tmp_path: Path, monkeypatch):
    call = tmp_path / "done"
    call.mkdir()
    pcm = call / "mixed.pcm"
    pcm.write_bytes(b"\x01\x02" * 80)
    old = time.time() - 60
    os.utime(pcm, (old, old))
    monkeypatch.setattr(restart, "live_call_busy", lambda: False)
    monkeypatch.setattr(restart, "file_asr_busy", lambda: False)
    monkeypatch.setattr(restart, "training_is_busy", lambda: False)
    monkeypatch.setattr(restart, "score_is_busy", lambda: False)
    monkeypatch.setattr(restart, "restart_pcm_roots", lambda: [tmp_path])
    status = restart.restart_status()
    assert status["allowed"] is True
    assert status["reason"] == ""


def test_size_growth_blocks_even_with_old_mtime(tmp_path: Path):
    call = tmp_path / "call"
    call.mkdir()
    pcm = call / "mixed.pcm"
    pcm.write_bytes(b"\x00" * 40)
    old = time.time() - 60
    os.utime(pcm, (old, old))
    memory = {str(pcm): 10}
    assert (
        restart.growing_mixed_pcm(roots=[tmp_path], memory=memory, now=time.time())
        is True
    )


def test_idle_accepts_without_killing_process(monkeypatch):
    _quiet(monkeypatch)
    proc = _FakeProc()
    monkeypatch.setattr(restart, "spawn_replacement", lambda: proc)
    killed: list[tuple] = []
    monkeypatch.setattr(restart.os, "kill", lambda *args, **kwargs: killed.append(args))
    accepted = restart.begin_restart()
    assert accepted is proc
    assert proc.terminated is False
    assert killed == []
    assert restart.restart_status()["allowed"] is True


def test_commit_stops_child_when_call_appears(monkeypatch):
    _quiet(monkeypatch)
    monkeypatch.setattr(restart, "live_call_busy", lambda: True)
    proc = _FakeProc()
    killed: list[tuple] = []
    monkeypatch.setattr(restart.os, "kill", lambda *args, **kwargs: killed.append(args))
    restart._pending = True
    assert restart.commit_restart_exit(proc, pause_s=0) is False
    assert proc.terminated is True
    assert killed == []
    assert restart._pending is False


def test_restart_status_does_not_wait_for_a_stuck_pcm_scan(monkeypatch):
    _quiet(monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def stuck_scan(**_kwargs):
        started.set()
        release.wait(2)
        return False

    monkeypatch.setattr(restart, "growing_mixed_pcm", stuck_scan)
    monkeypatch.setattr(restart, "SCAN_WAIT_S", 0.05)
    t0 = time.monotonic()
    status = restart.restart_status()
    elapsed = time.monotonic() - t0
    release.set()
    assert started.wait(1)
    deadline = time.monotonic() + 1
    while restart._scan_running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert elapsed < 0.5
    assert status["allowed"] is False
    assert status["reason"] == "שיחה חיה"


def test_retranscribe_blocks(monkeypatch):
    monkeypatch.setattr(restart, "live_call_busy", lambda: False)
    monkeypatch.setattr(restart, "growing_mixed_pcm", lambda **_kwargs: False)
    monkeypatch.setattr(restart, "training_is_busy", lambda: False)
    monkeypatch.setattr(restart, "score_is_busy", lambda: False)
    from server.call_summary import set_retranscribe_progress

    set_retranscribe_progress("restart-test", percent=4, message="בודק", status="running")
    try:
        status = restart.restart_status()
        assert status["allowed"] is False
        assert "פענוח רץ" in status["reason"]
    finally:
        set_retranscribe_progress(
            "restart-test", percent=100, message="", status="done"
        )


def test_restart_routes_require_admin():
    from server.app import _auth_needs_admin

    assert _auth_needs_admin("/api/admin/server/restart", "GET") is True
    assert _auth_needs_admin("/api/admin/server/restart", "POST") is True
    assert _auth_needs_admin("/api/admin/corrections", "GET") is False


def test_post_live_call_returns_409(monkeypatch):
    _quiet(monkeypatch)
    monkeypatch.setattr(restart, "live_call_busy", lambda: True)
    spawned: list[int] = []
    monkeypatch.setattr(restart, "spawn_replacement", lambda: spawned.append(1))
    killed: list[tuple] = []
    monkeypatch.setattr(restart.os, "kill", lambda *args, **kwargs: killed.append(args))
    from server.app import admin_server_restart

    with pytest.raises(HTTPException) as exc:
        asyncio.run(admin_server_restart())
    assert exc.value.status_code == 409
    assert exc.value.detail == "שיחה חיה"
    assert spawned == []
    assert killed == []


def test_post_idle_accepts_without_exit(monkeypatch):
    _quiet(monkeypatch)
    proc = _FakeProc(pid=77)
    monkeypatch.setattr(restart, "spawn_replacement", lambda: proc)
    killed: list[tuple] = []
    monkeypatch.setattr(restart.os, "kill", lambda *args, **kwargs: killed.append(args))
    monkeypatch.setattr(restart, "commit_restart_exit", lambda *_args, **_kwargs: False)
    from server.app import admin_server_restart

    result = asyncio.run(admin_server_restart())
    assert result["ok"] is True
    assert result["restarting"] is True
    assert proc.terminated is False
    assert killed == []


def test_main_refuses_to_start_when_port_is_busy(monkeypatch):
    from server.app import main

    monkeypatch.delenv("HLB_RESTART_WAIT", raising=False)
    monkeypatch.setattr(
        "server.app.load_credentials",
        lambda: {"host": "127.0.0.1", "port": 8000},
    )
    monkeypatch.setattr("server.server_restart.port_is_open", lambda _host, _port: True)
    started: list[bool] = []
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: started.append(True))

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    assert started == []


def test_wait_for_port_does_not_bind(monkeypatch):
    probes = {"n": 0}

    def still_open(_host: str, _port: int) -> bool:
        probes["n"] += 1
        return True

    assert (
        restart.wait_for_listen_port(
            "0.0.0.0",
            8000,
            timeout_s=0.05,
            probe=still_open,
            pause_s=0.01,
        )
        is False
    )
    assert probes["n"] >= 1

    assert (
        restart.wait_for_listen_port(
            "127.0.0.1",
            8000,
            timeout_s=0.2,
            probe=lambda _host, _port: False,
            pause_s=0,
        )
        is True
    )
