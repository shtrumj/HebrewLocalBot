from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from server.live_calls import (
    LiveCallHub,
    LiveCallState,
    is_monitorable_channel,
    upsample_8k_to_16k,
)
from server.voice_catalog import catalog_dir, repair_truncated_mix


def test_upsample_doubles_samples():
    # 4 samples @ 8k → 8 samples @ 16k
    pcm8 = (b"\x00\x10" * 4)
    out = upsample_8k_to_16k(pcm8)
    assert len(out) == 16


def test_repair_truncated_mix_rebuilds_full_length(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)
    call_id = "call-cut"
    base = catalog_dir(call_id)
    rate = 16_000
    caller = np.full(rate * 4, 1000, dtype="<i2")
    agent = np.full(rate * 4, 500, dtype="<i2")
    short = np.full(rate, 1000, dtype="<i2")
    (base / "caller.pcm").write_bytes(caller.tobytes())
    (base / "agent.pcm").write_bytes(agent.tobytes())
    (base / "mixed.pcm").write_bytes(short.tobytes())
    assert repair_truncated_mix(call_id) is True
    mixed = np.frombuffer((base / "mixed.pcm").read_bytes(), dtype="<i2")
    assert mixed.size == caller.size
    assert (base / "mixed.wav").exists()


def test_is_monitorable_channel():
    assert is_monitorable_channel("SIP/100-0000001")
    assert is_monitorable_channel("DAHDI/1-1")
    assert not is_monitorable_channel("Local/100@from-internal-0001;1")
    assert not is_monitorable_channel("")


def test_live_hub_snapshot_and_transcript():
    async def _run() -> None:
        hub = LiveCallHub()
        call = LiveCallState(
            call_id="abc",
            channel="SIP/100-1",
            uniqueid="123.456",
            remote_file="/tmp/live.sln",
        )
        await hub.upsert_call(call)
        assert len(hub.list_calls()) == 1
        await hub.update_transcript("abc", text="שלום", is_final=False)
        assert hub.calls["abc"].partial_text == "שלום"
        await hub.update_transcript("abc", text="שלום עולם", is_final=True)
        assert hub.calls["abc"].final_text == "שלום עולם"
        ended = await hub.end_call("abc")
        assert ended is not None
        assert ended.status == "ended"

    asyncio.run(_run())
