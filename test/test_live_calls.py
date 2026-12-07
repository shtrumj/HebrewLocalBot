from __future__ import annotations

import asyncio

from server.live_calls import (
    LiveCallHub,
    LiveCallState,
    is_monitorable_channel,
    upsample_8k_to_16k,
)


def test_upsample_doubles_samples():
    # 4 samples @ 8k → 8 samples @ 16k
    pcm8 = (b"\x00\x10" * 4)
    out = upsample_8k_to_16k(pcm8)
    assert len(out) == 16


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
