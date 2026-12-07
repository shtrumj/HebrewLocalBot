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


def test_delayed_copy_is_one_signal_and_bridge_partner_is_the_other(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)
    from server.voice_catalog import (
        assign_speakers_by_energy,
        bridge_partner,
        catalog_dir,
        group_words_into_turns,
        save_manifest,
        signals_match,
        write_wav_pcm16,
    )

    rate = 16_000
    rng = np.random.default_rng(0)
    kernel = np.ones(2000, dtype=np.float32) / 2000
    voice = np.convolve(rng.normal(0, 1, rate * 8).astype(np.float32), kernel, mode="same")
    voice = voice * 8000
    other = np.convolve(rng.normal(0, 1, rate * 8).astype(np.float32), kernel, mode="same")
    other = other * 8000
    delayed = np.concatenate([np.zeros(1600, dtype=np.float32), voice[:-1600]])
    assert signals_match(voice, delayed, sample_rate=rate) is True
    assert signals_match(voice, other, sample_rate=rate) is False

    def pcm(samples: np.ndarray) -> bytes:
        return samples.astype("<i2").tobytes()

    local = catalog_dir("local-209")
    write_wav_pcm16(local / "caller.wav", pcm(voice))
    write_wav_pcm16(local / "mixed.wav", pcm(delayed))
    save_manifest("local-209", {"started_at": "2026-12-07T09:12:18+00:00"})

    silence = np.zeros(rate * 15, dtype=np.float32)
    sibling = catalog_dir("trunk-012")
    write_wav_pcm16(sibling / "agent.wav", pcm(np.concatenate([silence, voice])))
    write_wav_pcm16(sibling / "caller.wav", pcm(np.concatenate([silence, other])))
    save_manifest("trunk-012", {"started_at": "2026-12-07T09:12:03+00:00"})

    partner = bridge_partner("local-209")
    assert partner is not None
    assert partner["call_id"] == "trunk-012"
    assert partner["kind"] == "caller"
    assert partner["offset_s"] < 0

    caller = np.zeros(rate * 2, dtype=np.float32)
    agent = np.zeros(rate * 2, dtype=np.float32)
    caller[:rate] = 5000
    agent[rate:] = 5000
    assigned = assign_speakers_by_energy(
        [
            {"text": "שלום", "t0": 0.2, "t1": 0.5, "speaker": "caller"},
            {"text": "כן", "t0": 1.2, "t1": 1.5, "speaker": "caller"},
        ],
        {"caller": caller, "agent": agent},
    )
    assert [word["speaker"] for word in assigned] == ["caller", "agent"]
    turns = group_words_into_turns(assigned)
    assert [turn["speaker"] for turn in turns] == ["caller", "agent"]

    # Overlap: the quieter leg still recognized its own words, so they stay there.
    overlap_caller = np.full(rate, 400, dtype=np.float32)
    overlap_agent = np.full(rate, 2000, dtype=np.float32)
    kept = assign_speakers_by_energy(
        [{"text": "משה", "t0": 0.2, "t1": 0.5, "speaker": "caller"}],
        {"caller": overlap_caller, "agent": overlap_agent},
    )
    assert kept[0]["speaker"] == "caller"

    from server.voice_catalog import prefer_clearer_overlap

    clearer = prefer_clearer_overlap(
        [
            {"text": "בואו", "t0": 1.2, "t1": 1.6, "speaker": "agent", "probability": 0.3},
            {"text": "שלום", "t0": 1.3, "t1": 1.7, "speaker": "caller", "probability": 0.9},
            {"text": "בחור", "t0": 5.0, "t1": 5.4, "speaker": "agent", "probability": 0.8},
        ]
    )
    assert [word["text"] for word in clearer] == ["שלום", "בחור"]

    from server.voice_catalog import bridge_dual_legs, collapse_stutter_text

    assert collapse_stutter_text("מה נשמע? נשמע?") == "מה נשמע?"
    assert collapse_stutter_text("ניסיתי ניסיתי לחזור לחזור") == "ניסיתי לחזור"

    # Mix-only local call should pull both clean legs from the phone-matched sibling.
    mix_only = catalog_dir("ext-209-mix")
    write_wav_pcm16(mix_only / "mixed.wav", pcm(np.concatenate([voice[: rate * 4], other[: rate * 4]])))
    save_manifest(
        "ext-209-mix",
        {
            "started_at": "2026-12-07T09:55:24+00:00",
            "caller": "209",
            "connected_line": "0523797971",
        },
    )
    peer = catalog_dir("trunk-012-dual")
    # Sibling started 2s earlier; pad that lead-in so align keeps audible speech.
    write_wav_pcm16(peer / "caller.wav", pcm(np.concatenate([silence[: rate * 2], voice[: rate * 6]])))
    write_wav_pcm16(peer / "agent.wav", pcm(np.concatenate([silence[: rate * 2], other[: rate * 6]])))
    save_manifest(
        "trunk-012-dual",
        {
            "started_at": "2026-12-07T09:55:22+00:00",
            "caller": "0523797971",
        },
    )
    dual = bridge_dual_legs("ext-209-mix")
    assert dual is not None
    assert dual["call_id"] == "trunk-012-dual"
    assert {leg["kind"] for leg in dual["legs"]} == {"caller", "agent"}

    # Internal extension call with only one mono side should still pull dual legs.
    one_side = catalog_dir("ext-209-only")
    write_wav_pcm16(one_side / "caller.wav", pcm(voice[: rate * 6]))
    write_wav_pcm16(one_side / "mixed.wav", pcm(voice[: rate * 6]))
    save_manifest(
        "ext-209-only",
        {
            "started_at": "2026-12-07T10:45:18+00:00",
            "channel": "SIP/209-0000350a",
        },
    )
    peer_int = catalog_dir("ext-200-dual")
    write_wav_pcm16(peer_int / "caller.wav", pcm(other[: rate * 6]))
    write_wav_pcm16(peer_int / "agent.wav", pcm(voice[: rate * 6]))
    save_manifest(
        "ext-200-dual",
        {
            "started_at": "2026-12-07T10:45:17+00:00",
            "caller": "200",
            "connected_line": "209",
            "channel": "SIP/200-0000350b",
        },
    )
    internal = bridge_dual_legs("ext-209-only")
    assert internal is not None
    assert internal["call_id"] == "ext-200-dual"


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
