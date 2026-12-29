from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np

from server.live_calls import (
    LiveCallHub,
    LiveCallState,
    is_monitorable_channel,
    speaker_for_span,
    upsample_8k_to_16k,
)
from server.voice_catalog import catalog_dir, repair_truncated_mix


def test_ashkelon_zoom_call_keeps_both_pbx_legs():
    """Call 1797409572.39991: the loud customer file is not the mix.

    Mix residual of the customer side is about 0.31, under the copy cutoff,
    but that side is silent while the agent greets. Both PBX files stay.
    """
    call_id = "1797409572.39991"
    base = catalog_dir(call_id)
    if not (base / "caller.wav").exists() or not (base / "agent.wav").exists():
        return
    from server.voice_catalog import partition_legs

    keepers, _echoes = partition_legs(call_id)
    names = {kind: path.name for kind, path in keepers}
    assert names.get("caller") == "caller.wav"
    assert names.get("agent") == "agent.wav"


def test_upsample_doubles_samples():
    # 4 samples @ 8k → 8 samples @ 16k
    pcm8 = (b"\x00\x10" * 4)
    out = upsample_8k_to_16k(pcm8)
    assert len(out) == 16


def test_delayed_copy_is_one_signal_and_bridge_partner_is_the_other(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path)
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
    save_manifest(
        "local-209",
        {
            "started_at": "2026-12-07T09:12:18+00:00",
            "caller": "209",
            "connected_line": "0523797971",
            "linkedid": "bridge-209-012",
        },
    )

    silence = np.zeros(rate * 15, dtype=np.float32)
    sibling = catalog_dir("trunk-012")
    write_wav_pcm16(sibling / "agent.wav", pcm(np.concatenate([silence, voice])))
    write_wav_pcm16(sibling / "caller.wav", pcm(np.concatenate([silence, other])))
    save_manifest(
        "trunk-012",
        {
            "started_at": "2026-12-07T09:12:03+00:00",
            "caller": "0523797971",
            "linkedid": "bridge-209-012",
        },
    )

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

    # Glancing barge-in must not erase the next speaker's opening words.
    kept_leadin = prefer_clearer_overlap(
        [
            {
                "text": "בוטינסקי",
                "t0": 30.12,
                "t1": 30.74,
                "speaker": "agent",
                "probability": 1.0,
            },
            {
                "text": "אז",
                "t0": 30.27,
                "t1": 30.62,
                "speaker": "caller",
                "probability": 0.42,
            },
            {
                "text": "תשלחי",
                "t0": 30.62,
                "t1": 31.16,
                "speaker": "caller",
                "probability": 0.99,
            },
            {
                "text": "בבקשה?",
                "t0": 30.74,
                "t1": 31.28,
                "speaker": "agent",
                "probability": 0.94,
            },
            {
                "text": "לי",
                "t0": 31.16,
                "t1": 31.26,
                "speaker": "caller",
                "probability": 0.99,
            },
        ]
    )
    assert [word["text"] for word in kept_leadin] == [
        "בוטינסקי",
        "אז",
        "תשלחי",
        "בבקשה?",
        "לי",
    ]

    # A shorter echo fragment must not delete the real word ("היה" vs "שיהיה").
    kept_prefix = prefer_clearer_overlap(
        [
            {"text": "שיהיה", "t0": 31.26, "t1": 31.78, "speaker": "caller", "probability": 0.96},
            {"text": "היה", "t0": 31.40, "t1": 31.70, "speaker": "agent", "probability": 0.9},
        ]
    )
    assert [word["text"] for word in kept_prefix] == ["שיהיה", "היה"]

    from server.voice_catalog import drop_background_voices

    side_rate = 16_000
    side_caller = np.zeros(side_rate * 8, dtype=np.float32)
    side_agent = np.zeros(side_rate * 8, dtype=np.float32)
    side_agent[: int(1.5 * side_rate)] = 4000
    side_caller[int(3 * side_rate) : int(7 * side_rate)] = 5000
    side_agent[int(3.2 * side_rate) : int(6 * side_rate)] = 900
    overlap_words = [
        {"text": "שלום", "t0": 0.2, "t1": 1.2, "speaker": "agent"},
        {"text": "סיסמה", "t0": 3.4, "t1": 6.5, "speaker": "caller"},
        {"text": "יש מצב", "t0": 3.5, "t1": 5.8, "speaker": "agent"},
    ]
    kept_side = drop_background_voices(
        overlap_words,
        {"caller": side_caller, "agent": side_agent},
        sample_rate=side_rate,
    )
    # Both legs are speaking: the overlap stays on the sentence already
    # running and on the sentence that starts.
    assert [word["text"] for word in kept_side] == ["שלום", "סיסמה", "יש מצב"]
    from server.voice_catalog import share_voice_over_voice

    shared = share_voice_over_voice(
        group_words_into_turns(kept_side),
        {"caller": side_caller, "agent": side_agent},
        sample_rate=side_rate,
    )
    running = next(turn for turn in shared if turn["text"] == "סיסמה")
    starting = next(turn for turn in shared if turn["text"] == "יש מצב")
    assert float(running["t0"]) < float(starting["t1"])
    assert float(starting["t0"]) < float(running["t1"])
    bleed_agent = np.zeros(side_rate * 8, dtype=np.float32)
    bleed_agent[int(3.2 * side_rate) : int(6 * side_rate)] = 180
    kept_bleed = drop_background_voices(
        overlap_words,
        {"caller": side_caller, "agent": bleed_agent},
        sample_rate=side_rate,
    )
    assert [word["text"] for word in kept_bleed] == ["שלום", "סיסמה"]

    # The incoming sentence is timestamped late. The overlap still joins the
    # sentence already running, and the same stretch opens the next one.
    late_agent = np.zeros(side_rate * 4, dtype=np.float32)
    late_caller = np.zeros(side_rate * 4, dtype=np.float32)
    late_agent[: int(1.6 * side_rate)] = 4000
    late_caller[int(1.1 * side_rate) : int(2.4 * side_rate)] = 4000
    late = share_voice_over_voice(
        [
            {"speaker": "agent", "text": "שלום", "t0": 0.2, "t1": 1.2},
            {"speaker": "caller", "text": "מה קורה", "t0": 1.9, "t1": 2.3},
        ],
        {"caller": late_caller, "agent": late_agent},
        sample_rate=side_rate,
    )
    late_prev = next(turn for turn in late if turn["speaker"] == "agent")
    late_next = next(turn for turn in late if turn["speaker"] == "caller")
    assert float(late_prev["t1"]) >= 1.5
    assert float(late_next["t0"]) <= 1.25
    assert float(late_next["t0"]) < float(late_prev["t1"])

    # Whisper stamps the first caller word at 0, across the agent greeting.
    # The real voice starts just after, and that sentence must stay.
    stretched = np.zeros(side_rate * 6, dtype=np.float32)
    stretched_agent = np.zeros(side_rate * 6, dtype=np.float32)
    stretched_agent[: int(1.4 * side_rate)] = 4000
    stretched[int(2.3 * side_rate) : int(3.7 * side_rate)] = 4500
    kept_open = drop_background_voices(
        [
            {"text": "שלום", "t0": 0.2, "t1": 1.3, "speaker": "agent"},
            {"text": "מה", "t0": 0.0, "t1": 2.54, "speaker": "caller"},
            {"text": "קורה", "t0": 2.54, "t1": 2.9, "speaker": "caller"},
            {"text": "אופק", "t0": 3.1, "t1": 3.6, "speaker": "caller"},
        ],
        {"caller": stretched, "agent": stretched_agent},
        sample_rate=side_rate,
    )
    assert [word["text"] for word in kept_open] == ["שלום", "מה", "קורה", "אופק"]
    opened = next(word for word in kept_open if word["text"] == "מה")
    assert float(opened["t0"]) >= 2.0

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
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path)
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


def test_bridge_partner_rejects_unrelated_overlapping_call(tmp_path: Path, monkeypatch):
    """Empty caller + concurrent desk call must NOT glue foreign audio."""
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path)
    from server.voice_catalog import bridge_partner, catalog_dir, save_manifest, write_wav_pcm16

    rate = 16_000
    rng = np.random.default_rng(1)
    kernel = np.ones(2000, dtype=np.float32) / 2000
    voice_a = np.convolve(rng.normal(0, 1, rate * 6).astype(np.float32), kernel, mode="same") * 8000
    voice_b = np.convolve(rng.normal(0, 1, rate * 6).astype(np.float32), kernel, mode="same") * 8000

    def pcm(samples: np.ndarray) -> bytes:
        return samples.astype("<i2").tobytes()

    # Call A: agent≈mixed, empty caller.pcm (the production failure mode).
    a_id, b_id = "mix-guard-a", "mix-guard-b"
    a = catalog_dir(a_id)
    write_wav_pcm16(a / "agent.wav", pcm(voice_a))
    write_wav_pcm16(a / "mixed.wav", pcm(voice_a))
    (a / "caller.pcm").write_bytes(b"")
    save_manifest(
        a_id,
        {
            "started_at": "2026-12-13T12:58:51+00:00",
            "caller": "0526292200",
            "connected_line": "0526292200",
            "channel": "SIP/201-000038be",
            "uniqueid": a_id,
            "linkedid": a_id,
        },
    )

    # Unrelated concurrent call B on another desk (slightly earlier, padded).
    silence = np.zeros(rate * 2, dtype=np.float32)
    b = catalog_dir(b_id)
    write_wav_pcm16(b / "caller.wav", pcm(np.concatenate([silence, voice_b])))
    write_wav_pcm16(b / "agent.wav", pcm(np.concatenate([silence, voice_b * 0.5])))
    save_manifest(
        b_id,
        {
            "started_at": "2026-12-13T12:58:49+00:00",
            "caller": "207",
            "connected_line": "207",
            "channel": "SIP/200-000038bd",
            "uniqueid": b_id,
            "linkedid": b_id,
        },
    )

    assert bridge_partner(a_id) is None

    # Same Linkedid + shared phone, with a real single local keeper → partner OK.
    (a / "caller.pcm").unlink(missing_ok=True)
    save_manifest(
        a_id,
        {
            "started_at": "2026-12-13T12:58:51+00:00",
            "caller": "0526292200",
            "channel": "SIP/201-000038be",
            "linkedid": "shared-bridge-1",
            "missing_caller_leg": False,
        },
    )
    save_manifest(
        b_id,
        {
            "started_at": "2026-12-13T12:58:49+00:00",
            "caller": "0526292200",
            "channel": "SIP/012-000038bf",
            "linkedid": "shared-bridge-1",
        },
    )
    partner = bridge_partner(a_id)
    assert partner is not None
    assert partner["call_id"] == b_id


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


def test_mixed_recording_splits_two_voice_signatures():
    from server.voice_catalog import assign_speakers_by_signature, group_words_into_turns

    rate = 16_000

    def tone(freq: float, seconds: float) -> np.ndarray:
        step = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (7000 * np.sin(2 * np.pi * freq * step)).astype(np.float32)

    gap = np.zeros(int(0.45 * rate), dtype=np.float32)
    audio = np.concatenate([tone(210, 1.3), gap, tone(130, 2.2)])
    words = assign_speakers_by_signature(
        [
            {"text": "היי", "t0": 0.1, "t1": 0.5, "speaker": "mixed"},
            {"text": "אופק", "t0": 0.55, "t1": 1.1, "speaker": "mixed"},
            {"text": "אני", "t0": 1.9, "t1": 2.4, "speaker": "mixed"},
            {"text": "בסדר", "t0": 2.5, "t1": 3.4, "speaker": "mixed"},
        ],
        audio,
        sample_rate=rate,
    )
    assert [word["speaker"] for word in words] == ["agent", "agent", "caller", "caller"]
    turns = group_words_into_turns(words)
    assert [turn["text"] for turn in turns] == ["היי אופק", "אני בסדר"]
    assert [turn["speaker"] for turn in turns] == ["agent", "caller"]

    same = assign_speakers_by_signature(
        [
            {"text": "היי", "t0": 0.2, "t1": 0.8, "speaker": "mixed"},
            {"text": "שלום", "t0": 1.2, "t1": 2.0, "speaker": "mixed"},
        ],
        tone(200, 2.4),
        sample_rate=rate,
    )
    assert {word["speaker"] for word in same} == {"mixed"}


def test_short_reply_stays_its_own_turn_between_the_other_voice():
    """A pitch change without a pause stays one sentence.

    Two people still split when a real pause separates them. A 0.1s gap does
    not.
    """
    from server.voice_catalog import assign_speakers_by_signature, group_words_into_turns

    rate = 16_000

    def tone(freq: float, seconds: float) -> np.ndarray:
        step = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (7000 * np.sin(2 * np.pi * freq * step)).astype(np.float32)

    audio = np.concatenate(
        [
            tone(140, 1.20),
            np.zeros(int(0.06 * rate), dtype=np.float32),
            tone(220, 0.75),
            np.zeros(int(0.06 * rate), dtype=np.float32),
            tone(140, 1.20),
        ]
    )
    words = assign_speakers_by_signature(
        [
            {"text": "אני", "t0": 0.15, "t1": 0.50, "speaker": "mixed"},
            {"text": "צריך", "t0": 0.60, "t1": 1.16, "speaker": "mixed"},
            {"text": "של", "t0": 1.30, "t1": 1.52, "speaker": "mixed"},
            {"text": "אספי", "t0": 1.56, "t1": 1.92, "speaker": "mixed"},
            {"text": "אני", "t0": 2.08, "t1": 2.40, "speaker": "mixed"},
            {"text": "אשלח", "t0": 2.48, "t1": 3.10, "speaker": "mixed"},
        ],
        audio,
        sample_rate=rate,
    )
    assert len({word["speaker"] for word in words}) == 1
    turns = group_words_into_turns(words)
    assert [turn["text"] for turn in turns] == ["אני צריך של אספי אני אשלח"]

    # Overlap stays on both sentences: the other voice does not sit in the pause.
    overlap = group_words_into_turns(
        [
            {"text": "אז", "t0": 0.0, "t1": 0.40, "speaker": "caller"},
            {"text": "בבקשה", "t0": 0.30, "t1": 0.80, "speaker": "agent"},
            {"text": "תשלחי", "t0": 0.45, "t1": 1.00, "speaker": "caller"},
        ]
    )
    assert [(turn["speaker"], turn["text"]) for turn in overlap] == [
        ("caller", "אז תשלחי"),
        ("agent", "בבקשה"),
    ]


def test_reply_after_a_question_keeps_its_voice_color():
    """A short answer in the other voice becomes its own turn.

    A pitch spike that continues the same phrase, with no pause, stays with
    the words around it.
    """
    from server.voice_catalog import assign_speakers_by_signature, group_words_into_turns

    rate = 16_000

    def tone(freq: float, seconds: float) -> np.ndarray:
        step = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (7000 * np.sin(2 * np.pi * freq * step)).astype(np.float32)

    audio = np.concatenate(
        [
            tone(145, 1.20),
            np.zeros(int(0.18 * rate), dtype=np.float32),
            tone(215, 0.50),
            np.zeros(int(0.12 * rate), dtype=np.float32),
            tone(145, 1.10),
        ]
    )
    words = assign_speakers_by_signature(
        [
            {"text": "מה", "t0": 0.12, "t1": 0.40, "speaker": "mixed"},
            {"text": "שלומך?", "t0": 0.50, "t1": 1.08, "speaker": "mixed"},
            {"text": "בסדר", "t0": 1.46, "t1": 1.78, "speaker": "mixed"},
            {"text": "זוכרת", "t0": 2.05, "t1": 2.45, "speaker": "mixed"},
            {"text": "המספר", "t0": 2.50, "t1": 2.95, "speaker": "mixed"},
        ],
        audio,
        sample_rate=rate,
    )
    assert len({word["speaker"] for word in words}) == 1
    turns = group_words_into_turns(words)
    assert [turn["text"] for turn in turns] == ["מה שלומך? בסדר זוכרת המספר"]

    spike = np.concatenate(
        [
            tone(145, 1.15),
            tone(230, 0.28),
            tone(145, 0.90),
            np.zeros(int(0.30 * rate), dtype=np.float32),
            tone(215, 1.00),
        ]
    )
    glued = assign_speakers_by_signature(
        [
            {"text": "את", "t0": 0.20, "t1": 0.45, "speaker": "mixed"},
            {"text": "המספר", "t0": 0.55, "t1": 1.08, "speaker": "mixed"},
            {"text": "שלי?", "t0": 1.16, "t1": 1.40, "speaker": "mixed"},
            {"text": "כן", "t0": 1.60, "t1": 2.20, "speaker": "mixed"},
            {"text": "נפרד", "t0": 2.75, "t1": 3.40, "speaker": "mixed"},
        ],
        spike,
        sample_rate=rate,
    )
    assert [word["speaker"] for word in glued] == [
        "agent",
        "agent",
        "agent",
        "agent",
        "caller",
    ]


def test_one_recorded_side_is_not_split_by_pitch():
    from server.voice_catalog import single_recording_speaker

    assert single_recording_speaker("agent", desk=True) == "agent"
    assert single_recording_speaker("caller", desk=True) == "caller"
    assert single_recording_speaker("mixed", desk=True) == "agent"
    assert single_recording_speaker("mixed", desk=False) is None


def test_loud_word_on_its_own_channel_survives_an_octave_pitch_reading():
    from server.voice_catalog import drop_background_voices

    rate = 16_000
    seconds = 4.0
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    caller = np.zeros_like(t)
    agent = np.zeros_like(t)
    # The caller's usual voice.
    body = (t >= 2.2) & (t < 3.8)
    caller[body] = 5000 * np.sin(2 * np.pi * 150 * t[body])
    # Opening name on the same channel, where the tracker reads the octave.
    opening = (t >= 1.30) & (t < 1.75)
    caller[opening] = 4000 * np.sin(2 * np.pi * 276 * t[opening])
    agent[(t >= 0.2) & (t < 1.1)] = 4000 * np.sin(2 * np.pi * 175 * t[(t >= 0.2) & (t < 1.1)])
    words = [
        {"text": "אופק", "t0": 1.34, "t1": 1.74, "speaker": "caller", "probability": 0.98},
        {"text": "שלום", "t0": 2.4, "t1": 3.4, "speaker": "caller", "probability": 0.98},
        {"text": "הלו", "t0": 0.3, "t1": 1.0, "speaker": "agent", "probability": 0.98},
    ]
    kept = drop_background_voices(words, {"caller": caller, "agent": agent}, sample_rate=rate)
    assert any(word["text"] == "אופק" and word["speaker"] == "caller" for word in kept)


def test_two_real_legs_keep_a_sentence_on_its_own_channel():
    from server.voice_catalog import assign_speakers_by_energy, group_words_into_turns

    rate = 16_000
    caller = np.zeros(int(3 * rate), dtype=np.float32)
    agent = np.zeros(int(3 * rate), dtype=np.float32)
    caller[: int(2.2 * rate)] = 4000
    agent[int(2.2 * rate) :] = 4000
    words = assign_speakers_by_energy(
        [
            {"text": "השם", "t0": 0.10, "t1": 0.40, "speaker": "caller"},
            {"text": "משפחה", "t0": 0.50, "t1": 0.90, "speaker": "caller"},
            {"text": "שלך", "t0": 1.00, "t1": 1.40, "speaker": "caller"},
            {"text": "מימון?", "t0": 1.50, "t1": 2.00, "speaker": "caller"},
            {"text": "כן", "t0": 2.40, "t1": 2.70, "speaker": "agent"},
        ],
        {"caller": caller, "agent": agent},
        sample_rate=rate,
    )
    turns = group_words_into_turns(words)
    assert [(turn["speaker"], turn["text"]) for turn in turns] == [
        ("caller", "השם משפחה שלך מימון?"),
        ("agent", "כן"),
    ]


def test_close_words_stay_one_speaker_when_the_pitch_jumps():
    """השם / משפחה שלך זה מימון is one breath, even if the pitch moves."""
    from server.voice_catalog import assign_speakers_by_signature, group_words_into_turns

    rate = 16_000

    def tone(freq: float, seconds: float) -> np.ndarray:
        step = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (7000 * np.sin(2 * np.pi * freq * step)).astype(np.float32)

    audio = np.concatenate([tone(210, 0.45), tone(140, 1.40)])
    words = assign_speakers_by_signature(
        [
            {"text": "השם", "t0": 0.05, "t1": 0.40, "speaker": "mixed"},
            {"text": "משפחה", "t0": 0.55, "t1": 0.95, "speaker": "mixed"},
            {"text": "שלך", "t0": 1.00, "t1": 1.30, "speaker": "mixed"},
            {"text": "זה", "t0": 1.35, "t1": 1.55, "speaker": "mixed"},
            {"text": "מימון?", "t0": 1.60, "t1": 1.90, "speaker": "mixed"},
        ],
        audio,
        sample_rate=rate,
    )
    assert len({word["speaker"] for word in words}) == 1
    turns = group_words_into_turns(words)
    assert len(turns) == 1
    assert "השם" in turns[0]["text"]
    assert "מימון" in turns[0]["text"]


def test_phrase_said_on_a_silent_leg_is_kept_only_on_the_loud_leg():
    """A pause in one sentence must not keep the other person's line."""
    from server.voice_catalog import split_quiet_echoes

    rate = 16_000

    def burst(seconds: float, amp: float) -> np.ndarray:
        step = np.arange(int(seconds * rate), dtype=np.float32) / rate
        return (amp * np.sin(2 * np.pi * 180 * step)).astype(np.float32)

    agent = np.concatenate(
        [burst(2.0, 4000), np.zeros(int(2.0 * rate), dtype=np.float32), burst(2.0, 4000)]
    )
    caller = np.concatenate(
        [np.zeros(int(2.0 * rate), dtype=np.float32), burst(2.0, 4000), np.zeros(int(2.0 * rate), dtype=np.float32)]
    )
    turns = split_quiet_echoes(
        [
            {
                "speaker": "agent",
                "t0": 0.2,
                "t1": 5.8,
                "text": "מחר, מיכאל, אתה מכירה כבר את מיכאל? כאילו מיכאל שבאקדמיה?. כן, מיכאל",
            },
            {
                "speaker": "caller",
                "t0": 2.1,
                "t1": 3.8,
                "text": "כאילו מיכאל שבאקדמיה,",
            },
        ],
        {"agent": agent, "caller": caller},
        sample_rate=rate,
    )
    assert [(turn["speaker"], turn["text"]) for turn in turns] == [
        ("agent", "מחר, מיכאל, אתה מכירה כבר את מיכאל?"),
        ("caller", "כאילו מיכאל שבאקדמיה,"),
        ("agent", "כן, מיכאל"),
    ]

    # Both people actually talking: the shared words stay on both lines.
    both = split_quiet_echoes(
        [
            {"speaker": "agent", "t0": 0.0, "t1": 2.0, "text": "כן מיכאל שבאקדמיה"},
            {"speaker": "caller", "t0": 0.4, "t1": 1.6, "text": "מיכאל שבאקדמיה"},
        ],
        {"agent": burst(2.0, 4000), "caller": burst(2.0, 4000)},
        sample_rate=rate,
    )
    assert [turn["text"] for turn in both] == [
        "כן מיכאל שבאקדמיה",
        "מיכאל שבאקדמיה",
    ]


def test_speaker_for_span_follows_the_loud_leg(tmp_path: Path):
    rate = 16_000
    caller = tmp_path / "caller.pcm"
    agent = tmp_path / "agent.pcm"
    loud = (np.full(rate * 2, 3000, dtype="<i2")).tobytes()
    quiet = (np.full(rate * 2, 20, dtype="<i2")).tobytes()
    caller.write_bytes(loud)
    agent.write_bytes(quiet)
    assert (
        speaker_for_span({"caller": caller, "agent": agent}, 0.0, 1.5, "agent")
        == "caller"
    )
