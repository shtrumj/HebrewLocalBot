"""MixMonitor caller/agent files stay separate from the mix."""

from pathlib import Path

import numpy as np

from server.voice_catalog import catalog_dir, partition_legs, write_wav_pcm16


def _tone(freq: float, seconds: float = 8.0, rate: int = 16_000, amp: int = 8000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype("<i2")


def _isolate_catalog(tmp_path: Path, monkeypatch) -> None:
    """Keep synthetic legs out of the real call archive."""

    def resolve(call_id, *, create=True, storage_path="", path=None):
        folder = tmp_path / call_id
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return folder

    monkeypatch.setattr("server.storage.resolve_call_dir", resolve)
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path)


def test_real_sides_are_not_demoted_for_matching_the_mix(tmp_path: Path, monkeypatch):
    _isolate_catalog(tmp_path, monkeypatch)
    call_id = "both-sides"
    base = catalog_dir(call_id)
    caller = _tone(180)
    agent = _tone(340)
    mixed = np.clip(
        caller.astype(np.int32) + agent.astype(np.int32), -32768, 32767
    ).astype("<i2")
    write_wav_pcm16(base / "caller.wav", caller.tobytes())
    write_wav_pcm16(base / "agent.wav", agent.tobytes())
    write_wav_pcm16(base / "mixed.wav", mixed.tobytes())

    keepers, echoes = partition_legs(call_id)

    assert [kind for kind, _path in keepers] == ["caller", "agent"]
    assert any(kind == "mixed" for kind, _path in echoes)


def test_caller_file_that_is_the_mix_is_demoted(tmp_path: Path, monkeypatch):
    _isolate_catalog(tmp_path, monkeypatch)
    call_id = "fake-mono"
    base = catalog_dir(call_id)
    agent = _tone(220)
    caller = _tone(90)
    mixed = np.clip(
        caller.astype(np.int32) + agent.astype(np.int32), -32768, 32767
    ).astype("<i2")
    # The caller file is a copy of the mix, not the caller's voice.
    write_wav_pcm16(base / "caller.wav", mixed.tobytes())
    write_wav_pcm16(base / "agent.wav", agent.tobytes())
    write_wav_pcm16(base / "mixed.wav", mixed.tobytes())

    keepers, echoes = partition_legs(call_id)
    kinds = [kind for kind, _path in keepers]

    assert kinds == ["agent", "caller"]
    assert keepers[1][1].name == "mixed.wav"
    assert any(kind == "caller" for kind, _path in echoes)


def test_loud_side_that_goes_silent_stays_its_own_file(tmp_path: Path, monkeypatch):
    """A dominant customer is not a copy of the mix.

    The quieter agent is only a fraction of the mix energy, so the customer
    file's residual falls under the mix-copy cutoff. The customer file is
    still silent while the agent speaks, and that file must stay.
    """
    from server.voice_catalog import mix_residual_ratio, read_wav_f32

    _isolate_catalog(tmp_path, monkeypatch)
    call_id = "loud-customer"
    base = catalog_dir(call_id)
    rate = 16_000
    n = 8 * rate
    timeline = np.arange(n) / rate
    caller = np.zeros(n, dtype=np.int32)
    agent = np.zeros(n, dtype=np.int32)
    caller[: 6 * rate] = (8000 * np.sin(2 * np.pi * 180 * timeline[: 6 * rate])).astype(np.int32)
    agent[6 * rate :] = (2200 * np.sin(2 * np.pi * 340 * timeline[6 * rate :])).astype(np.int32)
    mixed = np.clip(caller + agent, -32768, 32767).astype("<i2")
    write_wav_pcm16(base / "caller.wav", caller.astype("<i2").tobytes())
    write_wav_pcm16(base / "agent.wav", agent.astype("<i2").tobytes())
    write_wav_pcm16(base / "mixed.wav", mixed.tobytes())

    caller_audio, _ = read_wav_f32(base / "caller.wav")
    mixed_audio, _ = read_wav_f32(base / "mixed.wav")
    assert mix_residual_ratio(caller_audio, mixed_audio, sample_rate=rate) < 0.45

    keepers, _echoes = partition_legs(call_id)
    names = {kind: path.name for kind, path in keepers}
    assert names.get("caller") == "caller.wav"
    assert names.get("agent") == "agent.wav"


def test_silent_mono_does_not_replace_the_mix(tmp_path: Path, monkeypatch):
    _isolate_catalog(tmp_path, monkeypatch)
    call_id = "silent-agent"
    base = catalog_dir(call_id)
    mixed = _tone(200, amp=9000)
    agent = _tone(440, amp=40)
    write_wav_pcm16(base / "agent.wav", agent.tobytes())
    write_wav_pcm16(base / "mixed.wav", mixed.tobytes())

    keepers, echoes = partition_legs(call_id)

    assert [kind for kind, _path in keepers] == ["mixed"]
    assert any(kind == "agent" for kind, _path in echoes)


def test_recorded_dafna_call_keeps_both_pbx_sides():
    call_id = "1797329511.39411"
    if not (catalog_dir(call_id) / "agent.wav").exists():
        return
    keepers, _echoes = partition_legs(call_id)
    assert {kind for kind, _path in keepers} == {"caller", "agent"}
