"""Per-sentence ElevenLabs clip transcription."""

from pathlib import Path

import numpy as np

from server.elevenlabs_scribe import cut_sentence_clip, transcribe_sentence
from server.voice_catalog import write_wav_pcm16


def _tone(seconds: float = 4.0, rate: int = 16_000) -> bytes:
    samples = np.full(int(seconds * rate), 1200, dtype="<i2")
    return samples.tobytes()


def test_cut_sentence_prefers_speaker_leg(tmp_path: Path, monkeypatch):
    call_id = "clip-1"
    folder = tmp_path / call_id
    folder.mkdir()
    write_wav_pcm16(folder / "caller.wav", _tone())
    write_wav_pcm16(folder / "mixed.wav", _tone())
    monkeypatch.setattr("server.elevenlabs_scribe.catalog_dir", lambda _call_id: folder)
    monkeypatch.setattr(
        "server.elevenlabs_scribe.audio_path",
        lambda _call_id, kind="mixed": folder / f"{kind}.wav",
    )

    clip, kind, start, end = cut_sentence_clip(call_id, "caller", 1.0, 2.0)
    assert kind == "caller"
    assert clip.exists()
    assert start == 0.75
    assert end == 2.25
    assert clip.stat().st_size > 1000


def test_transcribe_sentence_caches_clip(tmp_path: Path, monkeypatch):
    call_id = "clip-2"
    folder = tmp_path / call_id
    folder.mkdir()
    write_wav_pcm16(folder / "agent.wav", _tone())
    monkeypatch.setattr("server.elevenlabs_scribe.catalog_dir", lambda _call_id: folder)
    monkeypatch.setattr(
        "server.elevenlabs_scribe.audio_path",
        lambda _call_id, kind="mixed": folder / f"{kind}.wav",
    )
    calls = {"n": 0}

    def fake_post(audio_name, audio_bytes, *, language, diarize):
        calls["n"] += 1
        assert diarize is False
        assert audio_bytes
        return {
            "text": "שלום, אפשר לבדוק את ההודעה?",
            "language_code": "he",
            "words": [{"text": "שלום", "start": 0.1, "end": 0.4, "type": "word"}],
        }

    monkeypatch.setattr("server.elevenlabs_scribe._scribe_post", fake_post)
    first = transcribe_sentence(call_id, speaker="agent", t0=0.5, t1=1.8)
    second = transcribe_sentence(call_id, speaker="agent", t0=0.5, t1=1.8)
    assert first["text"] == "שלום, אפשר לבדוק את ההודעה?"
    assert first["cached"] is False
    assert second["cached"] is True
    assert calls["n"] == 1
