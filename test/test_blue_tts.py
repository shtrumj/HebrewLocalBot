from server.blue_tts import blue_available, list_blue_voices
from server.tts import resolve_engine, synthesize_blue


def test_blue_bundle_available():
    assert blue_available() is True
    voices = list_blue_voices()
    assert "noa" in voices


def test_resolve_engine_prefers_blue(monkeypatch):
    monkeypatch.delenv("WHISPER_TTS_ENGINE", raising=False)
    monkeypatch.setenv("WHISPER_TTS_ENGINE", "blue")
    assert resolve_engine() == "blue"


def test_blue_hebrew_synth():
    audio, meta = synthesize_blue("שלום מה נשמע", language="he", voice="noa")
    assert audio.startswith(b"RIFF")
    assert meta["ok"] is True or meta.get("event") == "audio"
    assert meta.get("processing_ms", 0) > 0
