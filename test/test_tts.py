import asyncio

from server.tts import default_voice_for_language, synthesize_speech


def test_default_hebrew_voice():
    assert default_voice_for_language("he", "macos") == "Carmit"


def test_synthesize_hebrew_audio(monkeypatch):
    monkeypatch.setenv("WHISPER_TTS_ENGINE", "blue")
    audio, mime, engine = asyncio.run(
        synthesize_speech("שלום עולם", language="he", voice="noa")
    )
    assert audio
    assert mime == "audio/wav"
    assert engine.startswith("blue:")


def test_tts_endpoint(monkeypatch):
    monkeypatch.setenv("WHISPER_TTS_ENGINE", "blue")
    from fastapi.testclient import TestClient

    from server.app import app

    client = TestClient(app)
    response = client.post(
        "/api/tts", json={"text": "שלום", "language": "he", "voice": "noa"}
    )
    assert response.status_code == 200
    assert response.content
    assert response.headers["content-type"].startswith("audio/")
    assert "blue:" in response.headers.get("x-tts-voice", "")
