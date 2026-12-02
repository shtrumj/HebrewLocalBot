from server.assistant import _fallback_reply, generate_reply


def test_fallback_hebrew():
    reply = _fallback_reply("שלום", "he")
    assert "שלום" in reply


def test_generate_reply_uses_fallback_without_keys(monkeypatch, credentials):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("WHISPER_LLM_PROVIDER", "fallback")

    result = generate_reply("hello there", language="en")
    assert result["provider"] == "fallback"
    assert "hello there" in result["reply"]
    assert result["processing_ms"] >= 0
    assert credentials["voice_reply"] is True


def test_reply_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from server.app import app

    monkeypatch.setenv("WHISPER_LLM_PROVIDER", "fallback")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = TestClient(app)
    response = client.post("/api/reply", json={"text": "מה שלומך", "language": "he"})
    assert response.status_code == 200
    body = response.json()
    assert body["reply"]
    assert body["provider"] == "fallback"
