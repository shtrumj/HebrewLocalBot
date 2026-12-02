import numpy as np

from server.streaming import StreamingSession


def _fake_transcribe(audio, **kwargs):
    duration = len(audio) / 16_000
    return {"text": f"heard {duration:.1f}s lang={kwargs.get('language')}"}


def test_append_triggers_after_interval(credentials):
    session = StreamingSession(
        language=credentials["language"],
        model=credentials["model"],
        interval_s=0.2,
        window_s=1.0,
        min_rms=0.0,
        transcribe_fn=_fake_transcribe,
    )
    chunk = np.full(int(16_000 * 0.1), 0.2, dtype=np.float32)
    session.append_audio(chunk)
    assert session.ready_for_partial() is False
    session.append_audio(chunk)
    assert session.ready_for_partial() is True
    update = session.transcribe(is_final=False)
    assert update is not None
    assert update.is_final is False
    assert "heard" in update.text
    assert update.processing_ms >= 0
    assert update.rms > 0


def test_pcm16_and_finalize(sample_pcm16, credentials):
    session = StreamingSession(
        language=credentials["language"],
        interval_s=10.0,
        min_rms=0.0,
        transcribe_fn=_fake_transcribe,
    )
    session.append_pcm16(sample_pcm16)
    final = session.finalize()
    assert final is not None
    assert final.is_final is True
    assert credentials["language"] in final.text


def test_silence_skips_partial():
    session = StreamingSession(
        interval_s=0.05,
        min_rms=0.05,
        transcribe_fn=_fake_transcribe,
    )
    silence = np.zeros(int(16_000 * 0.1), dtype=np.float32)
    session.append_audio(silence)
    assert session.ready_for_partial() is True
    assert session.transcribe(is_final=False) is None


def test_normalize_boosts_quiet_audio():
    quiet = np.full(1000, 0.01, dtype=np.float32)
    boosted = StreamingSession._normalize(quiet)
    assert float(np.max(np.abs(boosted))) > 0.5
