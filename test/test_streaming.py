import numpy as np

from server.streaming import StreamingSession, added_text, merge_overlap_text


def _fake_transcribe(audio, **kwargs):
    duration = len(audio) / 16_000
    return {"text": f"heard {duration:.1f}s lang={kwargs.get('language')}"}


def test_added_text_drops_repeated_opening():
    previous = "מה נשמע ניצן? תקשיב, יעקב אמר לך שיום חמישי"
    repeated = previous + " הם לא עובדים"
    assert added_text(previous, merge_overlap_text(previous, repeated)) == "הם לא עובדים"
    assert added_text(previous, previous) == ""


def test_commit_prompt_does_not_repeat_transcript(credentials):
    seen: dict[str, str] = {}

    def capture(audio, **kwargs):
        seen["prompt"] = kwargs.get("initial_prompt") or ""
        return {"text": "חלק חדש"}

    session = StreamingSession(
        language=credentials["language"],
        interval_s=0.2,
        window_s=2.0,
        commit_s=1.0,
        commit_overlap_s=0.2,
        min_rms=0.0,
        max_buffer_s=30.0,
        transcribe_fn=capture,
    )
    session.initial_prompt = "שיחת טלפון. ברכה: מה נשמע."
    session.committed_text = "מה נשמע ניצן? תקשיב יעקב אמר"
    session.append_audio(np.full(int(16_000 * 2.0), 0.2, dtype=np.float32))
    update = session.commit_ready()
    assert update is not None
    assert "ניצן" not in seen["prompt"]
    assert "מה נשמע" in seen["prompt"]


def test_merge_overlap_text_token_overlap():
    assert merge_overlap_text("שלום מה נשמע היום", "מה נשמע היום אצלך") == (
        "שלום מה נשמע היום אצלך"
    )
    assert merge_overlap_text("", "שלום") == "שלום"
    assert merge_overlap_text("שלום", "") == "שלום"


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


def test_commit_time_matches_the_audio_that_was_read():
    session = StreamingSession(
        interval_s=0.2,
        window_s=2.0,
        commit_s=1.0,
        commit_overlap_s=0.2,
        min_rms=0.0,
        max_buffer_s=30.0,
        transcribe_fn=_fake_transcribe,
    )
    session.append_audio(np.full(int(16_000 * 2.0), 0.2, dtype=np.float32))
    first = session.commit_ready()
    assert first is not None
    assert first.audio_origin_s == 0.0
    assert abs(first.audio_seconds - 1.0) < 0.05
    session.append_audio(np.full(int(16_000 * 1.2), 0.2, dtype=np.float32))
    second = session.commit_ready()
    assert second is not None
    assert abs(second.audio_origin_s - 1.0) < 0.05
    assert abs(second.audio_seconds - 1.0) < 0.05


def test_loud_empty_commit_retries_once():
    calls = {"n": 0}

    def flaky(audio, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"text": ""}
        return {"text": "אני רוצה לפתוח את זה"}

    session = StreamingSession(
        interval_s=0.2,
        window_s=2.0,
        commit_s=1.0,
        commit_overlap_s=0.2,
        min_rms=0.0,
        max_buffer_s=30.0,
        transcribe_fn=flaky,
    )
    session.append_audio(np.full(int(16_000 * 2.0), 0.2, dtype=np.float32))
    update = session.commit_ready()
    assert update is not None
    assert calls["n"] == 2
    assert "אני רוצה" in (update.committed_delta or update.text)


def test_commit_accumulates_full_transcript(credentials):
    calls = {"n": 0}

    def sequential_transcribe(audio, **kwargs):
        calls["n"] += 1
        return {"text": f"חלק{calls['n']}"}

    session = StreamingSession(
        language=credentials["language"],
        interval_s=0.2,
        window_s=2.0,
        commit_s=1.0,
        commit_overlap_s=0.2,
        min_rms=0.0,
        max_buffer_s=30.0,
        transcribe_fn=sequential_transcribe,
    )
    # Feed > commit+overlap so a commit fires.
    chunk = np.full(int(16_000 * 0.5), 0.2, dtype=np.float32)
    for _ in range(4):
        session.append_audio(chunk)
    assert session.needs_commit()
    committed = session.commit_ready()
    assert committed is not None
    assert "חלק1" in committed.text
    assert committed.committed_delta
    # More audio + finalize should keep earlier commit in full text.
    session.append_audio(chunk)
    final = session.finalize()
    assert final is not None
    assert final.is_final
    assert "חלק1" in final.text
    assert len(final.text) >= len("חלק1")
