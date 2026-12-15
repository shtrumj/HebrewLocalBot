from server.asr_train.train import (
    WHISPER_MAX_AUDIO_SECONDS,
    WHISPER_MAX_TEXT_TOKENS,
    sample_fits_whisper,
)


def test_long_gold_clip_is_outside_whisper_window():
    assert sample_fits_whisper(40, 8.0)
    assert not sample_fits_whisper(WHISPER_MAX_TEXT_TOKENS + 1, 12.0)
    assert not sample_fits_whisper(80, WHISPER_MAX_AUDIO_SECONDS + 1)
    # The clip that crashed training: ~7 minutes and ~900 tokens.
    assert not sample_fits_whisper(904, 436.0)
