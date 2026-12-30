from pathlib import Path

from server.asr_train.train import (
    TRAIN_PASSES,
    WHISPER_MAX_AUDIO_SECONDS,
    WHISPER_MAX_TEXT_TOKENS,
    _persist_lora_adapter,
    gold_clip_fits,
    lora_train_steps,
    sample_fits_whisper,
)


def test_train_steps_follow_four_passes():
    assert TRAIN_PASSES == 4
    # One step sees 4 clips, so 4 passes over 244 clips is 244 steps.
    assert lora_train_steps(244) == 244
    assert lora_train_steps(245) == 248
    assert lora_train_steps(5) == 8


def test_long_gold_clip_is_outside_whisper_window():
    assert sample_fits_whisper(40, 8.0)
    assert not sample_fits_whisper(WHISPER_MAX_TEXT_TOKENS + 1, 12.0)
    assert not sample_fits_whisper(80, WHISPER_MAX_AUDIO_SECONDS + 1)
    # The clip that crashed training: ~7 minutes and ~900 tokens.
    assert not sample_fits_whisper(904, 436.0)
    assert gold_clip_fits(0, 0.8, silence=True)
    assert not gold_clip_fits(0, 0.8)


def test_persist_skips_when_trainer_already_saved(tmp_path: Path):
    saved = tmp_path / "adapters"
    saved.mkdir()
    (saved / "adapters.safetensors").write_bytes(b"weights")
    (saved / "adapter_config.json").write_text("{}", encoding="utf-8")

    class _Model:
        def save_pretrained(self, output_dir: str) -> None:
            raise AssertionError(output_dir)

    _persist_lora_adapter(_Model(), tmp_path)


def test_persist_uses_instance_save(tmp_path: Path):
    class _Model:
        def save_pretrained(self, output_dir: str) -> None:
            folder = Path(output_dir)
            (folder / "adapters.safetensors").write_bytes(b"weights")
            (folder / "adapter_config.json").write_text("{}", encoding="utf-8")

    _persist_lora_adapter(_Model(), tmp_path)
    assert (tmp_path / "adapters" / "adapters.safetensors").is_file()
