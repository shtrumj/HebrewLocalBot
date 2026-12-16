from pathlib import Path

from server.asr_train.train import (
    TRAIN_PASSES,
    WHISPER_MAX_AUDIO_SECONDS,
    WHISPER_MAX_TEXT_TOKENS,
    _ClipTrace,
    _persist_lora_adapter,
    format_hard_step,
    gold_clip_fits,
    lora_train_steps,
    sample_fits_whisper,
)


def test_train_steps_follow_four_passes():
    assert TRAIN_PASSES == 4
    # One step sees 4 clips, so 4 passes over 244 clips is 244 steps.
    assert lora_train_steps(244) == 244
    assert lora_train_steps(245) == 248
    assert lora_train_steps(5) == 20


def test_hard_step_names_the_four_clips_after_the_first_pass():
    seen: list[list[dict]] = []

    class _Inner:
        def __call__(self, samples):
            seen.append(samples)
            return {"ok": True}

    trace = _ClipTrace(_Inner(), width=4, quiet_until=2)
    clips = [
        {"id": str(index), "call_id": f"call-{index}", "sentence": f"משפט {index} " * 12}
        for index in range(4)
    ]
    assert trace(clips) == {"ok": True}
    assert trace.note_loss(2.4, step=2) is None
    detail = trace.note_loss(2.4, step=3)
    assert detail is not None
    assert "call-0" in detail
    assert "call-3" in detail
    assert "אחד או יותר לא תואם" in detail
    trace.note_loss(2.1, step=4)
    summary = trace.summary_lines()
    assert summary
    assert "call-0" in summary[1]
    assert "2 פעמים" in summary[1]
    assert "loss 2.40" in format_hard_step(2.4, trace.recent)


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
