"""User-triggered LoRA fine-tune on gold ASR corrections."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.config import MODEL, ROOT
from server.corrections import (
    correction_stats,
    create_train_job,
    export_training_rows,
    mark_corrections_used,
    update_train_job,
)

logger = logging.getLogger(__name__)

ADAPTERS_ROOT = ROOT / "data" / "asr_adapters"
# Whisper's text decoder is 448 positions, and a few are used by the
# start-of-transcript / language / task prefix. Audio context is 30 seconds.
WHISPER_MAX_TEXT_TOKENS = 440
WHISPER_MAX_AUDIO_SECONDS = 30.0
_train_lock = threading.Lock()
_train_thread: Optional[threading.Thread] = None


def gold_clip_fits(n_tokens: int, seconds: float, *, silence: bool = False) -> bool:
    """A silent gold clip is valid with no words. Speech still needs tokens."""
    if silence:
        return 0.1 <= float(seconds) <= WHISPER_MAX_AUDIO_SECONDS
    return sample_fits_whisper(n_tokens, seconds)


def sample_fits_whisper(n_tokens: int, seconds: float) -> bool:
    """Gold clips longer than Whisper's window crash the decoder embedding."""
    return (
        0 < int(n_tokens) <= WHISPER_MAX_TEXT_TOKENS
        and 0.1 <= float(seconds) <= WHISPER_MAX_AUDIO_SECONDS
    )


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def training_busy() -> bool:
    return _train_thread is not None and _train_thread.is_alive()


def _score_after_train() -> None:
    """Measure the new adapter after the training thread has released the GPU."""
    import time

    for _ in range(50):
        if not training_busy():
            break
        time.sleep(0.2)
    try:
        from server.asr_score import start_score_job

        start_score_job()
    except Exception:
        logger.exception("ASR score after training did not start")


def _live_call_active() -> bool:
    try:
        from server.live_calls import live_hub

        return any(
            (call.get("status") or "") == "live" for call in live_hub.list_calls()
        )
    except Exception:
        return False


def start_train_job() -> dict[str, Any]:
    if training_busy():
        raise RuntimeError("אימון כבר רץ")
    if _live_call_active():
        raise RuntimeError("יש שיחה חיה — האימון יחכה עד שהקו פנוי")
    stats = correction_stats()
    if not stats.get("train_ready"):
        raise RuntimeError(
            f"צריך לפחות {stats['min_corrections']} תיקונים "
            f"או {int(stats['min_audio_seconds'])} שניות אודיו "
            f"(יש {stats['count']} / {stats['audio_seconds']}s)"
        )
    rows = export_training_rows()
    if len(rows) < 5:
        raise RuntimeError("אין מספיק קבצי זהב על הדיסק לאימון")

    job = create_train_job()
    job_id = job["id"]

    def runner() -> None:
        try:
            from server.asr_train.progress import note_train_message, reset_train_progress

            reset_train_progress(job_id, "טוען נתונים…")
            update_train_job(job_id, status="running", progress="טוען נתונים…")
            adapter_dir = _run_lora(rows, job_id=job_id)
            rel = str(adapter_dir.relative_to(ROOT))
            from server.asr_train.inference import set_active_adapter

            set_active_adapter(str(adapter_dir))
            mark_corrections_used(rel)
            note_train_message("האימון הסתיים והאדפטר נשמר.", job_id=job_id)
            update_train_job(
                job_id,
                status="done",
                progress="הסתיים",
                adapter_path=rel,
            )
            threading.Thread(
                target=_score_after_train,
                name="asr-score-after-train",
                daemon=True,
            ).start()
        except Exception as exc:
            logger.exception("ASR LoRA train failed")
            from server.asr_train.progress import note_train_message

            note_train_message(f"האימון נכשל: {exc}", job_id=job_id)
            update_train_job(
                job_id,
                status="error",
                progress="נכשל",
                error=str(exc),
            )

    global _train_thread
    with _train_lock:
        _train_thread = threading.Thread(target=runner, name="asr-lora-train", daemon=True)
        _train_thread.start()
    return {**job, "status": "running", "stats": stats}


def _transcript_token_count(tokenizer: Any, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    try:
        ids = tokenizer.encode(text)
    except TypeError:
        ids = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(ids, "ids"):
        ids = ids.ids
    elif isinstance(ids, dict):
        ids = ids.get("input_ids") or []
    return len(list(ids))


def _load_train_audio(path: str | Path, *, min_samples: int = 1600) -> Any:
    """Load a gold WAV as a 1-D float32 waveform for mlx_tune's collator.

    Passing only ``{"path": ...}`` makes the collator do ``np.array(None)`` → a
    0-d NaN, which then crashes Whisper ``pad_or_trim`` with
    ``tuple index out of range``.
    """
    import numpy as np

    from server.voice_catalog import read_wav_f32

    samples, rate = read_wav_f32(Path(path))
    if samples.size < min_samples:
        raise ValueError(f"audio too short ({samples.size} samples): {path}")
    # Whisper expects float waveform roughly in [-1, 1].
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1.5:
        samples = samples / 32768.0
    if int(rate or 0) not in {0, 16_000}:
        try:
            from mlx_audio.stt.utils import resample_audio

            samples = np.asarray(
                resample_audio(samples, int(rate), 16_000), dtype=np.float32
            )
        except Exception:
            import librosa

            samples = librosa.resample(
                samples.astype(np.float32), orig_sr=int(rate), target_sr=16_000
            ).astype(np.float32)
    return np.asarray(samples, dtype=np.float32).reshape(-1)


def _adapter_weights_present(out_dir: Path) -> bool:
    for folder in (out_dir, out_dir / "adapters"):
        if (folder / "adapters.safetensors").is_file() and (
            folder / "adapter_config.json"
        ).is_file():
            return True
    return False


def _persist_lora_adapter(model: Any, out_dir: Path) -> None:
    """Keep the trainer's adapter files. Save only when that write did not happen."""
    if _adapter_weights_present(out_dir):
        return
    save_fn = getattr(model, "save_pretrained", None)
    if not callable(save_fn):
        logger.warning("model has no save_pretrained; keeping trainer output_dir")
        return
    try:
        target = out_dir / "adapters"
        target.mkdir(parents=True, exist_ok=True)
        save_fn(str(target))
    except Exception:
        logger.exception("adapter save_pretrained failed; keeping trainer output_dir")


def _train_with_progress(trainer: Any, *, job_id: str) -> None:
    """Mirror the trainer's step counter into the admin progress log."""
    import tqdm as tqdm_module

    from server.asr_train.progress import note_train_step
    from server.corrections import update_train_job

    original = tqdm_module.tqdm
    last_loss: dict[str, float | None] = {"loss": None, "avg": None}

    class _ProgressBar(original):
        def update(self, n=1):
            result = super().update(n)
            if not str(getattr(self, "desc", "") or "").startswith("Training"):
                return result
            note_train_step(
                job_id=job_id,
                step=int(self.n or 0),
                total=int(self.total or 0),
                loss=last_loss["loss"],
                avg_loss=last_loss["avg"],
            )
            if int(self.n or 0) == 1 or int(self.n or 0) % 5 == 0:
                update_train_job(
                    job_id,
                    progress=f"צעד {int(self.n or 0)} מתוך {int(self.total or 0)}",
                )
            return result

        def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
            values = dict(ordered_dict or {})
            values.update(kwargs)
            if values.get("loss") is not None:
                last_loss["loss"] = float(values["loss"])
            if values.get("avg_loss") is not None:
                last_loss["avg"] = float(values["avg_loss"])
            result = super().set_postfix(ordered_dict, refresh=refresh, **kwargs)
            if not str(getattr(self, "desc", "") or "").startswith("Training"):
                return result
            note_train_step(
                job_id=job_id,
                step=int(self.n or 0),
                total=int(self.total or 0),
                loss=last_loss["loss"],
                avg_loss=last_loss["avg"],
            )
            return result

    tqdm_module.tqdm = _ProgressBar
    try:
        trainer.train()
    finally:
        tqdm_module.tqdm = original


def _run_lora(rows: list[dict[str, Any]], *, job_id: str) -> Path:
    try:
        from mlx_tune import FastSTTModel, STTDataCollator, STTSFTConfig, STTSFTTrainer
    except Exception as exc:
        raise RuntimeError(
            "חסר mlx-tune. התקן: pip install 'mlx-tune[audio]' datasets"
        ) from exc

    out_dir = ADAPTERS_ROOT / _now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    from server.asr_train.progress import note_train_message

    note_train_message(f"טוען מודל בסיס · {len(rows)} דגימות", job_id=job_id)
    update_train_job(job_id, progress=f"טוען מודל בסיס ({len(rows)} דגימות)…")

    base = MODEL
    model, processor = FastSTTModel.from_pretrained(base)
    model = FastSTTModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=["query", "key", "value", "out"],
        finetune_encoder=True,
        finetune_decoder=True,
    )

    tokenizer = getattr(processor, "tokenizer", None)
    train_data: list[dict[str, Any]] = []
    skipped = 0
    too_long = 0
    for row in rows:
        try:
            waveform = _load_train_audio(row["audio"])
        except Exception:
            skipped += 1
            logger.warning("skip bad gold clip %s", row.get("audio"), exc_info=True)
            continue
        seconds = float(waveform.size) / 16_000.0
        n_tokens = _transcript_token_count(tokenizer, str(row.get("sentence") or ""))
        if not gold_clip_fits(
            n_tokens, seconds, silence=bool(row.get("silence"))
        ):
            too_long += 1
            logger.info(
                "skip gold clip outside Whisper window tokens=%s seconds=%.1f call=%s",
                n_tokens,
                seconds,
                row.get("call_id") or "",
            )
            continue
        train_data.append(
            {
                "audio": {"array": waveform, "sampling_rate": 16_000},
                "sentence": row["sentence"],
            }
        )
    if len(train_data) < 5:
        raise RuntimeError(
            "אין מספיק קטעים קצרים לאימון. Whisper מקבל עד 30 שניות "
            f"ו־{WHISPER_MAX_TEXT_TOKENS} טוקנים "
            f"({len(train_data)} תקינים, דולגו {too_long} ארוכים"
            f"{f' ו־{skipped} פגומים' if skipped else ''})."
        )
    if skipped or too_long:
        logger.info(
            "ASR train skipped unreadable=%s too_long=%s", skipped, too_long
        )

    collator = STTDataCollator(
        model=model,
        processor=processor,
        language="he",
        task="transcribe",
        audio_column="audio",
        text_column="sentence",
    )
    steps = max(20, min(200, len(train_data) * 2))
    skipped_note = f" · בלי {too_long} קטעים ארוכים" if too_long else ""
    ready = f"מאמן LoRA · {len(train_data)} קטעים · {steps} צעדים{skipped_note}"
    note_train_message(ready, job_id=job_id)
    update_train_job(
        job_id,
        progress=f"{ready}…",
    )
    trainer = STTSFTTrainer(
        model=model,
        processor=processor,
        data_collator=collator,
        train_dataset=train_data,
        args=STTSFTConfig(
            output_dir=str(out_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=1e-5,
            max_steps=steps,
            warmup_steps=max(2, steps // 10),
            logging_steps=5,
            weight_decay=0.01,
            language="he",
            sample_rate=16_000,
        ),
    )
    _train_with_progress(trainer, job_id=job_id)
    # The trainer already writes <job>/adapters/. save_pretrained lives on the
    # loaded model, not on the FastSTTModel class.
    _persist_lora_adapter(model, out_dir)
    (out_dir / "README.txt").write_text(
        f"LoRA adapter from {len(rows)} ASR corrections\nbase={base}\n",
        encoding="utf-8",
    )
    return out_dir
