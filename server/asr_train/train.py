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
_train_lock = threading.Lock()
_train_thread: Optional[threading.Thread] = None


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def training_busy() -> bool:
    return _train_thread is not None and _train_thread.is_alive()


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
            update_train_job(job_id, status="running", progress="טוען נתונים…")
            adapter_dir = _run_lora(rows, job_id=job_id)
            rel = str(adapter_dir.relative_to(ROOT))
            from server.asr_train.inference import set_active_adapter

            set_active_adapter(str(adapter_dir))
            mark_corrections_used(rel)
            update_train_job(
                job_id,
                status="done",
                progress="הסתיים",
                adapter_path=rel,
            )
        except Exception as exc:
            logger.exception("ASR LoRA train failed")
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


def _run_lora(rows: list[dict[str, Any]], *, job_id: str) -> Path:
    try:
        from mlx_tune import FastSTTModel, STTDataCollator, STTSFTConfig, STTSFTTrainer
    except Exception as exc:
        raise RuntimeError(
            "חסר mlx-tune. התקן: pip install 'mlx-tune[audio]' datasets"
        ) from exc

    out_dir = ADAPTERS_ROOT / _now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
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

    train_data: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        try:
            waveform = _load_train_audio(row["audio"])
        except Exception:
            skipped += 1
            logger.warning("skip bad gold clip %s", row.get("audio"), exc_info=True)
            continue
        train_data.append(
            {
                "audio": {"array": waveform, "sampling_rate": 16_000},
                "sentence": row["sentence"],
            }
        )
    if len(train_data) < 5:
        raise RuntimeError(
            f"אין מספיק קבצי אודיו תקינים לאימון ({len(train_data)} אחרי סינון"
            f"{f', דולגו {skipped}' if skipped else ''})"
        )
    if skipped:
        logger.info("ASR train skipped %s unreadable gold clips", skipped)

    collator = STTDataCollator(
        model=model,
        processor=processor,
        language="he",
        task="transcribe",
        audio_column="audio",
        text_column="sentence",
    )
    steps = max(20, min(200, len(train_data) * 2))
    update_train_job(job_id, progress=f"מאמן LoRA · {steps} צעדים…")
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
    trainer.train()
    # Persist adapter weights next to the job output.
    save_fn = getattr(model, "save_pretrained", None) or getattr(
        FastSTTModel, "save_pretrained", None
    )
    if callable(save_fn):
        try:
            if save_fn is FastSTTModel.save_pretrained:
                FastSTTModel.save_pretrained(model, str(out_dir))
            else:
                model.save_pretrained(str(out_dir))
        except Exception:
            logger.exception("adapter save_pretrained failed; keeping trainer output_dir")
    (out_dir / "README.txt").write_text(
        f"LoRA adapter from {len(rows)} ASR corrections\nbase={base}\n",
        encoding="utf-8",
    )
    return out_dir
