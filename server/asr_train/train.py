"""User-triggered LoRA fine-tune on gold ASR corrections."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.config import MODEL, ROOT
from server.corrections import (
    canonical_gold_text,
    correction_stats,
    create_train_job,
    export_training_rows,
    mark_corrections_used,
    trim_window_to_gold,
    update_train_job,
    _heard_words,
    _wav_seconds,
)

logger = logging.getLogger(__name__)

ADAPTERS_ROOT = ROOT / "data" / "asr_adapters"
TRAIN_PASSES = 4
TRAIN_BATCH_SIZE = 1
TRAIN_GRAD_ACCUM = 4
TRAIN_LR = 1e-5
# A step loss above this, after the first pass, names the four clips in that step.
HIGH_STEP_LOSS = 1.5
# Whisper's text decoder is 448 positions, and a few are used by the
# start-of-transcript / language / task prefix. Audio context is 30 seconds.
WHISPER_MAX_TEXT_TOKENS = 440
WHISPER_MAX_AUDIO_SECONDS = 30.0
_train_lock = threading.Lock()
_train_thread: Optional[threading.Thread] = None


def lora_train_steps(n_clips: int) -> int:
    """Four passes over the clips. One optimizer step already sees four clips."""
    clips = max(0, int(n_clips))
    per_step = max(1, TRAIN_BATCH_SIZE * TRAIN_GRAD_ACCUM)
    per_pass = max(1, (clips + per_step - 1) // per_step)
    return max(20, TRAIN_PASSES * per_pass)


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
        from server.asr_score import load_gold_calls

        if load_gold_calls():
            raise RuntimeError(
                "שיחות תקן הזהב נשמרות לבדיקה ולא נכנסות לאימון. "
                "צריך עוד תיקונים משיחות אחרות."
            )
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


def clip_label(sample: dict[str, Any]) -> dict[str, str]:
    sentence = " ".join(str(sample.get("sentence") or "").split())
    if len(sentence) > 48:
        sentence = sentence[:47] + "…"
    if not sentence:
        sentence = "(שקט)"
    return {
        "id": str(sample.get("id") or ""),
        "call_id": str(sample.get("call_id") or ""),
        "sentence": sentence,
    }


def format_hard_step(loss: float, clips: list[dict[str, str]]) -> str:
    shown = " | ".join(
        f"{clip.get('call_id') or clip.get('id') or '?'} «{clip.get('sentence') or ''}»"
        for clip in clips
    )
    return (
        f"loss {loss:.3f} · ממוצע של {len(clips)} קליפים, אחד או יותר לא תואם את השמע: {shown}"
    )


class _ClipTrace:
    """Remember the clips in the current optimizer step and which ones stay hard."""

    def __init__(self, inner: Any, *, width: int, quiet_until: int) -> None:
        self.inner = inner
        self.width = max(1, int(width))
        self.quiet_until = max(0, int(quiet_until))
        self.recent: list[dict[str, str]] = []
        self.hard: dict[str, dict[str, Any]] = {}

    def __call__(self, samples: Any) -> Any:
        batch = samples if isinstance(samples, list) else [samples]
        labeled = [clip_label(sample) for sample in batch if isinstance(sample, dict)]
        self.recent.extend(labeled)
        self.recent = self.recent[-self.width :]
        return self.inner(samples)

    def note_loss(self, loss: float, step: int) -> str | None:
        if step <= self.quiet_until or float(loss) < HIGH_STEP_LOSS or not self.recent:
            return None
        for clip in self.recent:
            key = clip["id"] or f"{clip['call_id']}|{clip['sentence']}"
            row = self.hard.setdefault(key, {**clip, "hits": 0, "loss": 0.0})
            row["hits"] = int(row["hits"]) + 1
            row["loss"] = max(float(row["loss"]), float(loss))
        return format_hard_step(loss, list(self.recent))

    def summary_lines(self) -> list[str]:
        repeats = [row for row in self.hard.values() if int(row["hits"]) >= 2]
        repeats.sort(key=lambda row: (-int(row["hits"]), -float(row["loss"])))
        if not repeats:
            return []
        lines = [
            "קליפים שחזרו עם loss גבוה ביותר מפעם אחת. כדאי לבדוק שהשמע תואם למשפט:"
        ]
        for row in repeats[:12]:
            lines.append(
                f"{row['call_id']} · {row['hits']} פעמים · loss {float(row['loss']):.2f} · «{row['sentence']}»"
            )
        return lines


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
            step = int(self.n or 0)
            note_train_step(
                job_id=job_id,
                step=step,
                total=int(self.total or 0),
                loss=last_loss["loss"],
                avg_loss=last_loss["avg"],
            )
            trace = getattr(trainer, "clip_trace", None)
            if trace is not None and last_loss["loss"] is not None:
                detail = trace.note_loss(float(last_loss["loss"]), step)
                if detail:
                    from server.asr_train.progress import note_train_message

                    note_train_message(detail, job_id=job_id)
                    logger.info("ASR hard step %s %s", step, detail)
            return result

    tqdm_module.tqdm = _ProgressBar
    try:
        trainer.train()
        trace = getattr(trainer, "clip_trace", None)
        if trace is not None:
            from server.asr_train.progress import note_train_message

            for line in trace.summary_lines():
                note_train_message(line, job_id=job_id)
                logger.info("ASR hard clips %s", line)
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

    note_train_message(f"מיישר קליפים לטקסט הזהב · {len(rows)} דגימות", job_id=job_id)
    update_train_job(job_id, progress=f"מיישר קליפים ({len(rows)} דגימות)…")

    aligned_rows: list[dict[str, Any]] = []
    trimmed = 0
    for index, row in enumerate(rows, start=1):
        item = dict(row)
        silence = bool(item.get("silence"))
        sentence = "" if silence else canonical_gold_text(item.get("sentence"))
        item["sentence"] = sentence
        if not silence and sentence:
            try:
                audio_path = Path(str(item.get("audio") or ""))
                heard = _heard_words(audio_path)
                window = trim_window_to_gold(sentence, heard, _wav_seconds(audio_path))
            except Exception:
                logger.debug("gold clip alignment failed for %s", item.get("audio"), exc_info=True)
                window = None
            if window:
                item["trim"] = window
                trimmed += 1
        aligned_rows.append(item)
        if index == 1 or index == len(rows) or index % 10 == 0:
            note_train_message(
                f"מיישר קליפ {index} מתוך {len(rows)}",
                job_id=job_id,
            )
    if trimmed:
        note_train_message(f"יושרו {trimmed} קליפים לטקסט הזהב", job_id=job_id)

    note_train_message(f"טוען מודל בסיס · {len(aligned_rows)} דגימות", job_id=job_id)
    update_train_job(job_id, progress=f"טוען מודל בסיס ({len(aligned_rows)} דגימות)…")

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
    for row in aligned_rows:
        try:
            waveform = _load_train_audio(row["audio"])
        except Exception:
            skipped += 1
            logger.warning("skip bad gold clip %s", row.get("audio"), exc_info=True)
            continue
        window = row.get("trim")
        if isinstance(window, tuple) and len(window) == 2:
            i0 = max(0, int(float(window[0]) * 16_000))
            i1 = min(int(waveform.size), int(float(window[1]) * 16_000))
            if i1 - i0 >= 1600:
                waveform = waveform[i0:i1]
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
                "call_id": str(row.get("call_id") or ""),
                "id": str(row.get("id") or ""),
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

    steps = lora_train_steps(len(train_data))
    trace = _ClipTrace(
        STTDataCollator(
            model=model,
            processor=processor,
            language="he",
            task="transcribe",
            audio_column="audio",
            text_column="sentence",
        ),
        width=TRAIN_GRAD_ACCUM,
        quiet_until=max(1, (len(train_data) + TRAIN_GRAD_ACCUM - 1) // TRAIN_GRAD_ACCUM),
    )
    skipped_note = f" · בלי {too_long} קטעים ארוכים" if too_long else ""
    ready = (
        f"מאמן LoRA · {len(train_data)} קטעים · {TRAIN_PASSES} מעברים · "
        f"{steps} צעדים{skipped_note}. "
        "כל loss הוא ממוצע של 4 קליפים ונרשם בכל צעד. "
        "מעל 1.5 אחרי המעבר הראשון יופיעו ארבעת הקליפים."
    )
    note_train_message(ready, job_id=job_id)
    update_train_job(
        job_id,
        progress=f"{ready}…",
    )
    trainer = STTSFTTrainer(
        model=model,
        processor=processor,
        data_collator=trace,
        train_dataset=train_data,
        args=STTSFTConfig(
            output_dir=str(out_dir),
            per_device_train_batch_size=TRAIN_BATCH_SIZE,
            gradient_accumulation_steps=TRAIN_GRAD_ACCUM,
            learning_rate=TRAIN_LR,
            max_steps=steps,
            warmup_steps=max(2, steps // 10),
            logging_steps=1,
            weight_decay=0.01,
            language="he",
            sample_rate=16_000,
        ),
    )
    trainer.clip_trace = trace
    _train_with_progress(trainer, job_id=job_id)
    # The trainer already writes <job>/adapters/. save_pretrained lives on the
    # loaded model, not on the FastSTTModel class.
    _persist_lora_adapter(model, out_dir)
    (out_dir / "README.txt").write_text(
        f"LoRA adapter from {len(rows)} ASR corrections\nbase={base}\n",
        encoding="utf-8",
    )
    return out_dir
