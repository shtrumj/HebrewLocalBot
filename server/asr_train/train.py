"""User-triggered LoRA fine-tune on gold ASR corrections."""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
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
TRAIN_LR = 2e-5
TRAIN_WEIGHT_DECAY = 0.01
LOCK_PATH = ROOT / "data" / "asr_train.lock"
# Whisper's text decoder is 448 positions, and a few are used by the
# start-of-transcript / language / task prefix. Audio context is 30 seconds.
WHISPER_MAX_TEXT_TOKENS = 440
WHISPER_MAX_AUDIO_SECONDS = 30.0
_train_lock = threading.Lock()
_train_thread: Optional[threading.Thread] = None


def lora_train_steps(n_clips: int) -> int:
    """Four passes over the clips. One optimizer step sees four clips."""
    from server.asr_train.loop import steps_per_pass

    return TRAIN_PASSES * steps_per_pass(n_clips, TRAIN_BATCH_SIZE * TRAIN_GRAD_ACCUM)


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
    if _train_thread is not None and _train_thread.is_alive():
        return True
    # A run started from another process still counts as busy.
    try:
        pid = int(LOCK_PATH.read_text().strip())
    except Exception:
        return False
    if pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
            from server.asr_score import evaluate_candidate

            note_train_message("מודד את האדפטר החדש מול המודל הפעיל…", job_id=job_id)
            update_train_job(job_id, progress="מודד את האדפטר החדש…", adapter_path=rel)
            decision = evaluate_candidate(str(adapter_dir))
            _record_decision(adapter_dir, decision)
            if decision.get("activated"):
                mark_corrections_used(rel)
            note_train_message(decision_message(decision), job_id=job_id)
            note_train_message("האימון הסתיים והאדפטר נשמר.", job_id=job_id)
            update_train_job(
                job_id,
                status="done",
                progress="הסתיים",
                adapter_path=rel,
            )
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
        finally:
            LOCK_PATH.unlink(missing_ok=True)

    global _train_thread
    with _train_lock:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOCK_PATH.write_text(str(os.getpid()))
        _train_thread = threading.Thread(target=runner, name="asr-lora-train", daemon=True)
        _train_thread.start()
    return {**job, "status": "running", "stats": stats}


def _record_decision(adapter_dir: Path, decision: dict[str, Any]) -> None:
    from server.asr_train.quality import read_json, write_json

    meta = read_json(adapter_dir / "train_meta.json")
    meta["decision"] = decision
    write_json(adapter_dir / "train_meta.json", meta)


def decision_message(decision: dict[str, Any]) -> str:
    if decision.get("error"):
        return f"המדידה נכשלה והמודל הפעיל לא הוחלף: {decision['error']}"
    versus = f"האדפטר {decision['against']}" if decision.get("against") else "מודל הבסיס"
    scores = f"{decision.get('candidate_score')} מול {decision.get('against_score')} של {versus}"
    if decision.get("activated"):
        return f"האדפטר החדש הופעל: {scores}."
    if decision.get("verdict") == "within_noise":
        return f"האדפטר החדש לא הופעל: {scores}. השיפור קטן מכדי להבדיל אותו מרעש המדידה."
    return f"האדפטר החדש לא הופעל: {scores}."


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


def hard_clip_lines(samples: list[dict[str, Any]], losses: list[list[float]], means: list[float]) -> list[str]:
    from server.asr_train.quality import hard_hits

    rows = []
    for sample, values in zip(samples, losses):
        if not str(sample.get("sentence") or "").strip():
            continue
        hits = hard_hits(values, means)
        if hits:
            rows.append((len(hits), max(hits), clip_label(sample)))
    if not rows:
        return []
    rows.sort(key=lambda r: (-r[0], -r[1]))
    return ["קליפים שחזרו עם loss גבוה ביותר מפעם אחת. כדאי לבדוק שהשמע תואם למשפט:"] + [
        f"{c['call_id']} · {n} פעמים · loss {v:.2f} · «{c['sentence']}»" for n, v, c in rows[:12]
    ]


def screen_rows(rows: list[dict[str, Any]], approved: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load clips and split off the ones unfit for training."""
    from server.asr_train.quality import assess_clip, source_id

    kept, noted = [], []
    for row in rows:
        item = dict(row)
        silence = bool(item.get("silence"))
        item["sentence"] = "" if silence else canonical_gold_text(item.get("sentence"))
        try:
            item["waveform"] = _load_train_audio(item["audio"])
        except Exception:
            logger.warning("skip bad gold clip %s", item.get("audio"), exc_info=True)
            continue
        clip_id = str(item.get("id") or "")
        verdict = assess_clip(
            item["waveform"], item["sentence"], silence=silence,
            approved=source_id(clip_id, approved) in approved,
        )
        if verdict["action"] != "keep":
            noted.append({"id": clip_id, "call_id": item.get("call_id") or "", "sentence": item["sentence"], **verdict})
        if verdict["action"] != "drop":
            kept.append(item)
    return kept, noted


def _run_lora(rows: list[dict[str, Any]], *, job_id: str, out_dir: Path | None = None, passes: int = TRAIN_PASSES) -> Path:
    try:
        from mlx_tune import FastSTTModel
    except Exception as exc:
        raise RuntimeError("חסר mlx-tune. התקן: pip install 'mlx-tune[audio]' datasets") from exc
    from server.asr_review import load_review_state
    from server.asr_train import loop
    from server.asr_train.progress import note_train_message, note_train_step
    from server.asr_train.quality import (
        QUALITY_PATH, AlignCache, extra_edge_words, heard_text, source_id, write_json,
    )

    def say(text: str, progress: str | None = None) -> None:
        note_train_message(text, job_id=job_id)
        logger.info("ASR train %s", text)
        if progress:
            update_train_job(job_id, progress=progress)

    production = out_dir is None
    out_dir = out_dir or ADAPTERS_ROOT / _now_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)

    approved = {k for k, v in load_review_state().items() if (v or {}).get("status") == "checked"}
    kept, noted = screen_rows(rows, approved)
    dropped = sum(1 for n in noted if n["action"] == "drop")
    flagged = len(noted) - dropped
    if production:
        write_json(QUALITY_PATH, {"job_id": job_id, "clips": noted})
    say(f"בדיקת איכות: {dropped} קליפים סוננו, {flagged} סומנו לבדיקה")

    say(f"מיישר קליפים לטקסט הזהב · {len(kept)} דגימות", f"מיישר קליפים ({len(kept)} דגימות)…")
    cache = AlignCache()
    trimmed = 0
    mismatched = 0
    for index, item in enumerate(kept, start=1):
        if item["sentence"]:
            audio_path = Path(str(item["audio"]))
            try:
                heard = cache.heard(audio_path, _heard_words)
                item["heard"] = heard_text(heard)
                clip_id = str(item.get("id") or "")
                extra = extra_edge_words(item["sentence"], item["heard"])
                if extra and source_id(clip_id, approved) not in approved:
                    mismatched += 1
                    noted.append({"id": clip_id, "call_id": item.get("call_id") or "",
                                  "sentence": item["sentence"], "action": "flag",
                                  "kind": "mismatch", "reason": extra["reason"]})
                window = trim_window_to_gold(item["sentence"], heard, _wav_seconds(audio_path))
            except Exception:
                logger.debug("gold clip alignment failed for %s", audio_path, exc_info=True)
                window = None
            if window:
                piece = item["waveform"][int(window[0] * 16_000) : int(window[1] * 16_000)]
                if piece.size >= 1600:
                    item["waveform"] = piece
                    item["trim"] = [round(window[0], 2), round(window[1], 2)]
                    trimmed += 1
        if index == 1 or index == len(kept) or index % 10 == 0:
            cache.save()
            note_train_message(f"מיישר קליפ {index} מתוך {len(kept)}", job_id=job_id)
    cache.save()
    if trimmed:
        say(f"יושרו {trimmed} קליפים לטקסט הזהב")
    if mismatched:
        flagged += mismatched
        if production:
            write_json(QUALITY_PATH, {"job_id": job_id, "clips": noted})
        say(f"ב־{mismatched} קליפים יש חשד לטקסט עודף. הם יופיעו באשף הבדיקה")

    say(f"טוען מודל בסיס · {len(kept)} דגימות", f"טוען מודל בסיס ({len(kept)} דגימות)…")
    targets = ["query", "key", "value", "out"]
    model, processor = FastSTTModel.from_pretrained(MODEL)
    model = FastSTTModel.get_peft_model(
        model, r=16, lora_alpha=16, target_modules=targets,
        finetune_encoder=True, finetune_decoder=True,
    )
    backend = loop.MlxBackend(model, processor, language="he", weight_decay=TRAIN_WEIGHT_DECAY)

    data, too_long = [], 0
    for item in kept:
        seconds = item["waveform"].size / 16_000.0
        n_tokens = _transcript_token_count(backend.tokenizer, item["sentence"])
        if not gold_clip_fits(n_tokens, seconds, silence=bool(item.get("silence"))):
            too_long += 1
            continue
        data.append(item)
    if len(data) < 5:
        raise RuntimeError(f"אין מספיק קטעים תקינים לאימון ({len(data)} תקינים, דולגו {too_long} ארוכים).")

    train, validation = loop.split_validation(data)
    train += [s for s in validation if not s["sentence"]]
    validation = [s for s in validation if s["sentence"]]
    accum = TRAIN_BATCH_SIZE * TRAIN_GRAD_ACCUM
    steps = passes * loop.steps_per_pass(len(train), accum)
    skipped_note = f" · בלי {too_long} קטעים ארוכים" if too_long else ""
    ready = (
        f"מאמן LoRA · {len(train)} קטעים · {passes} מעברים · {steps} צעדים{skipped_note}. "
        f"{len(validation)} קליפים נשמרו לאימות. כל loss בגרף הוא ממוצע של {accum} קליפים."
    )
    say(ready, f"{ready}…")
    started = time.time()

    def on_step(step: int, total: int, loss: float, avg: float) -> None:
        elapsed = time.time() - started
        note_train_step(job_id=job_id, step=step, total=total, loss=loss, avg_loss=avg,
                        elapsed_s=elapsed, eta_s=elapsed / step * (total - step))
        if step == 1 or step % 5 == 0:
            update_train_job(job_id, progress=f"צעד {step} מתוך {total}")

    def on_pass(row: dict[str, Any]) -> None:
        if row["val_loss"] is not None:
            say(f"אימות אחרי מעבר {row['pass']}: loss {row['val_loss']:.3f}")

    result = loop.run_passes(backend, train, validation, passes=passes, accum=accum,
                             peak_lr=TRAIN_LR, on_step=on_step, on_pass=on_pass)
    if validation:
        say(f"נבחר מעבר {result['best_pass']} מתוך {passes} לפי loss האימות")
    for line in hard_clip_lines(train, result["clip_losses"], [r["train_loss"] for r in result["passes"]]):
        say(line)

    write_json(out_dir / "train_meta.json", {
        "job_id": job_id,
        "base": MODEL,
        "decode_format": loop.DECODE_FORMAT,
        "config": {
            "r": 16, "lora_alpha": 16, "target_modules": targets, "passes": passes,
            "grad_accum": accum, "optimizer": "AdamW", "peak_lr": TRAIN_LR,
            "schedule": "warmup+cosine", "weight_decay": TRAIN_WEIGHT_DECAY, "seed": loop.TRAIN_SEED,
        },
        "train_clips": len(train),
        "validation_clips": len(validation),
        "validation_calls": sorted({str(s.get("call_id") or "") for s in validation}),
        "dropped": dropped,
        "flagged": flagged,
        "trimmed": trimmed,
        "steps": result["steps"],
        "initial_val_loss": result["initial_val_loss"],
        "passes": result["passes"],
        "best_pass": result["best_pass"] if validation else None,
        "train_seconds": round(time.time() - started),
    })
    write_json(out_dir / "clip_report.json", {
        "screened": noted,
        "clips": [
            {"id": s.get("id"), "call_id": s.get("call_id"), "sentence": s["sentence"],
             "trim": s.get("trim"), "heard": s.get("heard", ""), "losses": losses}
            for s, losses in zip(train, result["clip_losses"])
        ],
    })
    _persist_lora_adapter(model, out_dir)
    if not _adapter_weights_present(out_dir):
        raise RuntimeError("שמירת האדפטר נכשלה")
    (out_dir / "README.txt").write_text(
        f"LoRA adapter from {len(train)} ASR corrections\nbase={MODEL}\n", encoding="utf-8"
    )
    del backend, model, data, train, validation, kept
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass
    return out_dir


def latest_run_summary(adapter_path: str) -> dict[str, Any] | None:
    from server.asr_train.quality import hard_hits, read_json

    if not adapter_path:
        return None
    folder = Path(adapter_path)
    if not folder.is_absolute():
        folder = ROOT / folder
    meta = read_json(folder / "train_meta.json")
    if not meta:
        return None
    keys = ("job_id", "train_clips", "validation_clips", "dropped", "flagged", "trimmed",
            "initial_val_loss", "passes", "best_pass", "decision")
    summary = {k: meta.get(k) for k in keys}
    report = read_json(folder / "clip_report.json").get("clips")
    if isinstance(report, list):
        means = [float(r.get("train_loss") or 0.0) for r in meta.get("passes") or []]
        hard = []
        for clip in report:
            hits = hard_hits(clip.get("losses") or [], means) if str(clip.get("sentence") or "").strip() else []
            if hits:
                label = clip_label(clip)
                hard.append({"call_id": label["call_id"], "hits": len(hits), "loss": max(hits), "text": label["sentence"]})
        hard.sort(key=lambda c: (-c["hits"], -c["loss"]))
        summary["hard_clips"] = hard
    return summary
