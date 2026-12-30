"""Live LoRA training progress and a short log for the admin screen."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from server.config import ROOT

PROGRESS_PATH = ROOT / "data" / "asr_train_progress.json"
RUNS_DIR = ROOT / "data" / "asr_train_runs"
LOG_PATH = ROOT / "data" / "logs" / "server.log"
LOG_LIMIT = 4000
TRAIN_PASSES = 4
HIGH_STEP_LOSS = 1.5
FINISHED_MESSAGE = "האימון הסתיים והאדפטר נשמר."

_STEP_LOSS = re.compile(
    r"^צעד\s+(\d+)\s+מתוך\s+(\d+)\s+·\s+loss\s+([-+0-9.]+)(?:\s+·\s+ממוצע\s+([-+0-9.]+))?"
)
_TRAIN_CLIPS = re.compile(r"מאמן LoRA · (\d+) קטעים · (\d+) מעברים · (\d+) צעדים")
_SAFE_JOB = re.compile(r"[^A-Za-z0-9._-]+")

_lock = threading.Lock()
_state: dict[str, Any] = {}

_TQDM = re.compile(
    r"Training:\s+(\d+)%\|.*?\|\s+(\d+)/(\d+)\s+"
    r"\[(?P<elapsed>[^\]<]+)(?:<(?P<eta>[^,\]]+))?"
    r"(?:,\s*(?P<rate>[^,\]]+))?"
    r"(?:,\s*loss=(?P<loss>[-+0-9.]+))?"
    r"(?:,\s*avg_loss=(?P<avg>[-+0-9.]+))?"
    r"[^\]]*\]"
)


def _blank() -> dict[str, Any]:
    return {
        "job_id": "",
        "step": 0,
        "total": 0,
        "percent": 0,
        "loss": None,
        "avg_loss": None,
        "elapsed_s": 0,
        "eta_s": None,
        "message": "",
        "log": [],
        "updated_at": 0.0,
    }


def reset_train_progress(job_id: str, message: str) -> dict[str, Any]:
    with _lock:
        _state.clear()
        _state.update(_blank())
        _state["job_id"] = job_id
        _state["message"] = message
        _state["updated_at"] = time.time()
        _append_locked(message)
        snapshot = dict(_state)
        snapshot["log"] = list(_state["log"])
    _save(snapshot)
    return snapshot


def note_train_message(message: str, *, job_id: str = "") -> None:
    text = " ".join(str(message or "").split())
    if not text:
        return
    with _lock:
        if not _state:
            _state.update(_blank())
        if job_id:
            _state["job_id"] = job_id
        _state["message"] = text
        _state["updated_at"] = time.time()
        _append_locked(text)
        snapshot = dict(_state)
        snapshot["log"] = list(_state["log"])
    _save(snapshot)
    if text == FINISHED_MESSAGE or text.startswith("האימון נכשל"):
        archive_train_run(snapshot)


def note_train_step(
    *,
    job_id: str,
    step: int,
    total: int,
    loss: float | None = None,
    avg_loss: float | None = None,
    elapsed_s: float | None = None,
    eta_s: float | None = None,
) -> None:
    total = max(0, int(total or 0))
    step = max(0, int(step or 0))
    percent = int(round(100 * step / total)) if total else 0
    message = f"צעד {step} מתוך {total}" if total else f"צעד {step}"
    if loss is not None:
        message += f" · loss {loss:.3f}"
    if avg_loss is not None:
        message += f" · ממוצע {avg_loss:.3f}"
    with _lock:
        if not _state:
            _state.update(_blank())
        _state["job_id"] = job_id or _state.get("job_id") or ""
        _state["step"] = step
        _state["total"] = total
        _state["percent"] = percent
        if loss is not None:
            _state["loss"] = round(float(loss), 4)
        if avg_loss is not None:
            _state["avg_loss"] = round(float(avg_loss), 4)
        if elapsed_s is not None:
            _state["elapsed_s"] = int(elapsed_s)
        if eta_s is not None:
            _state["eta_s"] = int(eta_s)
        _state["message"] = message
        _state["updated_at"] = time.time()
        # One log line per step. Loss is included when the trainer reports it.
        if not _state["log"] or _state["log"][-1] != message:
            _append_locked(message)
        snapshot = dict(_state)
        snapshot["log"] = list(_state["log"])
    _save(snapshot)


def train_progress_snapshot() -> dict[str, Any]:
    with _lock:
        if _state:
            saved = _read_saved()
            if saved.get("job_id") and saved.get("job_id") != _state.get("job_id") and float(
                saved.get("updated_at") or 0
            ) > float(_state.get("updated_at") or 0):
                return saved
            snapshot = dict(_state)
            snapshot["log"] = list(_state.get("log") or [])
            return snapshot
    saved = _read_saved()
    if saved.get("log") or saved.get("step"):
        return _with_full_log(saved)
    parsed = parse_training_log(_training_log_text())
    return parsed or _blank()


def _step_number(line: str) -> int | None:
    match = re.match(r"צעד (\d+) מתוך (\d+)", str(line or ""))
    return int(match.group(1)) if match else None


def _with_full_log(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Restore early steps when the saved log kept only the tail."""
    log = list(snapshot.get("log") or [])
    parsed = parse_training_log(_training_log_text())
    recovered = list(parsed.get("log") or [])
    same_run = int(parsed.get("total") or 0) == int(snapshot.get("total") or 0) and int(
        parsed.get("total") or 0
    ) > 0
    if not same_run or not recovered:
        return snapshot
    merged = _merge_training_logs(log, recovered)
    if merged == log:
        return snapshot
    snapshot = dict(snapshot)
    snapshot["log"] = merged
    return snapshot


def _merge_training_logs(saved_log: list[str], recovered_log: list[str]) -> list[str]:
    saved_steps = [step for step in (_step_number(line) for line in saved_log) if step is not None]
    recovered_steps = [
        step for step in (_step_number(line) for line in recovered_log) if step is not None
    ]
    if not recovered_steps:
        return list(saved_log)
    saved_first = saved_steps[0] if saved_steps else None
    prefix: list[str] = []
    for line in recovered_log:
        step = _step_number(line)
        if step is not None and saved_first is not None and step >= saved_first:
            break
        if not prefix or prefix[-1] != line:
            prefix.append(line)
    recovered_last = max(recovered_steps)
    if saved_first is not None and recovered_last + 1 < saved_first:
        prefix.append(
            f"חסרים צעדים {recovered_last + 1}–{saved_first - 1} בקבצי הלוג. "
            "ההמשך נשמר מקובץ ההתקדמות."
        )
    merged = prefix + list(saved_log)
    return merged[-LOG_LIMIT:]


def parse_training_log(text: str) -> dict[str, Any]:
    """Rebuild the latest training block from the server log."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    start = 0
    saw_train = False
    for index, line in enumerate(lines):
        if "Starting STT Fine-Tuning" in line:
            start = index
            saw_train = True
    if not saw_train:
        for index, line in enumerate(lines):
            if line.startswith("Loading STT model"):
                start = index
    block = []
    for index, line in enumerate(lines[start:]):
        if index and (
            line.startswith("Started server process")
            or line.startswith("Waiting for application startup")
        ):
            break
        block.append(line)
    kept: list[str] = []
    latest: dict[str, Any] | None = None
    for line in block:
        matches = list(_TQDM.finditer(line))
        match = matches[-1] if matches else None
        if match:
            latest = match.groupdict() | {
                "percent": int(match.group(1)),
                "step": int(match.group(2)),
                "total": int(match.group(3)),
            }
            loss = match.group("loss")
            avg = match.group("avg")
            message = f"צעד {latest['step']} מתוך {latest['total']}"
            if loss:
                message += f" · loss {float(loss):.3f}"
            if avg:
                message += f" · ממוצע {float(avg):.3f}"
            if not kept or kept[-1] != message:
                kept.append(message)
            continue
        if any(
            token in line
            for token in (
                "Loading STT model",
                "Starting STT Fine-Tuning",
                "Dataset:",
                "Total steps:",
                "Training complete",
                "ASR train",
                "מאמן LoRA",
            )
        ):
            kept.append(line)
    if not latest and not kept:
        return {}
    snapshot = _blank()
    if latest:
        snapshot["step"] = latest["step"]
        snapshot["total"] = latest["total"]
        snapshot["percent"] = latest["percent"]
        if latest.get("loss"):
            snapshot["loss"] = float(latest["loss"])
        if latest.get("avg"):
            snapshot["avg_loss"] = float(latest["avg"])
        snapshot["elapsed_s"] = _duration_seconds(latest.get("elapsed") or "")
        snapshot["eta_s"] = _duration_seconds(latest.get("eta") or "") or None
        snapshot["message"] = kept[-1] if kept else ""
    elif kept:
        snapshot["message"] = kept[-1]
    snapshot["log"] = kept[-LOG_LIMIT:]
    return snapshot


def _duration_seconds(text: str) -> int:
    parts = [part for part in str(text or "").strip().split(":") if part]
    if not parts or not all(part.isdigit() for part in parts):
        return 0
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds


def _append_locked(message: str) -> None:
    log = list(_state.get("log") or [])
    log.append(message)
    _state["log"] = log[-LOG_LIMIT:]


def _save(snapshot: dict[str, Any]) -> None:
    try:
        PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROGRESS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PROGRESS_PATH)
    except Exception:
        pass


def parse_step_losses(log: list[Any]) -> list[dict[str, Any]]:
    """One loss point per training step, taken from the progress log lines."""
    points: dict[int, dict[str, Any]] = {}
    for line in log or []:
        match = _STEP_LOSS.match(str(line or "").strip())
        if not match:
            continue
        step = int(match.group(1))
        point: dict[str, Any] = {
            "step": step,
            "total": int(match.group(2)),
            "loss": float(match.group(3)),
        }
        if match.group(4) is not None:
            point["avg_loss"] = float(match.group(4))
        points[step] = point
    return [points[step] for step in sorted(points)]


def training_clip_count(log: list[Any]) -> int | None:
    for line in log or []:
        match = _TRAIN_CLIPS.search(str(line or ""))
        if match:
            return int(match.group(1))
    return None


def training_passes(log: list[Any]) -> int:
    for line in log or []:
        match = _TRAIN_CLIPS.search(str(line or ""))
        if match:
            return max(1, int(match.group(2)))
    return TRAIN_PASSES


def pass_loss_summary(
    points: list[dict[str, Any]],
    *,
    total: int,
    passes: int = TRAIN_PASSES,
) -> list[dict[str, Any]]:
    """Average loss and spread for each pass over the training clips."""
    passes = max(1, int(passes or TRAIN_PASSES))
    total = int(total or 0)
    if total <= 0 and points:
        total = max(int(point.get("total") or point["step"]) for point in points)
    if total <= 0:
        return []
    span = max(1, -(-total // passes))
    summary: list[dict[str, Any]] = []
    for index in range(passes):
        start = index * span + 1
        end = min(total, (index + 1) * span)
        if start > total:
            break
        values = [
            float(point["loss"])
            for point in points
            if start <= int(point["step"]) <= end
        ]
        row: dict[str, Any] = {
            "pass": index + 1,
            "start": start,
            "end": end,
            "steps": len(values),
            "complete": bool(values) and max(
                int(point["step"]) for point in points if start <= int(point["step"]) <= end
            ) >= end,
            "mean": None,
            "stdev": None,
            "high": 0,
        }
        if values:
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            row["mean"] = round(mean, 3)
            row["stdev"] = round(variance ** 0.5, 3)
            row["high"] = sum(1 for value in values if value >= HIGH_STEP_LOSS)
        summary.append(row)
    return summary


def loss_series(snapshot: dict[str, Any]) -> dict[str, Any]:
    log = list(snapshot.get("log") or [])
    points = parse_step_losses(log)
    total = int(snapshot.get("total") or 0)
    if not total and points:
        total = int(points[-1].get("total") or 0)
    passes = training_passes(log)
    return {
        "job_id": str(snapshot.get("job_id") or ""),
        "total": total,
        "passes": passes,
        "training_clips": training_clip_count(log),
        "points": points,
        "pass_summary": pass_loss_summary(points, total=total, passes=passes),
        "updated_at": snapshot.get("updated_at") or 0,
    }


def _run_path(job_id: str) -> Path:
    name = _SAFE_JOB.sub("_", str(job_id or "").strip()) or "unknown"
    return RUNS_DIR / f"{name}.json"


def archive_train_run(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    """Keep the step losses of a finished run so later runs can be compared."""
    series = loss_series(snapshot)
    if not series["job_id"] or not series["points"]:
        return None
    series["finished"] = str(snapshot.get("message") or "") == FINISHED_MESSAGE
    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        path = _run_path(series["job_id"])
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(series, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        return None
    return series


def list_train_runs(limit: int = 8) -> list[dict[str, Any]]:
    """Archived runs, newest first. Import the latest saved progress if it is missing."""
    current = train_progress_snapshot()
    if (
        current.get("job_id")
        and str(current.get("message") or "") == FINISHED_MESSAGE
        and int(current.get("step") or 0) >= int(current.get("total") or 0) > 0
        and not _run_path(str(current["job_id"])).exists()
    ):
        archive_train_run(current)
    runs: list[dict[str, Any]] = []
    if RUNS_DIR.is_dir():
        for path in RUNS_DIR.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and data.get("points"):
                runs.append(data)
    runs.sort(key=lambda row: float(row.get("updated_at") or 0), reverse=True)
    return runs[: max(1, int(limit))]


def _read_saved() -> dict[str, Any]:
    try:
        data = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _training_log_text(max_bytes: int = 8_000_000) -> str:
    """Read enough of the server log to cover the latest training run."""
    path = Path(LOG_PATH)
    if not path.exists():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            text = handle.read().decode("utf-8", errors="replace")
    except Exception:
        return ""
    start = text.rfind("Starting STT Fine-Tuning")
    if start < 0:
        start = text.rfind("Loading STT model")
    return text[start:] if start >= 0 else text
