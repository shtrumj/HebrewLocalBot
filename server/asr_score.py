"""Score the active ASR model against gold corrections that changed a lot."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from server.config import ROOT

logger = logging.getLogger(__name__)

SCORE_PATH = ROOT / "data" / "asr_model_score.json"
EVAL_PATH = ROOT / "data" / "asr_eval_calls.json"
GOLD_PATH = ROOT / "data" / "asr_gold_calls.json"
PROBE_LIMIT = 6
MAX_PROBE_SECONDS = 30.0
_score_lock = threading.Lock()
_score_thread: Optional[threading.Thread] = None


_DIGIT_WORDS = {
    "אפס": "0",
    "אחת": "1",
    "אחד": "1",
    "שתיים": "2",
    "שתים": "2",
    "שניים": "2",
    "שני": "2",
    "שלוש": "3",
    "שלושה": "3",
    "ארבע": "4",
    "ארבעה": "4",
    "חמש": "5",
    "חמישה": "5",
    "שש": "6",
    "שישה": "6",
    "שבע": "7",
    "שבעה": "7",
    "שמונה": "8",
    "תשע": "9",
    "תשעה": "9",
}


def fold_spoken_digits(text: str) -> str:
    """Treat a run of spoken digit words as the same number the gold text wrote."""
    from server.corrections import canonical_gold_text

    tokens = canonical_gold_text(text).split()
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if not run:
            return
        beside_digits = bool(out) and out[-1][-1:].isdigit()
        if len(run) >= 2 or beside_digits:
            out.append("".join(_DIGIT_WORDS[word] for word in run))
        else:
            out.extend(run)
        run.clear()

    for token in tokens:
        key = re.sub(r"[^\w\u0590-\u05FF]+", "", token, flags=re.UNICODE)
        if key in _DIGIT_WORDS:
            run.append(key)
            continue
        flush()
        out.append(token)
    flush()
    return " ".join(out)


def _letters(text: str) -> str:
    cleaned = re.sub(r"[\u0591-\u05c7]", "", fold_spoken_digits(text))
    return re.sub(r"[^\w\u0590-\u05FF]+", "", cleaned, flags=re.UNICODE)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def text_match_score(left: str, right: str) -> float:
    """0–100. 100 means the two strings are the same after light cleanup."""
    a = _letters(left)
    b = _letters(right)
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    cer = dist / max(len(a), len(b))
    return round(max(0.0, 100.0 * (1.0 - cer)), 1)


def is_significant_correction(before: str, after: str) -> bool:
    a = _letters(before)
    b = _letters(after)
    if len(a) < 4 or len(b) < 4 or a == b:
        return False
    return text_match_score(before, after) < 88.0


def _clip_seconds(row: dict[str, Any]) -> float:
    return max(0.0, float(row.get("t1") or 0.0) - float(row.get("t0") or 0.0))


def load_eval_calls() -> list[str]:
    if not EVAL_PATH.exists():
        return []
    try:
        data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("could not read eval calls", exc_info=True)
        return []
    calls = data.get("calls") if isinstance(data, dict) else data
    out: list[str] = []
    for item in calls or []:
        call_id = str(item or "").strip()
        if call_id and call_id not in out:
            out.append(call_id)
    return out


def save_eval_calls(calls: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in calls:
        call_id = str(item or "").strip()
        if call_id and call_id not in cleaned:
            cleaned.append(call_id)
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = EVAL_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"calls": cleaned}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(EVAL_PATH)
    return cleaned


def _load_call_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("could not read call list %s", path, exc_info=True)
        return []
    calls = data.get("calls") if isinstance(data, dict) else data
    out: list[str] = []
    for item in calls or []:
        call_id = str(item or "").strip()
        if call_id and call_id not in out:
            out.append(call_id)
    return out


def _save_call_list(path: Path, calls: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in calls:
        call_id = str(item or "").strip()
        if call_id and call_id not in cleaned:
            cleaned.append(call_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"calls": cleaned}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return cleaned


def load_gold_calls() -> list[str]:
    """Calls a person marked as verified. They are scored, and not trained on."""
    return _load_call_list(GOLD_PATH)


def save_gold_calls(calls: list[str]) -> list[str]:
    return _save_call_list(GOLD_PATH, calls)


def is_gold_call(call_id: str) -> bool:
    return str(call_id or "").strip() in set(load_gold_calls())


def set_gold_call(call_id: str, enabled: bool) -> list[str]:
    call_id = str(call_id or "").strip()
    calls = load_gold_calls()
    if not call_id:
        return calls
    if enabled and call_id not in calls:
        calls.append(call_id)
    if not enabled:
        calls = [item for item in calls if item != call_id]
    return save_gold_calls(calls)


def set_eval_call(call_id: str, enabled: bool) -> list[str]:
    call_id = str(call_id or "").strip()
    calls = load_eval_calls()
    if not call_id:
        return calls
    if enabled and call_id not in calls:
        calls.append(call_id)
    if not enabled:
        calls = [item for item in calls if item != call_id]
    return save_eval_calls(calls)


def call_correction_benchmark(call_id: str, path=None) -> dict[str, Any]:
    """Score the transcript from before the user's correction against the gold text."""
    from server.corrections import list_corrections

    turns: list[dict[str, Any]] = []
    before_parts: list[str] = []
    after_parts: list[str] = []
    for row in list_corrections(call_id=call_id, limit=1000, path=path):
        if str(row.get("status") or "") == "silence":
            before = str(row.get("before_text") or "")
            after = ""
        else:
            before = str(row.get("before_text") or "")
            after = str(row.get("after_text") or "")
        if not before and not after:
            continue
        before_parts.append(before)
        after_parts.append(after)
        turns.append(
            {
                "id": row.get("id") or "",
                "speaker": row.get("speaker") or "",
                "t0": row.get("t0"),
                "t1": row.get("t1"),
                "before": before,
                "after": after,
                "before_score": text_match_score(before, after),
            }
        )
    turns.sort(key=lambda item: float(item.get("t0") or 0.0))
    before_score = text_match_score(" ".join(before_parts), " ".join(after_parts)) if turns else None
    full_score = _full_call_before_score(call_id, turns)
    if full_score is None:
        full_score = before_score
    return {
        "call_id": call_id,
        "enabled": call_id in load_eval_calls(),
        "gold": call_id in load_gold_calls(),
        "turns": turns,
        "before_score": before_score,
        "full_score": full_score,
        "corrections": len(turns),
    }


def _full_call_before_score(call_id: str, turns: list[dict[str, Any]]) -> float | None:
    """Score the whole saved transcript as it was before these corrections."""
    if not turns:
        return None
    try:
        from server.voice_catalog import load_segments

        segments = load_segments(call_id)
    except Exception:
        logger.debug("could not load segments for call benchmark", exc_info=True)
        return None
    if not segments:
        return None
    used: set[int] = set()
    before_parts: list[str] = []
    after_parts: list[str] = []
    for seg in segments:
        text = str(seg.get("text") or "")
        after_parts.append(text)
        speaker = str(seg.get("speaker") or "")
        t0 = float(seg.get("t0") or 0.0)
        replaced = text
        for index, turn in enumerate(turns):
            if index in used:
                continue
            turn_speaker = str(turn.get("speaker") or "")
            if turn_speaker and speaker and turn_speaker != speaker:
                continue
            after = str(turn.get("after") or "").strip().lstrip("\u202a\u202b\u202c\u202d\u202e")
            current = text.strip().lstrip("\u202a\u202b\u202c\u202d\u202e")
            close = abs(float(turn.get("t0") or 0.0) - t0) < 0.8
            if close or (after and current == after):
                replaced = str(turn.get("before") or "")
                used.add(index)
                break
        before_parts.append(replaced)
    if not used:
        return text_match_score(
            " ".join(str(turn.get("before") or "") for turn in turns),
            " ".join(after_parts),
        )
    return text_match_score(" ".join(before_parts), " ".join(after_parts))


def select_gold_rows(path=None) -> list[dict[str, Any]]:
    """Every saved correction on calls marked as a verified gold standard."""
    from server.corrections import _clip_full_path, list_corrections

    if not load_gold_calls():
        return []
    rows: list[dict[str, Any]] = []
    for call_id in load_gold_calls():
        for row in list_corrections(call_id=call_id, limit=1000, path=path):
            if str(row.get("status") or "") == "silence":
                continue
            clip = _clip_full_path(str(row.get("clip_path") or ""))
            if clip is None or not clip.exists():
                continue
            if not str(row.get("after_text") or "").strip():
                continue
            rows.append(row)
    return rows


def select_eval_rows(path=None) -> list[dict[str, Any]]:
    """Gold clips of calls the user added to the check after training."""
    from server.corrections import _clip_full_path, list_corrections

    wanted = set(load_eval_calls())
    if not wanted:
        return []
    rows: list[dict[str, Any]] = []
    for call_id in load_eval_calls():
        for row in list_corrections(call_id=call_id, limit=1000, path=path):
            if str(row.get("status") or "") == "silence":
                continue
            clip = _clip_full_path(str(row.get("clip_path") or ""))
            if clip is None or not clip.exists():
                continue
            if not str(row.get("after_text") or "").strip():
                continue
            rows.append(row)
    return rows


def select_probe_rows(limit: int = PROBE_LIMIT, path=None) -> list[dict[str, Any]]:
    """Short clips whose gold text moved far from the original transcript."""
    from server.corrections import _clip_full_path, list_corrections

    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for row in list_corrections(limit=1000, path=path):
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        if not is_significant_correction(before, after):
            continue
        seconds = _clip_seconds(row)
        if seconds < 0.4 or seconds > MAX_PROBE_SECONDS:
            continue
        clip = _clip_full_path(str(row.get("clip_path") or ""))
        if clip is None or not clip.exists():
            continue
        # Approved gold first, then the largest rewrite.
        approved_rank = 0 if str(row.get("status") or "") == "approved" else 1
        ranked.append((approved_rank, text_match_score(before, after), row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [row for _rank, _score, row in ranked[: max(1, limit)]]


def load_score_report() -> dict[str, Any] | None:
    if not SCORE_PATH.exists():
        return None
    try:
        data = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("could not read ASR score report", exc_info=True)
        return None
    return data if isinstance(data, dict) else None


def score_busy() -> bool:
    return _score_thread is not None and _score_thread.is_alive()


def _history_path() -> Path:
    return SCORE_PATH.with_name("asr_score_history.json")


def _score_point(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not report or report.get("model_score") is None:
        return None
    measured_at = str(report.get("measured_at") or "").strip()
    if not measured_at:
        return None
    adapter = str(report.get("adapter") or "")
    return {
        "t": measured_at,
        "model_score": report.get("model_score"),
        "old_score": report.get("old_score"),
        "gain": report.get("gain"),
        "measured": int(report.get("measured") or 0),
        "adapter": Path(adapter).name,
    }


def _read_score_history() -> list[dict[str, Any]]:
    path = _history_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.debug("could not read ASR score history", exc_info=True)
        return []
    rows = data.get("scores") if isinstance(data, dict) else None
    return [row for row in rows or [] if isinstance(row, dict) and row.get("t")]


def _write_score_history(points: list[dict[str, Any]]) -> None:
    path = _history_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"scores": points}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def record_score_history(report: dict[str, Any]) -> None:
    """Keep each model measurement. The latest report file stays a single snapshot."""
    point = _score_point(report)
    if point is None:
        return
    points = _read_score_history()
    if any(str(row.get("t")) == point["t"] for row in points):
        return
    points.append(point)
    points.sort(key=lambda row: str(row.get("t") or ""))
    _write_score_history(points)


def load_score_history() -> list[dict[str, Any]]:
    points = _read_score_history()
    if points:
        return points
    seeded = _score_point(load_score_report())
    if seeded is None:
        return []
    _write_score_history([seeded])
    return [seeded]


def training_history(path=None) -> dict[str, Any]:
    """Gold clips by day, finished trainings, and model scores."""
    from server.db import connect

    clips: list[dict[str, Any]] = []
    trains: list[dict[str, Any]] = []
    try:
        with connect(path) as conn:
            rows = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n
                FROM asr_corrections
                GROUP BY day
                ORDER BY day
                """
            ).fetchall()
            total = 0
            for row in rows:
                day = str(row["day"] or "")
                if len(day) < 10:
                    continue
                added = int(row["n"] or 0)
                total += added
                clips.append({"t": day, "added": added, "total": total})
            jobs = conn.execute(
                """
                SELECT correction_count, adapter_path, updated_at, created_at
                FROM asr_train_jobs
                WHERE status = 'done'
                ORDER BY created_at
                """
            ).fetchall()
            for job in jobs:
                adapter = str(job["adapter_path"] or "")
                trains.append(
                    {
                        "t": str(job["updated_at"] or job["created_at"] or ""),
                        "clips": int(job["correction_count"] or 0),
                        "adapter": Path(adapter).name,
                    }
                )
    except Exception:
        logger.debug("could not read training history", exc_info=True)
    return {"clips": clips, "trains": trains, "scores": load_score_history()}


def _save_report(report: dict[str, Any]) -> None:
    SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCORE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SCORE_PATH)
    record_score_history(report)


def _snip(text: str, limit: int = 90) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def measure_active_model(path=None) -> dict[str, Any]:
    from server.asr_train.inference import active_adapter_path, transcribe_with_active_model
    from server.corrections import _clip_full_path

    gold_calls = load_gold_calls()
    verified = bool(gold_calls)
    if verified:
        probes = select_gold_rows(path=path)
    else:
        probes = select_probe_rows(path=path)
        seen = {str(row.get("id") or "") for row in probes}
        for row in select_eval_rows(path=path):
            row_id = str(row.get("id") or "")
            if row_id and row_id in seen:
                continue
            probes.append(row)
            if row_id:
                seen.add(row_id)
    samples: list[dict[str, Any]] = []
    old_scores: list[float] = []
    model_scores: list[float] = []
    for row in probes:
        clip = _clip_full_path(str(row.get("clip_path") or ""))
        if clip is None:
            continue
        try:
            decoded = transcribe_with_active_model(str(clip), language="he")
        except Exception:
            logger.exception("ASR score decode failed for %s", row.get("id"))
            continue
        hypothesis = str((decoded or {}).get("text") or "").strip()
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        old_score = text_match_score(before, after)
        model_score = text_match_score(hypothesis, after)
        old_scores.append(old_score)
        model_scores.append(model_score)
        samples.append(
            {
                "id": row.get("id") or "",
                "call_id": row.get("call_id") or "",
                "before": _snip(before),
                "after": _snip(after),
                "model_text": _snip(hypothesis),
                "old_score": old_score,
                "model_score": model_score,
                "gain": round(model_score - old_score, 1),
                "eval": str(row.get("call_id") or "") in set(load_eval_calls()),
                "gold": str(row.get("call_id") or "") in set(gold_calls),
            }
        )
    old_mean = _mean(old_scores)
    model_mean = _mean(model_scores)
    gain = None
    if old_mean is not None and model_mean is not None:
        gain = round(model_mean - old_mean, 1)
    improved = sum(1 for sample in samples if sample["gain"] >= 1)
    report = {
        "measured": len(samples),
        "old_score": old_mean,
        "model_score": model_mean,
        "gain": gain,
        "improved": improved,
        "regressed": sum(1 for sample in samples if sample["gain"] <= -1),
        "samples": samples,
        "eval_calls": load_eval_calls(),
        "gold_calls": gold_calls,
        "verified": verified,
        "adapter": active_adapter_path(),
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "message": ""
        if samples
        else (
            "אין תיקונים בשיחות תקן הזהב."
            if verified
            else "אין קטעים קצרים עם תיקון משמעותי למדידה."
        ),
    }
    _save_report(report)
    return report


def start_score_job() -> dict[str, Any]:
    if score_busy():
        raise RuntimeError("מדידה כבר רצה")
    try:
        from server.asr_train.train import training_busy
        from server.live_calls import live_hub

        if training_busy():
            raise RuntimeError("אימון רץ עכשיו — המדידה תחכה")
        if any((call.get("status") or "") == "live" for call in live_hub.list_calls()):
            raise RuntimeError("יש שיחה חיה — המדידה תחכה עד שהקו פנוי")
    except RuntimeError:
        raise
    except Exception:
        logger.debug("could not check live calls before ASR score", exc_info=True)

    def runner() -> None:
        try:
            measure_active_model()
        except Exception:
            logger.exception("ASR score job failed")
            _save_report(
                {
                    "measured": 0,
                    "old_score": None,
                    "model_score": None,
                    "gain": None,
                    "improved": 0,
                    "regressed": 0,
                    "samples": [],
                    "adapter": "",
                    "measured_at": datetime.now(timezone.utc).isoformat(),
                    "message": "המדידה נכשלה.",
                }
            )

    global _score_thread
    with _score_lock:
        if score_busy():
            raise RuntimeError("מדידה כבר רצה")
        _score_thread = threading.Thread(target=runner, name="asr-score", daemon=True)
        _score_thread.start()
    return {"busy": True, "report": load_score_report()}
