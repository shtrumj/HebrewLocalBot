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
# A new adapter replaces the active model only when its gain is clear of noise.
MIN_ACTIVATION_GAIN = 0.5
MIN_ACTIVATION_CONFIDENCE = 0.8
_BOOTSTRAP_ROUNDS = 2000
GOLD_BLOCKED_MESSAGE = (
    "המודל הפעיל אומן על השיחה הזו, ולכן אי אפשר להוסיף אותה לתקן הזהב. "
    "בחר שיחה שעדיין לא נכנסה לאימון."
)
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


# English letter names as Hebrew transcripts spell them. "איי" stands for both I and A.
_LETTER_NAMES = {
    "איי": "ia", "בי": "b", "סי": "c", "די": "d", "אי": "e", "אף": "f",
    "ג'י": "g", "גי": "g",
    "אייץ'": "h", "אייץ": "h", "אייטש": "h", "איץ'": "h", "הייץ'": "h", "אייצ'": "h",
    "ג'יי": "j", "גיי": "j", "קיי": "k", "קי": "k", "אל": "l", "אם": "m", "אן": "n",
    "או": "o", "פי": "p", "קיו": "q", "אר": "r", "אס": "s", "טי": "t", "יו": "u",
    "וי": "v", "ווי": "v",
    "דאבליו": "w", "דבליו": "w", "דאבלייו": "w", "דבלייו": "w", "דאבל-יו": "w",
    "איקס": "x", "אקס": "x", "וואי": "y", "ואי": "y",
    "זי": "z", "זד": "z", "זט": "z",
}
# Letter names that are also everyday Hebrew words.
_COMMON_WORDS = {"או", "אם", "אף", "אל", "אי", "איי", "די", "פי", "בי"}
_GERESH = "'׳’‘`"
_HEBREW_WORD = re.compile(rf"(?:דא?בל[\s\-]*יו(?![\u05d0-\u05ea])|[\u05d0-\u05ea]+(?:[{_GERESH}][\u05d0-\u05ea]*)?)")
_NAME_GAP = re.compile(r"[\s,.\-–]*")
_LATIN_RUN = re.compile(
    rf"(?<![A-Za-z0-9{_GERESH}])[A-Za-z](?:(?:\s*[.\-–]\s*|,?\s+)[A-Za-z](?![A-Za-z0-9{_GERESH}]))+"
)
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_MAX_SPELL_RUN = 16


def _join_latin_run(match: re.Match) -> str:
    return "".join(_LATIN_WORD.findall(match.group()))


def _score_text(text: str) -> str:
    from server.corrections import canonical_gold_text

    cleaned = canonical_gold_text(text).replace("\u05be", " ")
    cleaned = re.sub(r"[\u0591-\u05c7]", "", cleaned).lower()
    # "אההההה" and "אהה" are the same hesitation.
    cleaned = re.sub(r"([א-ת])\1{2,}", r"\1\1", cleaned)
    return _LATIN_RUN.sub(_join_latin_run, cleaned)


def _latin_targets(text: str) -> list[str]:
    """Latin words, plus neighbors joined, since one spelled run may cover several."""
    words = list(_LATIN_WORD.finditer(text))
    targets: dict[str, None] = {}
    for i, word in enumerate(words):
        joined = word.group()
        for j in range(i, min(i + 3, len(words))):
            if j > i:
                if not _NAME_GAP.fullmatch(text, words[j - 1].end(), words[j].start()):
                    break
                joined += words[j].group()
            if 2 <= len(joined) <= _MAX_SPELL_RUN:
                targets[joined] = None
    return list(targets)


def _align_letters(names: list[str], target: str) -> tuple[int, str]:
    """Edit distance between spoken letter names and Latin letters, resolving ambiguous names."""
    n, m = len(names), len(target)
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if target[j - 1] in names[i - 1] else 1
            dist[i][j] = min(dist[i - 1][j - 1] + cost, dist[i - 1][j] + 1, dist[i][j - 1] + 1)
    out: list[str] = []
    i, j = n, m
    while i > 0:
        options = names[i - 1]
        if j > 0 and target[j - 1] in options and dist[i][j] == dist[i - 1][j - 1]:
            out.append(target[j - 1])
            i, j = i - 1, j - 1
        elif j > 0 and dist[i][j] == dist[i - 1][j - 1] + 1:
            out.append(options[0])
            i, j = i - 1, j - 1
        elif dist[i][j] == dist[i - 1][j] + 1:
            out.append(options[0])
            i -= 1
        else:
            j -= 1
    return dist[n][m], "".join(reversed(out))


def _best_spelling(run: list[str], targets: list[str]) -> tuple[int, str] | None:
    names = [_LETTER_NAMES[word] for word in run]
    n = len(names)
    loose = n >= 3 or any(word not in _COMMON_WORDS for word in run)
    best: tuple[int, str] | None = None
    for target in targets:
        m = len(target)
        limit = min(n, m) // 2 if loose else 0
        if abs(n - m) > limit:
            continue
        d, letters = _align_letters(names, target)
        if d <= limit:
            gain = n + m - 3 * d
            if best is None or gain > best[0]:
                best = (gain, letters)
    return best


def _fold_run(run: list[str], targets: list[str]) -> list[tuple[int, int, str]]:
    """Pick the non-overlapping spans of a run that read as Latin letters."""
    n = len(run)
    # best[i] = (gain, spans) for run[:i]
    best: list[tuple[int, list[tuple[int, int, str]]]] = [(0, [])]
    for end in range(1, n + 1):
        choice = best[end - 1]
        for start in range(max(0, end - _MAX_SPELL_RUN), end - 1):
            found = _best_spelling(run[start:end], targets)
            if found and best[start][0] + found[0] > choice[0]:
                choice = (best[start][0] + found[0], best[start][1] + [(start, end, found[1])])
        best.append(choice)
    return best[n][1]


def _fold_letter_names(text: str, targets: list[str]) -> str:
    runs: list[list[tuple[int, int, str]]] = [[]]
    for match in _HEBREW_WORD.finditer(text):
        word = re.sub(f"[{_GERESH}]", "'", match.group())
        if word.startswith("ד") and word.endswith("יו") and word not in _LETTER_NAMES:
            word = "דאבל-יו"
        run = runs[-1]
        if word not in _LETTER_NAMES:
            if run:
                runs.append([])
            continue
        if run and not _NAME_GAP.fullmatch(text, run[-1][1], match.start()):
            run = []
            runs.append(run)
        run.append((match.start(), match.end(), word))

    pieces: list[str] = []
    pos = 0
    for run in runs:
        if len(run) < 2:
            continue
        for start, end, letters in _fold_run([w for _, _, w in run], targets):
            pieces += [text[pos:run[start][0]], f" {letters} "]
            pos = run[end - 1][1]
    pieces.append(text[pos:])
    return "".join(pieces)


def _comparable(left: str, right: str) -> tuple[str, str]:
    """Normalize both sides so "s.u.p.p", "S U P P" and "אס יו פי פי" read the same.

    Hebrew letter names are folded only where they match Latin letters in the pair,
    so ordinary Hebrew such as "או אם" is left alone.
    """
    from server.asr_numbers import fold_numbers

    a, b = fold_numbers(_score_text(left), _score_text(right))
    a, b = fold_spoken_digits(a), fold_spoken_digits(b)
    targets = list(dict.fromkeys(_latin_targets(a) + _latin_targets(b)))
    if not targets:
        return a, b
    return _fold_letter_names(a, targets), _fold_letter_names(b, targets)


def _letters(text: str) -> str:
    return re.sub(r"[^\w\u0590-\u05FF]+", "", text, flags=re.UNICODE)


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
    a, b = map(_letters, _comparable(left, right))
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    dist = _levenshtein(a, b)
    cer = dist / max(len(a), len(b))
    return round(max(0.0, 100.0 * (1.0 - cer)), 1)


def is_significant_correction(before: str, after: str) -> bool:
    a, b = map(_letters, _comparable(before, after))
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


class GoldCallBlocked(ValueError):
    """The active model trained on this call, so scoring on it would be biased."""


def gold_block_reason(call_id: str) -> str:
    from server.asr_train import inference

    call_id = str(call_id or "").strip()
    if call_id and call_id in inference.trained_calls(inference.active_adapter_path()):
        return GOLD_BLOCKED_MESSAGE
    return ""


def set_gold_call(call_id: str, enabled: bool) -> list[str]:
    call_id = str(call_id or "").strip()
    calls = load_gold_calls()
    if not call_id:
        return calls
    if enabled and call_id not in calls:
        reason = gold_block_reason(call_id)
        if reason:
            raise GoldCallBlocked(reason)
        calls.append(call_id)
    if not enabled:
        calls = [item for item in calls if item != call_id]
    return save_gold_calls(calls)


def _hold_path() -> Path:
    return GOLD_PATH.with_name("asr_train_hold.json")


def load_held_calls() -> list[str]:
    """Calls whose clips stay out of training until each one is reviewed."""
    return _load_call_list(_hold_path())


def save_held_calls(calls: list[str]) -> list[str]:
    return _save_call_list(_hold_path(), calls)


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
    gold = call_id in load_gold_calls()
    return {
        "call_id": call_id,
        "enabled": call_id in load_eval_calls(),
        "gold": gold,
        "gold_blocked": "" if gold else gold_block_reason(call_id),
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
    """Saved corrections on calls marked as a verified gold standard."""
    from server.asr_train.quality import MIN_SECONDS
    from server.corrections import _clip_full_path, _wav_seconds, list_corrections

    if not load_gold_calls():
        return []
    from server.asr_review import ignored_clip_ids

    ignored = ignored_clip_ids()
    rows: list[dict[str, Any]] = []
    for call_id in load_gold_calls():
        for row in list_corrections(call_id=call_id, limit=1000, path=path):
            if str(row.get("status") or "") == "silence" or str(row.get("id") or "") in ignored:
                continue
            clip = _clip_full_path(str(row.get("clip_path") or ""))
            if clip is None or not clip.exists():
                continue
            if not str(row.get("after_text") or "").strip():
                continue
            # Production decoding skips windows this short, and training drops them.
            if 0 < (_wav_seconds(clip) or _clip_seconds(row)) < MIN_SECONDS:
                continue
            rows.append(row)
    return rows


def select_eval_rows(path=None) -> list[dict[str, Any]]:
    """Gold clips of calls the user added to the check after training."""
    from server.corrections import _clip_full_path, list_corrections

    wanted = set(load_eval_calls())
    if not wanted:
        return []
    from server.asr_review import ignored_clip_ids

    ignored = ignored_clip_ids()
    rows: list[dict[str, Any]] = []
    for call_id in load_eval_calls():
        for row in list_corrections(call_id=call_id, limit=1000, path=path):
            if str(row.get("status") or "") == "silence" or str(row.get("id") or "") in ignored:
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

    from server.asr_review import ignored_clip_ids

    ignored = ignored_clip_ids()
    ranked: list[tuple[float, int, dict[str, Any]]] = []
    for row in list_corrections(limit=1000, path=path):
        if str(row.get("id") or "") in ignored:
            continue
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
    point = {
        "t": measured_at,
        "model_score": report.get("model_score"),
        "old_score": report.get("old_score"),
        "gain": report.get("gain"),
        "measured": int(report.get("measured") or 0),
        "adapter": Path(adapter).name,
    }
    if report.get("baseline"):
        point["baseline"] = report["baseline"]
        point["wer"] = report.get("wer")
        if report.get("rejected"):
            point["rejected"] = True
    return point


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


_SPELLING = {"איזשהי": "איזושהי", "שנייה": "שניה", "אוקי": "אוקיי"}


def _word_key(word: str) -> str:
    word = _SPELLING.get(word, word)
    # Full and partial spellings (אליי/אלי, בוודאי/בודאי) sound the same.
    return re.sub(r"([וי])\1", r"\1", word)


def _words(text: str) -> list[str]:
    return [_word_key(w) for w in (re.sub(r"[^\w]+", "", t) for t in text.split()) if w]


def word_errors(hypothesis: str, reference: str) -> tuple[int, int]:
    hyp, ref = map(_words, _comparable(hypothesis, reference))
    return _levenshtein(ref, hyp), len(ref)


def _wer(pairs: list[tuple[str, str]]) -> float | None:
    errors = total = 0
    for hyp, ref in pairs:
        e, n = word_errors(hyp, ref)
        errors += e
        total += n
    return round(100.0 * errors / total, 1) if total else None


def _weighted(scores: list[float], seconds: list[float]) -> float | None:
    total = sum(seconds)
    if total <= 0:
        return _mean(scores)
    return round(sum(s * w for s, w in zip(scores, seconds)) / total, 1)


class DecodeCache:
    """Full decoded text per clip for one model. ``""`` is the base model."""

    def __init__(self, adapter: str = "") -> None:
        from server.asr_train.inference import EvalDecoder
        from server.asr_train.quality import read_json
        from server.config import MODEL

        self.adapter = adapter
        name = Path(adapter).name if adapter else "base-" + MODEL.replace("/", "--")
        self.path = SCORE_PATH.with_name("asr_decodes") / f"{name}.json"
        self.data = read_json(self.path)
        self.decoder = EvalDecoder(adapter)
        self.dirty = 0

    def get(self, clip: Path, key: str) -> str:
        if key in self.data:
            return self.data[key]
        text = self.decoder(str(clip))
        self.data[key] = text
        self.dirty += 1
        if self.dirty >= 20:
            self.save()
        return text

    def save(self) -> None:
        from server.asr_train.quality import write_json

        if self.dirty:
            write_json(self.path, self.data)
            self.dirty = 0

    def close(self) -> None:
        self.save()
        self.decoder = None


def _decode_all(adapter: str, clips: list[tuple[Path, str]], *, strict: bool) -> dict[str, str]:
    cache = DecodeCache(adapter)
    out: dict[str, str] = {}
    try:
        for clip, key in clips:
            try:
                out[key] = cache.get(clip, key)
            except Exception:
                if strict or not adapter:
                    raise
                logger.exception("ASR score decode failed for %s", clip)
    finally:
        cache.close()
    return out


def _compare(
    current: dict[str, float], other: str, refs: dict[str, str], calls: dict[str, str] | None = None
) -> dict[str, Any] | None:
    """Compare on clips both models decoded, scoring both against today's text."""
    from server.asr_train.inference import trained_calls

    data = DecodeCache(other).data
    seen = trained_calls(other) if calls else set()
    shared = [k for k in current if k in data and (calls or {}).get(k) not in seen]
    if not shared:
        return None
    now = sum(current[k] for k in shared) / len(shared)
    then = sum(text_match_score(data[k], refs[k]) for k in shared) / len(shared)
    return {
        "adapter": Path(other).name,
        "shared": len(shared),
        "previous_score": round(then, 1),
        "model_score": round(now, 1),
        "delta": round(now - then, 1),
    }


def _previous_adapter(adapter: str) -> str:
    name = Path(adapter).name
    for point in reversed(_read_score_history()):
        other = str(point.get("adapter") or "")
        if point.get("rejected"):
            continue
        if other and other != name and (SCORE_PATH.with_name("asr_decodes") / f"{other}.json").exists():
            return other
    return ""


def _probe_rows(path=None) -> tuple[list[dict[str, Any]], list[str]]:
    gold_calls = load_gold_calls()
    if gold_calls:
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
    return probes, gold_calls


def _unseen_clips(clips, gold_calls, *adapters: str):
    """Drop gold clips of calls any of these adapters trained on."""
    from server.asr_train.inference import trained_calls

    if not gold_calls:
        return clips, gold_calls, []
    seen: set[str] = set()
    for adapter in adapters:
        seen |= trained_calls(adapter)
    leaked = [c for c in gold_calls if c in seen]
    if not leaked:
        return clips, gold_calls, []
    kept = [item for item in clips if str(item[0].get("call_id") or "") not in seen]
    return kept, [c for c in gold_calls if c not in seen], leaked


def gain_confidence(deltas: list[float]) -> dict[str, float]:
    """Paired bootstrap over clips: how sure we are that the mean gain is real."""
    import numpy as np

    values = np.asarray(deltas, dtype=np.float64)
    if not values.size:
        return {"confidence": 0.0, "low": 0.0, "high": 0.0}
    rng = np.random.default_rng(3407)
    means = np.empty(_BOOTSTRAP_ROUNDS)
    for i in range(_BOOTSTRAP_ROUNDS):
        means[i] = values[rng.integers(0, values.size, values.size)].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "confidence": round(float((means > 0).mean()), 3),
        "low": round(float(low), 2),
        "high": round(float(high), 2),
    }


def judge_gain(new: list[float], old: list[float]) -> dict[str, Any]:
    deltas = [a - b for a, b in zip(new, old)]
    delta = sum(deltas) / len(deltas)
    stats = gain_confidence(deltas)
    if delta <= 0:
        verdict = "not_better"
    elif delta < MIN_ACTIVATION_GAIN or stats["confidence"] < MIN_ACTIVATION_CONFIDENCE:
        verdict = "within_noise"
    else:
        verdict = "better"
    return {
        "candidate_score": round(sum(new) / len(new), 1),
        "against_score": round(sum(old) / len(old), 1),
        "delta": round(delta, 2),
        "measured": len(deltas),
        "verdict": verdict,
        "confidence": stats["confidence"],
        "delta_low": stats["low"],
        "delta_high": stats["high"],
        "min_gain": MIN_ACTIVATION_GAIN,
    }


def _clips(probes: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Path, str]]:
    from server.asr_train.quality import clip_digest
    from server.corrections import _clip_full_path

    out = []
    for row in probes:
        clip = _clip_full_path(str(row.get("clip_path") or ""))
        if clip is not None and clip.exists():
            out.append((row, clip, f"{row.get('id') or ''}:{clip_digest(clip)}"))
    return out


def _build_report(adapter, clips, gold_calls, decoded, base, previous="", leaked=()) -> dict[str, Any]:
    from server.corrections import _wav_seconds

    eval_calls = load_eval_calls()
    samples, old_scores, model_scores, hist_scores, seconds = [], [], [], [], []
    model_pairs, base_pairs = [], []
    current: dict[str, float] = {}
    refs: dict[str, str] = {}
    calls: dict[str, str] = {}
    for row, clip, key in clips:
        if key not in decoded or key not in base:
            continue
        hypothesis, base_text = decoded[key], base[key]
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        call_id = str(row.get("call_id") or "")
        old_score = text_match_score(base_text, after)
        model_score = text_match_score(hypothesis, after)
        hist_score = text_match_score(before, after)
        old_scores.append(old_score)
        model_scores.append(model_score)
        hist_scores.append(hist_score)
        seconds.append(_wav_seconds(clip) or _clip_seconds(row))
        model_pairs.append((hypothesis, after))
        base_pairs.append((base_text, after))
        current[key], refs[key], calls[key] = model_score, after, call_id
        samples.append(
            {
                "id": row.get("id") or "",
                "call_id": call_id,
                "before": _snip(before),
                "base_text": _snip(base_text),
                "after": _snip(after),
                "model_text": _snip(hypothesis),
                "old_score": old_score,
                "historical_score": hist_score,
                "model_score": model_score,
                "gain": round(model_score - old_score, 1),
                "eval": call_id in eval_calls,
                "gold": call_id in gold_calls,
            }
        )
    old_mean, model_mean = _mean(old_scores), _mean(model_scores)
    previous = previous or (_previous_adapter(adapter) if adapter else "")
    return {
        "measured": len(samples),
        "baseline": "base_model",
        "old_score": old_mean,
        "historical_score": _mean(hist_scores),
        "model_score": model_mean,
        "gain": None if old_mean is None or model_mean is None else round(model_mean - old_mean, 1),
        "weighted_score": _weighted(model_scores, seconds),
        "base_weighted_score": _weighted(old_scores, seconds),
        "wer": _wer(model_pairs),
        "base_wer": _wer(base_pairs),
        "comparison": _compare(current, previous, refs, calls if gold_calls else None) if previous else None,
        "excluded_calls": list(leaked),
        "improved": sum(1 for s in samples if s["gain"] >= 1),
        "regressed": sum(1 for s in samples if s["gain"] <= -1),
        "samples": samples,
        "eval_calls": eval_calls,
        "gold_calls": gold_calls,
        "verified": bool(gold_calls or leaked),
        "adapter": adapter,
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "message": ""
        if samples
        else (
            "המודל אומן על כל שיחות תקן הזהב. הוסף לתקן שיחות חדשות."
            if leaked and not gold_calls
            else "אין תיקונים בשיחות תקן הזהב."
            if gold_calls
            else "אין קטעים קצרים עם תיקון משמעותי למדידה."
        ),
    }


def measure_active_model(path=None) -> dict[str, Any]:
    from server.asr_train.inference import active_adapter_path

    probes, gold_calls = _probe_rows(path)
    adapter = active_adapter_path()
    clips, gold_calls, leaked = _unseen_clips(_clips(probes), gold_calls, adapter)
    pairs = [(clip, key) for _, clip, key in clips]
    base = _decode_all("", pairs, strict=False)
    decoded = _decode_all(adapter, pairs, strict=False) if adapter else base
    report = _build_report(adapter, clips, gold_calls, decoded, base, leaked=leaked)
    earlier = (load_score_report() or {}).get("decision")
    if earlier:
        report["decision"] = earlier
    _save_report(report)
    return report


def evaluate_candidate(candidate: str, path=None, *, activate: bool = True) -> dict[str, Any]:
    """Activate ``candidate`` only when it clearly beats the active model on the same clips.

    With ``activate=False`` the comparison is only recorded.
    """
    from server.asr_train import inference

    active = inference.active_adapter_path()
    decision: dict[str, Any] = {
        "candidate": Path(candidate).name,
        "against": Path(active).name if active else "",
        "activated": False,
    }
    try:
        probes, gold_calls = _probe_rows(path)
        clips, gold_calls, leaked = _unseen_clips(_clips(probes), gold_calls, active, candidate)
        if leaked:
            decision["excluded_calls"] = leaked
        if not clips:
            raise RuntimeError(
                "אחד המודלים אומן על כל שיחות תקן הזהב. הוסף לתקן שיחות חדשות"
                if leaked
                else "אין קליפים למדידה"
            )
        pairs = [(clip, key) for _, clip, key in clips]
        base = _decode_all("", pairs, strict=True)
        current = _decode_all(active, pairs, strict=True) if active else base
        decoded = _decode_all(candidate, pairs, strict=True)

        def scores(texts):
            return [text_match_score(texts[k], str(r.get("after_text") or "")) for r, _, k in clips]

        decision.update(judge_gain(scores(decoded), scores(current)))
        if inference.active_adapter_path() != active:
            raise RuntimeError("האדפטר הפעיל השתנה בזמן המדידה")
        if activate and decision["verdict"] == "better":
            report = _build_report(candidate, clips, gold_calls, decoded, base, previous=active, leaked=leaked)
            inference.set_active_adapter(candidate)
            decision["activated"] = True
        else:
            # Keep the rejected run in history; the main report stays on the active model.
            if activate:
                rejected = _build_report(candidate, clips, gold_calls, decoded, base, previous=active, leaked=leaked)
                record_score_history({**rejected, "rejected": True})
            else:
                decision["remeasured"] = True
            report = _build_report(active, clips, gold_calls, current, base, leaked=leaked)
        report["decision"] = decision
        _save_report(report)
    except Exception as exc:
        logger.exception("ASR candidate evaluation failed")
        decision["error"] = str(exc) or type(exc).__name__
    return decision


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
