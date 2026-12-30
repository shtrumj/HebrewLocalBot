"""Suggest new calls worth correcting to widen the ASR training data."""

from __future__ import annotations

import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from server.db import connect

SCAN_CALLS = 100
LIMIT = 8
MIN_TURN_SECONDS = 2.0
MAX_TURN_SECONDS = 20.0
MIN_CALL_SECONDS = 30.0
MAX_CALL_SECONDS = 600.0
_CACHE_SECONDS = 300.0
_INTRO = re.compile(r"(?:^|\s)(?:מדבר|מדברת|קוראים לי|שמי)\s+(?!על|עם|את|אית)[א-ת]{2,}")
_TERMS = re.compile(r"[A-Za-z]{3,}|אנידסק|אאוטלוק|אוטלוק|מייל|שרת|סיסמה|סיסמא|מדפסת|מחשב|רשת|חיבור|גישה|הרשא|קריאה")

_lock = threading.Lock()
_cache: tuple[float, Any] | None = None


def _clean(text: Any) -> str:
    return " ".join(re.sub(r"[\u200e\u200f\u202a-\u202e]", "", str(text or "")).split())


def _hebrew(text: str) -> bool:
    letters = re.findall(r"[^\W\d_]", text)
    return bool(letters) and sum("א" <= ch <= "ת" for ch in letters) / len(letters) >= 0.7


def _turn_value(seg: dict[str, Any]) -> tuple[float, str]:
    seconds = float(seg.get("t1") or 0) - float(seg.get("t0") or 0)
    text = _clean(seg.get("text"))
    if seg.get("translated") or seg.get("source_language") not in (None, "", "he"):
        return 0.0, ""
    if not (MIN_TURN_SECONDS <= seconds <= MAX_TURN_SECONDS) or len(text.split()) < 4 or not _hebrew(text):
        return 0.0, ""
    if not 5 <= len(text) / seconds <= 20:
        return 0.0, ""
    value, reason = 1.0, ""
    if seg.get("speaker") == "caller":
        value += 1.0
        reason = "ערוץ הלקוח"
    conf = seg.get("asr_confidence_mean")
    if conf is not None:
        conf = float(conf)
        if conf < 0.45:
            return 0.0, ""  # Likely unintelligible.
        if conf < 0.8:
            value += 1.5
            reason = "ביטחון נמוך של המודל"
    if seg.get("loose") or seg.get("asr_weak"):
        value += 0.7
        reason = reason if conf is not None and conf < 0.8 else "מילים חשודות"
    if float(seg.get("t0") or 0) < 30 and _INTRO.search(text):
        value += 1.5
        reason = "ייתכן שמופיע כאן שם"
    elif _TERMS.search(text):
        value += 0.7
        reason = reason or "מונחים מקצועיים"
    if seconds >= 6:
        value += 0.5
    return value, reason or "קטע רציף"


def rank_candidates(calls: list[dict[str, Any]], trained_ext: Counter, limit: int = LIMIT) -> list[dict[str, Any]]:
    scored = []
    total = sum(trained_ext.values()) or 1
    for age, call in enumerate(calls):
        segs = call["segments"]
        if not segs or any(s.get("translated") or s.get("source_language") not in (None, "", "he") for s in segs):
            continue
        length = max(float(s.get("t1") or 0) for s in segs)
        if not MIN_CALL_SECONDS <= length <= MAX_CALL_SECONDS:
            continue
        turns = []
        for seg in segs:
            value, reason = _turn_value(seg)
            if value:
                turns.append((value, reason, seg))
        if len(turns) < 4 or not any(s.get("speaker") == "caller" for _, _, s in turns):
            continue
        turns.sort(key=lambda t: -t[0])
        best = turns[:3]
        score = sum(v for v, _, _ in best) / 3 + 1.5 * (1 - trained_ext[call["extension"]] / total)
        score -= age / max(1, len(calls))
        scored.append((score, call, best, length))
    scored.sort(key=lambda x: -x[0])

    out, phones, exts = [], set(), Counter()
    for _, call, best, length in scored:
        phone, ext = call.get("source_phone") or call["id"], call["extension"]
        if phone in phones or exts[ext] >= 2:
            continue
        phones.add(phone)
        exts[ext] += 1
        out.append({
            "call_id": call["id"],
            "started_at": call.get("started_at") or "",
            "extension": ext,
            "agent": call.get("agent") or "",
            "phone": call.get("source_phone") or "",
            "seconds": round(length),
            "turns": [
                {"t0": round(float(s.get("t0") or 0), 1), "t1": round(float(s.get("t1") or 0), 1),
                 "speaker": s.get("speaker") or "", "text": _clean(s.get("text")), "reason": r}
                for _, r, s in sorted(best, key=lambda t: float(t[2].get("t0") or 0))
            ],
        })
        if len(out) >= limit:
            break
    return out


def _build(path: Path | None) -> dict[str, Any]:
    from server.asr_score import load_gold_calls
    from server.corrections import ensure_corrections_table
    from server.extension_aliases import aliases_map, is_extension
    from server.voice_catalog import audio_path, load_segments

    ensure_corrections_table(path)
    with connect(path) as conn:
        used = conn.execute(
            """SELECT c.extension AS ext, SUM(a.t1 - a.t0) AS secs FROM asr_corrections a
               JOIN calls c ON c.id = a.call_id GROUP BY c.extension"""
        ).fetchall()
        rows = conn.execute(
            """SELECT c.id, c.started_at, c.extension, c.source_phone FROM calls c
               WHERE c.id NOT IN (SELECT call_id FROM asr_corrections) AND length(c.transcript) > 200
               ORDER BY c.started_at DESC LIMIT ?""",
            (SCAN_CALLS,),
        ).fetchall()
    aliases = aliases_map(path)
    gold = set(load_gold_calls())
    calls = []
    for row in rows:
        call = dict(row)
        call["extension"] = str(call.get("extension") or "")
        if call["id"] in gold or is_extension(str(call.get("source_phone") or "")):
            continue
        if audio_path(call["id"], "caller") is None:
            continue
        call["segments"] = load_segments(call["id"])
        call["agent"] = aliases.get(call["extension"], "")
        calls.append(call)
    trained = Counter({str(r["ext"] or ""): float(r["secs"] or 0) for r in used})
    return {"calls": rank_candidates(calls, trained), "scanned": len(calls)}


def training_candidates() -> dict[str, Any]:
    global _cache
    with _lock:
        if _cache is None or time.time() - _cache[0] > _CACHE_SECONDS:
            _cache = (time.time(), _build(None))
        result = _cache[1]
    with connect(None) as conn:
        used = {r["call_id"] for r in conn.execute("SELECT DISTINCT call_id FROM asr_corrections")}
    return {**result, "calls": [c for c in result["calls"] if c["call_id"] not in used]}
