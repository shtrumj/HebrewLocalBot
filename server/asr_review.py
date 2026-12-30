"""Pick the correction clips most worth a manual review before the next training."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from server.db import ROOT, connect

REVIEW_PATH = ROOT / "data" / "asr_review_wizard.json"
PROGRESS_PATH = ROOT / "data" / "asr_train_progress.json"
REVIEW_LIMIT = 20
LONG_CLIP_SECONDS = 30.0
SHORT_CLIP_SECONDS = 1.0
LOW_GOLD_SCORE = 85.0

_SUMMARY_LINE = re.compile(
    r"^(?P<call>\S+)\s+·\s+(?P<hits>\d+)\s+פעמים\s+·\s+loss\s+(?P<loss>[\d.]+)\s+·\s+«(?P<text>.*)»\s*$"
)


def _norm(text: str) -> str:
    return " ".join(str(text or "").split())


def load_review_state(path: Path | None = None) -> dict[str, dict[str, Any]]:
    target = path or REVIEW_PATH
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    decisions = data.get("decisions") if isinstance(data, dict) else None
    return decisions if isinstance(decisions, dict) else {}


def save_review_decision(
    correction_id: str,
    status: str,
    *,
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    if status not in {"checked", "skipped", "pending"}:
        raise ValueError("unknown review status")
    cid = str(correction_id or "").strip()
    if not cid:
        raise ValueError("correction id is required")
    decisions = load_review_state(path)
    if status == "pending":
        decisions.pop(cid, None)
    else:
        decisions[cid] = {
            "status": status,
            "at": datetime.now(timezone.utc).isoformat(),
        }
    target = path or REVIEW_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"decisions": decisions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(target)
    return decisions


def hard_training_clips(progress_path: Path | None = None) -> list[dict[str, Any]]:
    target = progress_path or PROGRESS_PATH
    if not target.exists():
        return []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return []
    found: list[dict[str, Any]] = []
    for line in data.get("log") or []:
        match = _SUMMARY_LINE.match(str(line).strip())
        if not match:
            continue
        text = match.group("text").rstrip("…").strip()
        found.append(
            {
                "call_id": match.group("call"),
                "hits": int(match.group("hits")),
                "loss": float(match.group("loss")),
                "text": text,
            }
        )
    return found


def _matches_hard_text(after: str, snippet: str) -> bool:
    gold = _norm(after)
    piece = _norm(snippet).rstrip("…").strip()
    if not gold or not piece:
        return False
    if piece == "(שקט)":
        return False
    if gold.startswith(piece) or piece.startswith(gold):
        return True
    return len(piece) >= 12 and piece in gold


def _all_rows(path: Path | None = None) -> list[dict[str, Any]]:
    from server.corrections import ensure_corrections_table, row_to_dict

    ensure_corrections_table(path)
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM asr_corrections ORDER BY call_id, t0"
        ).fetchall()
    return [row_to_dict(row) or {} for row in rows]


def _call_details(call_ids: set[str], path: Path | None = None) -> dict[str, dict[str, Any]]:
    if not call_ids:
        return {}
    marks = ",".join("?" for _ in call_ids)
    try:
        with connect(path) as conn:
            rows = conn.execute(
                f"""
                SELECT id, started_at, extension, source_phone, share_uuid
                FROM calls
                WHERE id IN ({marks})
                """,
                tuple(call_ids),
            ).fetchall()
    except Exception:
        return {}
    return {str(row["id"]): dict(row) for row in rows}


def _full_model_texts(score: dict[str, Any]) -> dict[str, str]:
    """Recover model text the score report cut short, keyed by correction id.

    The reviewer can save this text as gold, so it must be complete.
    """
    from server.asr_score import DecodeCache, _snip

    cut = {
        str(s.get("id") or ""): str(s.get("model_text") or "")
        for s in score.get("samples") or []
        if isinstance(s, dict) and _is_cut(str(s.get("model_text") or ""))
    }
    if not cut:
        return {}
    try:
        decoded = DecodeCache(str(score.get("adapter") or "")).data
    except Exception:
        return {}
    full: dict[str, str] = {}
    for key, text in decoded.items():
        cid = key.split(":", 1)[0]
        if cid in cut and isinstance(text, str) and _snip(text) == cut[cid]:
            full[cid] = _norm(text)
    return full


def _is_cut(text: str) -> bool:
    return len(text) == 90 and text.endswith("…")


def build_review_queue(
    *,
    path: Path | None = None,
    score: dict[str, Any] | None = None,
    progress_path: Path | None = None,
    state_path: Path | None = None,
    gold_calls: list[str] | None = None,
    limit: int = REVIEW_LIMIT,
) -> dict[str, Any]:
    from server.asr_score import load_gold_calls, load_score_report

    rows = _all_rows(path)
    by_id = {str(row.get("id") or ""): row for row in rows}
    if score is None:
        score = load_score_report() or {}
    if gold_calls is None:
        gold_calls = load_gold_calls()
    gold_set = set(gold_calls)
    decisions = load_review_state(state_path)

    picked: dict[str, dict[str, Any]] = {}

    def add(row: dict[str, Any], *, rank: int, weight: float, reason: str, kind: str, extra: dict[str, Any] | None = None) -> None:
        cid = str(row.get("id") or "")
        if not cid:
            return
        item = picked.get(cid)
        if item is None:
            item = {
                "id": cid,
                "rank": rank,
                "weight": weight,
                "reasons": [],
                "kinds": [],
            }
            picked[cid] = item
        if rank < item["rank"] or (rank == item["rank"] and weight < item["weight"]):
            item["rank"] = rank
            item["weight"] = weight
        if reason not in item["reasons"]:
            item["reasons"].append(reason)
        if kind not in item["kinds"]:
            item["kinds"].append(kind)
        if extra:
            item.update(extra)

    full_texts = _full_model_texts(score)
    for sample in score.get("samples") or []:
        if not isinstance(sample, dict):
            continue
        row = by_id.get(str(sample.get("id") or ""))
        if row is None:
            continue
        call_id = str(row.get("call_id") or "")
        if gold_set and call_id not in gold_set:
            continue
        model_score = float(sample.get("model_score") or 0.0)
        gain = float(sample.get("gain") or 0.0)
        if model_score >= LOW_GOLD_SCORE and gain > -1:
            continue
        if gain <= -1:
            versus = "מודל הבסיס" if score.get("baseline") == "base_model" else "התמלול המקורי"
            reason = f"המודל ירד ב־{abs(gain):.0f} נקודות מול {versus}, והציון שלו {model_score:.0f}."
        else:
            reason = f"הציון מול טקסט הזהב נמוך: {model_score:.0f} מתוך 100."
        model_text = str(sample.get("model_text") or "")
        recovered = full_texts.get(str(sample.get("id") or ""))
        add(
            row,
            rank=0,
            weight=model_score,
            reason=reason,
            kind="gold",
            extra={
                "model_text": recovered or model_text,
                "model_text_cut": not recovered and _is_cut(model_text),
                "model_score": model_score,
                "gain": gain,
            },
        )

    for hard in hard_training_clips(progress_path):
        for row in rows:
            if str(row.get("call_id") or "") != hard["call_id"]:
                continue
            if str(row.get("call_id") or "") in gold_set:
                continue
            if not _matches_hard_text(str(row.get("after_text") or ""), hard["text"]):
                continue
            add(
                row,
                rank=1,
                weight=-float(hard["loss"]),
                reason=(
                    f"הקליפ נשאר עם loss גבוה באימון, {hard['hits']} פעמים, "
                    f"עד loss {hard['loss']:.2f}."
                ),
                kind="training",
                extra={"train_loss": hard["loss"]},
            )

    from server.asr_train.quality import read_json, source_id

    quality = read_json((progress_path or PROGRESS_PATH).with_name("asr_train_quality.json"))
    for entry in quality.get("clips") or []:
        if not isinstance(entry, dict):
            continue
        row = by_id.get(source_id(str(entry.get("id") or ""), by_id))
        if row is None or str(row.get("call_id") or "") in gold_set:
            continue
        dropped = entry.get("action") == "drop"
        outcome = "הקליפ לא נכנס לאימון." if dropped else "הקליפ נשאר באימון."
        add(
            row,
            rank=4,
            weight=0.0 if dropped else 1.0,
            reason=f"{entry.get('reason') or ''} {outcome}".strip(),
            kind="quality",
        )

    for row in rows:
        if str(row.get("status") or "") == "silence":
            continue
        seconds = max(0.0, float(row.get("t1") or 0.0) - float(row.get("t0") or 0.0))
        text = _norm(row.get("after_text"))
        if seconds > LONG_CLIP_SECONDS and text:
            add(
                row,
                rank=2,
                weight=-seconds,
                reason=f"הקליפ ארוך, {seconds:.0f} שניות. Whisper מקבל עד 30 שניות, ולכן כדאי לפצל אותו לתורים.",
                kind="long",
            )
        elif 0 < seconds < SHORT_CLIP_SECONDS and text and len(text) <= 20:
            add(
                row,
                rank=3,
                weight=seconds,
                reason=f"הקליפ קצר מאוד, {seconds:.1f} שניות. כדאי לוודא שהחיתוך כולל את כל המילה.",
                kind="short",
            )

    ordered_all = sorted(
        picked.values(),
        key=lambda item: (item["rank"], item["weight"], item["id"]),
    )
    # Keep room for each kind of problem, so weak gold clips do not hide
    # the training clips that stayed hard.
    limit = max(1, int(limit))
    quotas = {0: 10, 1: 6, 2: 2, 3: 2}
    if any(item["rank"] == 4 for item in ordered_all):
        quotas = {0: 7, 1: 5, 4: 6, 2: 1, 3: 1}
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    for rank, quota in quotas.items():
        group = [item for item in ordered_all if item["rank"] == rank][:quota]
        for item in group:
            chosen.append(item)
            chosen_ids.add(item["id"])
    for item in ordered_all:
        if len(chosen) >= limit:
            break
        if item["id"] not in chosen_ids:
            chosen.append(item)
            chosen_ids.add(item["id"])
    ordered = sorted(
        chosen[:limit],
        key=lambda item: (item["rank"], item["weight"], item["id"]),
    )

    details = _call_details({str(by_id[item["id"]].get("call_id") or "") for item in ordered}, path)
    clips: list[dict[str, Any]] = []
    for item in ordered:
        row = by_id[item["id"]]
        call_id = str(row.get("call_id") or "")
        call = details.get(call_id) or {}
        decision = decisions.get(item["id"]) or {}
        clip_path = str(row.get("clip_path") or "").strip()
        clips.append(
            {
                "id": item["id"],
                "call_id": call_id,
                "speaker": row.get("speaker") or "",
                "t0": float(row.get("t0") or 0.0),
                "t1": float(row.get("t1") or 0.0),
                "seconds": round(max(0.0, float(row.get("t1") or 0.0) - float(row.get("t0") or 0.0)), 1),
                "before_text": row.get("before_text") or "",
                "after_text": row.get("after_text") or "",
                "status": row.get("status") or "",
                "has_audio": bool(clip_path),
                "gold": call_id in gold_set,
                "reasons": item["reasons"],
                "kinds": item["kinds"],
                "model_text": item.get("model_text", ""),
                "model_text_cut": bool(item.get("model_text_cut")),
                "model_score": item.get("model_score"),
                "gain": item.get("gain"),
                "train_loss": item.get("train_loss"),
                "review": decision.get("status") or "pending",
                "started_at": call.get("started_at") or "",
                "extension": call.get("extension") or "",
                "source_phone": call.get("source_phone") or "",
                "share_uuid": call.get("share_uuid") or "",
            }
        )

    checked = sum(1 for clip in clips if clip["review"] == "checked")
    skipped = sum(1 for clip in clips if clip["review"] == "skipped")
    return {
        "clips": clips,
        "total": len(clips),
        "checked": checked,
        "skipped": skipped,
        "pending": len(clips) - checked - skipped,
        "gold_calls": list(gold_calls),
        "model_score": score.get("model_score"),
        "measured": score.get("measured"),
    }
