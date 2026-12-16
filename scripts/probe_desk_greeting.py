"""Count desk calls whose opening is already «טרוט שלום».

Read-only. Does not train, and does not write score files or transcripts.

A desk call (3-digit extension) counts as a hit when «טרוט שלום» appears in
the first 3 seconds of the saved transcript, on any speaker. Rerun after a
batch of retranscribes. Improvement is a higher hit count on the same window.

Usage:
  ./venv/bin/python scripts/probe_desk_greeting.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.asr_enhance import repair_desk_greeting  # noqa: E402

DB = ROOT / "data" / "hebrewlocalbot.db"
CATALOG = ROOT / "data" / "voice_catalog"
OPENING_S = 3.0


def _opening_text(call_id: str) -> str:
    path = CATALOG / call_id / "segments.json"
    if not path.exists():
        return ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    segments = payload.get("segments") or []
    early = [
        seg
        for seg in segments
        if float(seg.get("t0") or 0.0) < OPENING_S and (seg.get("text") or "").strip()
    ]
    if not early:
        return ""
    early.sort(key=lambda seg: float(seg.get("t0") or 0.0))
    return " ".join((seg.get("text") or "").strip() for seg in early)


def main() -> None:
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT id, extension
        FROM calls
        WHERE extension GLOB '[0-9][0-9][0-9]'
        ORDER BY started_at
        """
    ).fetchall()
    desk = 0
    with_opening = 0
    exact = 0
    repairable = 0
    for row in rows:
        desk += 1
        text = _opening_text(row["id"])
        if not text:
            continue
        with_opening += 1
        head = text[:80]
        if "טרוט שלום" in head:
            exact += 1
            continue
        fixed = repair_desk_greeting(head)
        if "טרוט שלום" in fixed[:40]:
            repairable += 1
    rate = (100.0 * exact / with_opening) if with_opening else 0.0
    print(f"desk_calls {desk}")
    print(f"with_speech_in_first_{OPENING_S:.0f}s {with_opening}")
    print(f"opens_with_trott_shalom {exact}")
    print(f"rate_percent {rate:.1f}")
    print(f"repairable_by_current_rules {repairable}")
    print(
        "improvement: rerun after retranscribe; "
        "opens_with_trott_shalom should rise, rate_percent with it."
    )


if __name__ == "__main__":
    main()
