"""User ASR corrections: gold clips, lexicon promotion, and call rewrite."""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from server.config import MODEL, ROOT, SAMPLE_RATE
from server.db import connect, row_to_dict
from server.voice_catalog import (
    audio_path,
    load_manifest,
    load_segments,
    read_wav_f32,
    save_manifest,
    save_segments,
    write_wav_pcm16,
)

logger = logging.getLogger(__name__)

GOLD_ROOT = ROOT / "data" / "asr_gold"
MIN_TRAIN_CORRECTIONS = 30
MIN_TRAIN_AUDIO_S = 600.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_FORMAT_CHARS = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e"))


def _norm_text(value: str | None) -> str:
    cleaned = (value or "").translate(_FORMAT_CHARS)
    return " ".join(cleaned.strip().split())


_DIGIT_GAP = re.compile(r"(?<=\d)(?:[\s\-–—./]+)(?=\d)")
_STRAY_NUMBER_DASH = re.compile(r"(^|\s)[\-–—]+(?=\d)")
# Dates, decimals and IP addresses keep their separators.
_STRUCTURED_NUMBER = re.compile(r"(?<![\d./])\d{1,4}(?:([./])\d{1,4})(?:\1\d{1,4})*(?![\d])")
_IP_NUMBER = re.compile(r"(?<![\d\-])(\d{1,3})-(\d{1,3})-(\d{1,3})-(\d{1,3})(?![\d\-])")


def _join_digits(text: str) -> str:
    def ip(m):
        return ".".join(m.groups()) if all(int(g) <= 255 for g in m.groups()) else m.group()

    text = _IP_NUMBER.sub(ip, text)
    kept: list[str] = []

    def hide(m):
        kept.append(m.group())
        return chr(0xE000 + len(kept) - 1)

    text = _DIGIT_GAP.sub("", _STRUCTURED_NUMBER.sub(hide, text))
    for i, value in enumerate(kept):
        text = text.replace(chr(0xE000 + i), value)
    return text


def _tidy_punctuation(text: str) -> str:
    text = text.replace("…", "...")
    text = re.sub(r"\.{2,}", "...", text)
    # "מה קורה ?" and "רגע ,אני" -> punctuation hugs the word before it.
    text = re.sub(r"(?<=[^\s.,?!])\s+(?=[.,?!])", "", text)
    text = re.sub(r"([?!])[.,]+", r"\1", text)
    text = re.sub(r",+([?!])", r"\1", text)
    text = re.sub(r",{2,}", ",", text)
    # "בסדר.בסדר" -> "בסדר. בסדר"; domains such as "אתר.co.il" stay whole.
    text = re.sub(r"(?<=[א-ת\"״'׳\d])([.,?!]+)(?=[א-ת])", r"\1 ", text)
    text = re.sub(r"(?<=[א-ת])([,?!]+|\.\.\.)(?=[A-Za-z\d])", r"\1 ", text)
    text = re.sub(r"(?<=[A-Za-z])([.,?!]+)(?=[א-ת])", r"\1 ", text)
    # "ב -3" and "ב 3" -> "ב-3".
    text = re.sub(r"(?:^|(?<=\s))((?:ו?[בלמכשה]|וש|כש|שב|ו))\s*[\-–־]?\s*(?=\d)", r"\1-", text)
    text = re.sub(r"(?:^|(?<=\s))([ובלמכשה])\s*[\-–־]?\s*(?=[A-Za-z]{2})", r"\1-", text)
    return text


def canonical_gold_text(value: str | None) -> str:
    """One written form for a gold sentence: consistent punctuation and numbers."""
    text = _join_digits(_norm_text(value))
    text = _STRAY_NUMBER_DASH.sub(r"\1", text)
    return _norm_text(_tidy_punctuation(text))


def same_gold_text(a: str | None, b: str | None) -> bool:
    """True when two versions differ only in spacing and punctuation."""
    return re.sub(r"[\W_]+", "", a or "") == re.sub(r"[\W_]+", "", b or "")


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    overlap = min(float(a1), float(b1)) - max(float(a0), float(b0))
    if overlap <= 0:
        return False
    shorter = min(max(float(a1) - float(a0), 0.0), max(float(b1) - float(b0), 0.0))
    # A hallucinated syllable can be only a few hundredths of a second.
    # Requiring more than 50 ms of overlap would leave that line in place.
    if shorter <= 0.05:
        return overlap >= shorter * 0.5
    if overlap <= 0.05:
        return False
    return overlap >= min(0.25, shorter * 0.5)


def _clip_full_path(clip_rel: str) -> Path | None:
    clip = (clip_rel or "").strip()
    if not clip:
        return None
    full = Path(clip) if Path(clip).is_absolute() else ROOT / clip
    return full


def _delete_correction_row(conn: Any, row: dict[str, Any]) -> None:
    cid = (row.get("id") or "").strip()
    if not cid:
        return
    clip = _clip_full_path(str(row.get("clip_path") or ""))
    conn.execute("DELETE FROM asr_corrections WHERE id = ?", (cid,))
    if clip is not None and clip.exists():
        try:
            clip.unlink()
        except OSError:
            logger.debug("could not remove gold clip %s", clip, exc_info=True)


def _find_overlapping_corrections(
    conn: Any,
    *,
    call_id: str,
    speaker: str,
    t0: float,
    t1: float,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT * FROM asr_corrections
        WHERE call_id = ? AND speaker = ?
        ORDER BY created_at DESC
        """,
        (call_id, speaker),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = row_to_dict(row) or {}
        r0 = float(item.get("t0") or 0.0)
        r1 = float(item.get("t1") or 0.0)
        if _intervals_overlap(t0, t1, r0, r1):
            out.append(item)
    return out


def ensure_corrections_table(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS asr_corrections (
              id TEXT PRIMARY KEY,
              call_id TEXT NOT NULL,
              speaker TEXT NOT NULL DEFAULT 'mixed',
              t0 REAL NOT NULL DEFAULT 0,
              t1 REAL NOT NULL DEFAULT 0,
              before_text TEXT NOT NULL DEFAULT '',
              after_text TEXT NOT NULL DEFAULT '',
              clip_path TEXT NOT NULL DEFAULT '',
              status TEXT NOT NULL DEFAULT 'applied',
              adapter_id TEXT NOT NULL DEFAULT '',
              created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_asr_corrections_call ON asr_corrections(call_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_asr_corrections_status ON asr_corrections(status)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS asr_train_jobs (
              id TEXT PRIMARY KEY,
              status TEXT NOT NULL DEFAULT 'queued',
              progress TEXT NOT NULL DEFAULT '',
              adapter_path TEXT NOT NULL DEFAULT '',
              correction_count INTEGER NOT NULL DEFAULT 0,
              error TEXT NOT NULL DEFAULT '',
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            )
            """
        )


def gold_dir() -> Path:
    GOLD_ROOT.mkdir(parents=True, exist_ok=True)
    return GOLD_ROOT


def _labels() -> dict[str, str]:
    return {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}


def _rebuild_text(segments: list[dict[str, Any]]) -> str:
    labels = _labels()
    lines: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        speaker = str(seg.get("speaker") or "mixed")
        lines.append(f"{labels.get(speaker, speaker)}: {text}")
    return "\n".join(lines)


def _cut_clip(
    call_id: str,
    speaker: str,
    t0: float,
    t1: float,
    correction_id: str,
) -> Path:
    kind = speaker if speaker in {"caller", "agent", "mixed"} else "mixed"
    path = audio_path(call_id, kind)
    if path is None:
        for fallback in ("agent", "caller", "mixed"):
            path = audio_path(call_id, fallback)
            if path is not None:
                break
    if path is None:
        raise FileNotFoundError(f"no audio for call {call_id}")
    samples, rate = read_wav_f32(path)
    i0 = max(0, int(float(t0) * rate))
    i1 = min(samples.size, int(float(t1) * rate))
    if i1 <= i0:
        i1 = min(samples.size, i0 + rate // 2)
    clip = samples[i0:i1]
    if clip.size == 0:
        clip = samples[: min(samples.size, rate)]
    pcm = np.clip(clip, -32768, 32767).astype("<i2").tobytes()
    out = gold_dir() / f"{correction_id}.wav"
    write_wav_pcm16(out, pcm, sample_rate=rate or SAMPLE_RATE)
    return out


def _promote_confirmed_terms(terms: Iterable[str]) -> None:
    """Teach the lexicon that a detected word (e.g. a name) is correct as heard."""
    from server.lexicon_store import add_term

    for raw in terms:
        token = " ".join(str(raw or "").split())
        if not token:
            continue
        kind = "name" if len(re.findall(r"[א-תA-Za-z]", token)) <= 8 else "term"
        try:
            add_term(token, kind=kind, notes="confirmed detected ASR term")
        except Exception:
            logger.debug("lexicon confirm failed for %s", token, exc_info=True)


def _drop_confirmed_loose(
    marks: list[dict[str, Any]], confirmed: set[str]
) -> list[dict[str, Any]]:
    if not confirmed:
        return marks
    kept: list[dict[str, Any]] = []
    for mark in marks:
        text = str(mark.get("text") or "").strip()
        if text in confirmed:
            continue
        kept.append(mark)
    return kept


def _loose_still_in_text(segments: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Keep marks whose span is still in the corrected text."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for seg in segments:
        for mark in seg.get("loose") or []:
            if isinstance(mark, str):
                span = mark.strip()
                stored: dict[str, Any] = {"text": span, "level": "call"}
            elif isinstance(mark, dict):
                span = str(mark.get("text") or "").strip()
                stored = {key: value for key, value in mark.items() if key != "text"}
                stored["text"] = span
            else:
                continue
            if not span or span in seen:
                continue
            if not re.search(rf"(?<![א-ת]){re.escape(span)}(?![א-ת])", text or ""):
                continue
            seen.add(span)
            kept.append(stored)
    return kept


def apply_correction(
    call_id: str,
    *,
    text: str,
    speaker: str = "agent",
    t0: float = 0.0,
    t1: float = 0.0,
    segment_index: int | None = None,
    confirm_terms: Optional[list[str]] = None,
    silence: bool = False,
    from_speaker: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Rewrite a turn, cut a gold clip, and promote corrected terms.

    ``confirm_terms`` keeps detected words as heard: drops their loose marks and
    promotes them into the lexicon (e.g. names like מריאנה / דקס).
    ``silence`` drops the turn: the words were not spoken, and the clip is
    gold with an empty sentence.
    """
    ensure_corrections_table(path)
    after = "" if silence else " ".join((text or "").strip().split())
    if not after and not silence:
        raise ValueError("text is required")
    speaker = (speaker or "mixed").strip().lower()
    if speaker not in {"caller", "agent", "mixed"}:
        speaker = "mixed"
    source_speaker = (from_speaker or speaker or "mixed").strip().lower()
    if source_speaker not in {"caller", "agent", "mixed"}:
        source_speaker = speaker
    confirmed = {
        " ".join(str(term or "").split())
        for term in (confirm_terms or [])
        if " ".join(str(term or "").split())
    }

    from server.voice_catalog import (
        ensure_split_segments,
        split_long_segments,
        without_reviewed_loose,
    )

    segments = ensure_split_segments(call_id)
    before = ""
    if segment_index is not None and 0 <= segment_index < len(segments):
        target = segments[segment_index]
        before = (target.get("text") or "").strip()
        t0 = float(target.get("t0") if t0 is None else t0)
        t1 = float(target.get("t1") if t1 is None else t1)
        updated = {
            **target,
            "text": after,
            "speaker": speaker,
            "t0": float(t0),
            "t1": float(t1) if float(t1) > float(t0) else float(t0) + 0.5,
            "final": True,
            "source": "correction",
        }
        # Saving an edited turn reviews every spelling mark and suggestion in it.
        updated.pop("loose", None)
        updated.pop("consistency", None)
        if silence:
            segments.pop(segment_index)
        else:
            segments[segment_index] = updated
    else:
        t0_f = float(t0)
        t1_f = float(t1) if float(t1) > float(t0) else float(t0) + 0.5
        kept: list[dict[str, Any]] = []
        same_speaker: list[dict[str, Any]] = []
        for seg in segments:
            s0 = float(seg.get("t0") or 0.0)
            s1 = float(seg.get("t1") or s0)
            seg_speaker = str(seg.get("speaker") or "mixed")
            # A correction rewrites this speaker only. The other person
            # talking in the same window stays in the transcript.
            # Reassign the line being edited. The other person in the same
            # window stays, even when the new label is that other speaker.
            match_speaker = source_speaker if source_speaker != speaker else speaker
            if _intervals_overlap(s0, s1, t0_f, t1_f) and seg_speaker == match_speaker:
                same_speaker.append(seg)
            else:
                kept.append(seg)
        if same_speaker:
            before = " ".join((s.get("text") or "").strip() for s in same_speaker).strip()
            t0_f = min(float(s.get("t0") or t0_f) for s in same_speaker)
            t1_f = max(float(s.get("t1") or t1_f) for s in same_speaker)
        replacement = {
            "speaker": speaker,
            "text": after,
            "t0": t0_f,
            "t1": t1_f,
            "final": True,
            "source": "correction",
        }
        asr_words = []
        confidences = []
        means = []
        for original in same_speaker:
            asr_words.extend(original.get("asr_words") or [])
            if original.get("asr_confidence") is not None:
                confidences.append(float(original.get("asr_confidence") or 0.0))
            if original.get("asr_confidence_mean") is not None:
                means.append(float(original.get("asr_confidence_mean") or 0.0))
        if asr_words:
            replacement["asr_words"] = asr_words
        if confidences:
            replacement["asr_confidence"] = min(confidences)
        if means:
            replacement["asr_confidence_mean"] = sum(means) / len(means)
        # Saving an edited turn reviews every spelling mark and suggestion in it.
        if not silence:
            kept.append(replacement)
        kept.sort(key=lambda s: (float(s.get("t0") or 0.0), str(s.get("speaker") or "")))
        segments = kept
        t0, t1 = t0_f, t1_f

    if float(t1) <= float(t0):
        t1 = float(t0) + 0.5

    before = _norm_text(before)
    after = _norm_text(after)

    segments = split_long_segments(segments)
    try:
        from server.asr_enhance import attach_dialogue_marks, crm_lexicon, domain_lexicon
        from server.sentence_scores import (
            attach_asr_weak_marks,
            attach_consistency_scores,
            score_segments_after_correction,
        )

        man_for_scores = load_manifest(call_id) or {}
        phone = str(man_for_scores.get("caller") or man_for_scores.get("source_phone") or "").strip()
        lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
        segments = score_segments_after_correction(segments)
        segments = attach_dialogue_marks(segments)
        segments = attach_consistency_scores(segments, lexicon=lexicon)
        segments = attach_asr_weak_marks(segments, lexicon=lexicon)
    except Exception:
        logger.debug("sentence scores after correction failed", exc_info=True)
    save_segments(call_id, segments)
    man = load_manifest(call_id)
    text_out = _rebuild_text(segments)
    speakers = sorted({str(s.get("speaker")) for s in segments if s.get("speaker")})
    man = {**man, "text": text_out, "speakers": speakers, "corrected_at": _now()}
    save_manifest(call_id, man)

    try:
        from server.crm import save_analyzed_call

        kept_summary = ""
        with connect(path) as conn:
            existing = conn.execute(
                "SELECT summary FROM calls WHERE id = ?", (call_id,)
            ).fetchone()
            if existing is not None:
                kept_summary = str(existing["summary"] or "")
        save_analyzed_call(
            call_id=call_id,
            started_at=man.get("started_at") or _now(),
            ended_at=_now(),
            extension=man.get("connected_line") or "",
            source_phone=man.get("caller") or man.get("source_phone") or "",
            channel=man.get("channel") or "",
            uniqueid=man.get("uniqueid") or call_id,
            transcript=text_out,
            summary=kept_summary,
            language="he",
            speakers=speakers,
            audio=man.get("audio") or {},
            segments=segments,
        )
    except Exception:
        logger.debug("CRM update after correction failed", exc_info=True)

    if confirmed:
        _promote_confirmed_terms(confirmed)

    with connect(path) as conn:
        overlapping = _find_overlapping_corrections(
            conn,
            call_id=call_id,
            speaker=speaker,
            t0=float(t0),
            t1=float(t1),
        )
        # Confirm-only (keep detected word): no gold clip / no noop row.
        if before == after and confirmed:
            return {
                "correction": {},
                "segments": without_reviewed_loose(split_long_segments(segments)),
                "text": text_out,
                "speakers": speakers,
                "audio": man.get("audio") or {},
                "manifest": man,
                "confirmed_terms": sorted(confirmed),
                "deduped": True,
            }
        # Same window already gold-labeled with this text — keep one row.
        if before == after:
            for item in overlapping:
                if _norm_text(item.get("after_text")) == after:
                    return {
                        "correction": item,
                        "segments": without_reviewed_loose(split_long_segments(segments)),
                        "text": text_out,
                        "speakers": speakers,
                        "audio": man.get("audio") or {},
                        "manifest": man,
                        "deduped": True,
                    }

        for item in overlapping:
            _delete_correction_row(conn, item)

        correction_id = str(uuid.uuid4())
        clip = _cut_clip(call_id, speaker, float(t0), float(t1), correction_id)
        try:
            clip_rel = str(clip.resolve().relative_to(ROOT.resolve()))
        except Exception:
            clip_rel = str(clip)

        conn.execute(
            """
            INSERT INTO asr_corrections(
              id, call_id, speaker, t0, t1, before_text, after_text,
              clip_path, status, adapter_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
            """,
            (
                correction_id,
                call_id,
                speaker,
                float(t0),
                float(t1),
                before,
                after,
                clip_rel,
                "silence" if silence else "applied",
                _now(),
            ),
        )
        row = conn.execute(
            "SELECT * FROM asr_corrections WHERE id = ?", (correction_id,)
        ).fetchone()

    return {
        "correction": row_to_dict(row) or {},
        "segments": without_reviewed_loose(split_long_segments(segments)),
        "text": text_out,
        "speakers": speakers,
        "audio": man.get("audio") or {},
        "manifest": man,
        "deduped": False,
    }


def reassign_turn_speaker(
    call_id: str,
    *,
    t0: float,
    t1: float,
    from_speaker: str,
    speaker: str,
) -> dict[str, Any]:
    """Move one review turn to the other speaker without rewriting its window.

    A neighboring line that only grazes this window stays where it is.
    """
    from server.voice_catalog import ensure_split_segments, split_long_segments

    source = (from_speaker or "").strip().lower()
    target = (speaker or "").strip().lower()
    if source not in {"caller", "agent"} or target not in {"caller", "agent"}:
        raise ValueError("speaker must be caller or agent")
    if source == target:
        raise ValueError("speaker is unchanged")
    t0_f = float(t0)
    t1_f = float(t1) if float(t1) > t0_f else t0_f + 0.2
    segments = ensure_split_segments(call_id)
    changed = 0
    for seg in segments:
        if str(seg.get("speaker") or "") != source:
            continue
        s0 = float(seg.get("t0") or 0.0)
        s1 = float(seg.get("t1") or s0)
        overlap = min(s1, t1_f) - max(s0, t0_f)
        duration = max(0.05, s1 - s0)
        mid = (s0 + s1) / 2.0
        inside = t0_f - 0.02 <= mid <= t1_f + 0.02
        if inside or overlap / duration >= 0.6:
            seg["speaker"] = target
            seg["source"] = "correction"
            changed += 1
    if not changed:
        raise ValueError("turn not found")
    segments.sort(key=lambda seg: (float(seg.get("t0") or 0.0), str(seg.get("speaker") or "")))
    segments = split_long_segments(segments)
    save_segments(call_id, segments)
    man = load_manifest(call_id)
    text_out = _rebuild_text(segments)
    speakers = sorted({str(seg.get("speaker")) for seg in segments if seg.get("speaker")})
    man = {**man, "text": text_out, "speakers": speakers, "corrected_at": _now()}
    save_manifest(call_id, man)
    try:
        from server.crm import save_analyzed_call

        kept_summary = ""
        with connect() as conn:
            existing = conn.execute(
                "SELECT summary FROM calls WHERE id = ?", (call_id,)
            ).fetchone()
            if existing is not None:
                kept_summary = str(existing["summary"] or "")
        save_analyzed_call(
            call_id=call_id,
            started_at=man.get("started_at") or _now(),
            ended_at=_now(),
            extension=man.get("connected_line") or "",
            source_phone=man.get("caller") or man.get("source_phone") or "",
            channel=man.get("channel") or "",
            uniqueid=man.get("uniqueid") or call_id,
            transcript=text_out,
            summary=kept_summary,
            language="he",
            speakers=speakers,
            audio=man.get("audio") or {},
            segments=segments,
        )
    except Exception:
        logger.debug("CRM update after speaker reassignment failed", exc_info=True)
    return {
        "segments": segments,
        "text": text_out,
        "speakers": speakers,
        "audio": man.get("audio") or {},
        "manifest": man,
    }


def list_corrections(
    *,
    call_id: str = "",
    limit: int = 200,
    include_approved: bool = True,
    path: Path | None = None,
) -> list[dict]:
    ensure_corrections_table(path)
    clauses: list[str] = []
    params: list[Any] = []
    if call_id:
        clauses.append("call_id = ?")
        params.append(call_id)
    if not include_approved:
        clauses.append("status NOT IN ('approved', 'silence')")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 1000)))
    with connect(path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM asr_corrections
            {where}
            ORDER BY created_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    return [row_to_dict(r) or {} for r in rows]


def update_correction_text(
    correction_id: str,
    text: str,
    *,
    approve: bool = False,
    silence: bool = False,
    path: Path | None = None,
) -> dict[str, Any]:
    """Edit the saved gold text and the matching turn in the call.

    ``silence`` marks a clip that has no speech. The gold text becomes empty
    and the next training run learns that this audio should produce no words.
    """
    ensure_corrections_table(path)
    after = "" if silence else _norm_text(text)
    if not silence and not after:
        raise ValueError("text is required")
    cid = (correction_id or "").strip()
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM asr_corrections WHERE id = ?", (cid,)
        ).fetchone()
    if row is None:
        raise FileNotFoundError("correction not found")
    item = row_to_dict(row) or {}
    previous = _norm_text(item.get("after_text"))
    call_id = str(item.get("call_id") or "")
    speaker = str(item.get("speaker") or "mixed")
    with connect(path) as conn:
        if approve:
            status = "silence" if silence else "approved"
            conn.execute(
                "UPDATE asr_corrections SET after_text = ?, status = ? WHERE id = ?",
                (after, status, cid),
            )
            if call_id:
                conn.execute(
                    """
                    UPDATE asr_corrections
                    SET status = 'approved'
                    WHERE call_id = ? AND status != 'silence'
                    """,
                    (call_id,),
                )
            item["status"] = status
        elif silence:
            conn.execute(
                """
                UPDATE asr_corrections
                SET after_text = '', status = 'silence'
                WHERE id = ?
                """,
                (cid,),
            )
            item["status"] = "silence"
        else:
            status = "applied" if item.get("status") == "silence" else str(item.get("status") or "applied")
            conn.execute(
                "UPDATE asr_corrections SET after_text = ?, status = ? WHERE id = ?",
                (after, status, cid),
            )
            item["status"] = status
    item["after_text"] = after
    if not call_id or previous == after:
        return item
    from server.voice_catalog import ensure_split_segments, split_long_segments

    segments = ensure_split_segments(call_id)
    replaced = False
    kept: list[dict[str, Any]] = []
    for seg in segments:
        same = (
            str(seg.get("speaker") or "") == speaker
            and _norm_text(seg.get("text")) == previous
        )
        if same and not replaced:
            replaced = True
            if silence:
                continue
            seg["text"] = after
            seg["source"] = "correction"
            seg.pop("loose", None)
            seg.pop("consistency", None)
        kept.append(seg)
    if not replaced:
        return item
    kept = split_long_segments(kept)
    try:
        from server.asr_enhance import attach_dialogue_marks, crm_lexicon, domain_lexicon
        from server.sentence_scores import (
            attach_asr_weak_marks,
            attach_consistency_scores,
            score_segments_after_correction,
        )

        man_for_scores = load_manifest(call_id) or {}
        phone = str(man_for_scores.get("caller") or man_for_scores.get("source_phone") or "").strip()
        lexicon = list(dict.fromkeys([*domain_lexicon(), *crm_lexicon(phone)]))
        kept = score_segments_after_correction(kept)
        kept = attach_dialogue_marks(kept)
        kept = attach_consistency_scores(kept, lexicon=lexicon)
        kept = attach_asr_weak_marks(kept, lexicon=lexicon)
    except Exception:
        logger.debug("sentence scores after correction edit failed", exc_info=True)
    save_segments(call_id, kept)
    text_out = _rebuild_text(kept)
    man = load_manifest(call_id)
    save_manifest(call_id, {**man, "text": text_out, "corrected_at": _now()})
    try:
        from server.db import connect as db_connect

        with db_connect() as conn:
            conn.execute(
                "UPDATE calls SET transcript = ? WHERE id = ?",
                (text_out, call_id),
            )
    except Exception:
        logger.debug("transcript update after correction edit failed", exc_info=True)
    return item


def correction_stats(path: Path | None = None) -> dict[str, Any]:
    ensure_corrections_table(path)
    rows = list_corrections(limit=5000, path=path)
    audio_s = 0.0
    for row in rows:
        audio_s += max(0.0, float(row.get("t1") or 0.0) - float(row.get("t0") or 0.0))
    ready = len(rows) >= MIN_TRAIN_CORRECTIONS or audio_s >= MIN_TRAIN_AUDIO_S
    from server.asr_score import is_significant_correction

    open_calls: set[str] = set()
    resolved_calls: set[str] = set()
    unverified_corrections = 0
    significant = 0
    for row in rows:
        call_id = str(row.get("call_id") or "").strip()
        status = str(row.get("status") or "")
        resolved = status in {"approved", "silence"}
        if call_id and resolved:
            resolved_calls.add(call_id)
        elif call_id:
            open_calls.add(call_id)
        if not resolved:
            unverified_corrections += 1
        if is_significant_correction(row.get("before_text"), row.get("after_text")):
            significant += 1
    return {
        "count": len(rows),
        "audio_seconds": round(audio_s, 1),
        "min_corrections": MIN_TRAIN_CORRECTIONS,
        "min_audio_seconds": MIN_TRAIN_AUDIO_S,
        "train_ready": ready,
        "unverified_calls": len(open_calls),
        "unverified_corrections": unverified_corrections,
        "approved_calls": len(resolved_calls - open_calls),
        "significant_corrections": significant,
    }


def correction_pairs(limit: int = 80, path: Path | None = None) -> list[tuple[str, str]]:
    """Recent before→after pairs for prompt/post-pass bias."""
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    from server.asr_review import ignored_clip_ids

    ignored = ignored_clip_ids()
    for row in list_corrections(limit=limit, path=path):
        if str(row.get("id") or "") in ignored:
            continue
        before = " ".join((row.get("before_text") or "").split())
        after = " ".join((row.get("after_text") or "").split())
        if not before or not after or before == after:
            continue
        key = (before, after)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    return pairs


def correction_lexicon_terms(path: Path | None = None) -> list[str]:
    terms: list[str] = []
    for _before, after in correction_pairs(limit=40, path=path):
        for token in re.findall(r"[א-ת]{2,}", after):
            if token not in terms:
                terms.append(token)
    return terms


def _correction_key(text: str) -> str:
    return re.sub(r"[^\u0590-\u05FF0-9A-Za-z]+", "", text or "").lower()


def _safe_global_pair(before: str, after: str) -> bool:
    """Allow a saved correction to rewrite other transcripts only as a spelling fix.

    A correction belongs to the turn where it was made. Reusing it everywhere
    is safe only when the new text is a close spelling of the old text.
    Expanding "אני" into a sentence, or replacing "מה" with "אוקיי", changes
    words that were spoken, and the inserted phrase can make a real turn look
    like a repetition loop that is then discarded.
    """
    from difflib import SequenceMatcher

    source = _correction_key(before)
    target = _correction_key(after)
    if not source or not target:
        return False
    if SequenceMatcher(None, source, target).ratio() < 0.8:
        return False
    source_words = len(before.split())
    target_words = len(after.split())
    # A short everyday phrase ("אני אבדוק.") is specific to the turn it came from.
    if source_words < 3:
        from server.asr_enhance import _hebrew_vocab, _is_known_word

        vocab = _hebrew_vocab()
        changed = [w for w in re.findall(r"[א-ת]+", before) if w not in re.findall(r"[א-ת]+", after)]
        if vocab and all(_is_known_word(w, vocab) for w in changed):
            return False
    # A spelling fix keeps roughly the same number of words.
    if abs(target_words - source_words) > 1:
        return False
    return True


def apply_correction_pairs(text: str, path: Path | None = None) -> str:
    """Replace a whole-word span with its gold spelling when the change is a spelling fix."""
    out = text or ""
    for before, after in correction_pairs(limit=60, path=path):
        if not before or not _safe_global_pair(before, after):
            continue
        pattern = (
            r"(?<![\w\u0590-\u05FF])"
            + re.escape(before)
            + r"(?![\w\u0590-\u05FF])"
        )
        out = re.sub(pattern, lambda _match, replacement=after: replacement, out)
    return out


def _all_correction_rows(path: Path | None = None) -> list[dict[str, Any]]:
    """Every saved gold row. Training must not drop older corrections."""
    ensure_corrections_table(path)
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM asr_corrections ORDER BY created_at DESC"
        ).fetchall()
    return [row_to_dict(item) or {} for item in rows]


def _wav_seconds(path: Path) -> float:
    import wave

    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 16_000
            return handle.getnframes() / float(rate or 16_000)
    except Exception:
        return 0.0


def _token_key(text: str) -> str:
    return re.sub(r"[^\w\u0590-\u05FF]+", "", _norm_text(text), flags=re.UNICODE)


def align_gold_words(
    audio: Path,
    sentence: str,
    *,
    heard_words: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Place each gold word on the clip timeline.

    Whisper word times are only anchors. The trained sentence stays the gold text.
    """
    from difflib import SequenceMatcher

    gold = [part for part in _norm_text(sentence).split() if part]
    if not gold:
        return []
    heard = heard_words
    if heard is None:
        heard = _heard_words(audio)
    if not heard:
        return []
    gold_keys = [_token_key(part) for part in gold]
    heard_keys = [_token_key(str(item.get("text") or "")) for item in heard]
    matcher = SequenceMatcher(a=gold_keys, b=heard_keys, autojunk=False)
    timed: list[dict[str, Any] | None] = [None] * len(gold)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            src = heard[j1 + offset]
            timed[i1 + offset] = {
                "text": gold[i1 + offset],
                "t0": float(src.get("t0") or 0.0),
                "t1": float(src.get("t1") or src.get("t0") or 0.0),
            }
    duration = _wav_seconds(audio)
    for index, item in enumerate(timed):
        if item is None:
            continue
        if float(item["t1"]) - float(item["t0"]) > 3.0:
            timed[index] = None
    known = [index for index, item in enumerate(timed) if item is not None]
    if not known:
        return []
    for index, item in enumerate(timed):
        if item is not None:
            continue
        prev = next((timed[pos] for pos in range(index - 1, -1, -1) if timed[pos]), None)
        nxt = next((timed[pos] for pos in range(index + 1, len(timed)) if timed[pos]), None)
        start = float(prev["t1"]) if prev else 0.0
        end = float(nxt["t0"]) if nxt else duration
        if end < start:
            end = start
        timed[index] = {"text": gold[index], "t0": start, "t1": end}
    return [item for item in timed if item is not None]


def trim_window_to_gold(
    sentence: str,
    heard_words: list[dict[str, Any]],
    duration: float,
) -> tuple[float, float] | None:
    """Cut heard speech that sits before or after the gold words.

    A full rewrite often shares few words with the clip. That clip stays whole.
    A clip is trimmed only when the gold words match a middle span and the
    edges are extra speech.
    """
    from difflib import SequenceMatcher

    gold = [_token_key(part) for part in canonical_gold_text(sentence).split() if _token_key(part)]
    heard = [
        item
        for item in heard_words
        if _token_key(str(item.get("text") or ""))
    ]
    if len(gold) < 1 or len(heard) < 2 or duration <= 0.8:
        return None
    heard_keys = [_token_key(str(item.get("text") or "")) for item in heard]
    matcher = SequenceMatcher(a=gold, b=heard_keys, autojunk=False)
    matched_gold = 0
    matched_heard: list[int] = []
    matched_index: list[int] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        matched_gold += i2 - i1
        matched_heard.extend(range(j1, j2))
        matched_index.extend(range(i1, i2))
    need = 1 if len(gold) == 1 else max(2, (len(gold) + 1) // 2)
    if matched_gold < need or not matched_heard:
        return None
    first = min(matched_heard)
    last = max(matched_heard)
    # An unmatched gold word at an edge is usually the corrected word itself.
    # Its audio sits outside the matched span, so that side stays whole.
    cut_head = first > 0 and min(matched_index) == 0
    cut_tail = last < len(heard) - 1 and max(matched_index) == len(gold) - 1
    if not cut_head and not cut_tail:
        return None
    prefix = float(heard[first].get("t0") or 0.0) if cut_head else 0.0
    suffix_end = float(heard[last].get("t1") or heard[last].get("t0") or duration)
    suffix = max(0.0, duration - suffix_end) if cut_tail else 0.0
    if prefix < 0.35 and suffix < 0.35:
        return None
    t0 = max(0.0, prefix - 0.12) if cut_head else 0.0
    t1 = min(duration, suffix_end + 0.16) if cut_tail else float(duration)
    if t1 - t0 < 0.4 or duration - (t1 - t0) < 0.25:
        return None
    return t0, t1


def _heard_words(audio: Path) -> list[dict[str, Any]]:
    try:
        from server.mlx_gpu import mlx_transcribe

        result = mlx_transcribe(
            str(audio),
            path_or_hf_repo=MODEL,
            language="he",
            verbose=False,
            temperature=0.0,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
    except Exception:
        logger.debug("gold alignment decode failed for %s", audio, exc_info=True)
        return []
    words: list[dict[str, Any]] = []
    for seg in result.get("segments") or []:
        for word in seg.get("words") or []:
            text = str(word.get("word") or "").strip()
            if not text:
                continue
            words.append(
                {
                    "text": text,
                    "t0": float(word.get("start") or 0.0),
                    "t1": float(word.get("end") or 0.0),
                }
            )
    return words


def _gold_groups(timed: list[dict[str, Any]], max_seconds: float) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in timed:
        if current and float(word["t1"]) - float(current[0]["t0"]) > max_seconds:
            groups.append(current)
            current = [word]
        else:
            current.append(word)
    if current:
        groups.append(current)
    return groups


def _groups_fit_whisper(groups: list[list[dict[str, Any]]], seconds: float) -> bool:
    if not groups:
        return False
    for group in groups:
        t0 = max(0.0, float(group[0]["t0"]) - 0.05)
        t1 = min(seconds, float(group[-1]["t1"]) + 0.08)
        duration = t1 - t0
        if duration < 0.4 or duration > 30.0:
            return False
        if len(group) / duration > 4.5:
            return False
    return True


def _proportional_gold_groups(
    sentence: str, seconds: float, max_seconds: float
) -> list[list[dict[str, Any]]]:
    words = [part for part in _norm_text(sentence).split() if part]
    if not words or seconds <= 0:
        return []
    count = max(1, int((seconds + max_seconds - 0.01) // max_seconds))
    groups: list[list[dict[str, Any]]] = []
    for index in range(count):
        start = int(round(index * len(words) / count))
        end = int(round((index + 1) * len(words) / count))
        piece = words[start:end]
        if not piece:
            continue
        t0 = seconds * index / count
        t1 = seconds * (index + 1) / count
        step = (t1 - t0) / len(piece)
        groups.append(
            [
                {"text": word, "t0": t0 + offset * step, "t1": t0 + (offset + 1) * step}
                for offset, word in enumerate(piece)
            ]
        )
    return groups


def _word_span(word: dict[str, Any]) -> tuple[float, float]:
    """A word timestamp stretched across a silence is limited to the word itself."""
    t0 = float(word.get("t0") or 0.0)
    t1 = float(word.get("t1") or t0)
    if t1 < t0:
        t1 = t0
    if t1 - t0 > 1.5:
        t1 = t0 + 0.6
    return t0, t1


def pause_gold_groups(
    timed: list[dict[str, Any]],
    *,
    max_seconds: float = 18.0,
    pause_seconds: float = 0.8,
) -> list[list[dict[str, Any]]]:
    """Group aligned gold words into short turns, cutting at pauses and sentence ends."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for word in timed:
        start, _end = _word_span(word)
        if current:
            prev_start, prev_end = _word_span(current[-1])
            group_start = _word_span(current[0])[0]
            gap = start - prev_end
            ends_sentence = str(current[-1].get("text") or "").rstrip().endswith((".", "?", "!"))
            group_seconds = max(prev_end, start) - group_start
            too_long = _word_span(word)[1] - group_start > max_seconds
            pause = gap >= pause_seconds
            sentence_break = ends_sentence and group_seconds >= 8.0
            if pause or too_long or sentence_break:
                groups.append(current)
                current = [word]
                continue
        current.append(word)
    if current:
        groups.append(current)

    # Join neighbouring short pieces when the pause between them is small,
    # so a spoken number or a short reply stays in one clip.
    merged: list[list[dict[str, Any]]] = []
    for group in groups:
        if merged:
            start = _word_span(merged[-1][0])[0]
            end = _word_span(group[-1])[1]
            gap = _word_span(group[0])[0] - _word_span(merged[-1][-1])[1]
            previous_seconds = _word_span(merged[-1][-1])[1] - start
            short = previous_seconds < 6.0 or (end - _word_span(group[0])[0]) < 3.0
            fragment = len(group) <= 2 or len(merged[-1]) <= 2
            if short and end - start <= max_seconds and gap < (2.5 if fragment else 1.6):
                merged[-1].extend(group)
                continue
        merged.append(group)
    return merged


def split_gold_for_whisper(
    row: dict[str, Any],
    *,
    max_seconds: float = 18.0,
    heard_words: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cut a gold clip longer than Whisper's window, keeping the gold words."""
    audio = Path(str(row.get("audio") or ""))
    sentence = _norm_text(row.get("sentence"))
    seconds = _wav_seconds(audio)
    if seconds <= 30.0 or not sentence or not audio.exists():
        return [row]
    timed = align_gold_words(audio, sentence, heard_words=heard_words)
    groups = pause_gold_groups(timed, max_seconds=max_seconds) if timed else []
    if not groups:
        # Equal time slices put the wrong words on the audio, so an
        # unaligned long clip stays out of training.
        logger.warning("long gold clip was not aligned, skipped %s", audio)
        return []
    split_dir = gold_dir() / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    samples, rate = read_wav_f32(audio)
    out: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        t0 = max(0.0, _word_span(group[0])[0] - 0.15)
        t1 = min(seconds, max(_word_span(word)[1] for word in group) + 0.2)
        if t1 - t0 < 0.1 or t1 - t0 > 30.0:
            continue
        i0 = max(0, int(t0 * rate))
        i1 = min(int(samples.size), int(t1 * rate))
        if i1 <= i0:
            continue
        dest = split_dir / f"{row.get('id') or audio.stem}-{index}.wav"
        pcm = np.clip(samples[i0:i1], -32768, 32767).astype("<i2")
        write_wav_pcm16(dest, pcm.tobytes(), sample_rate=rate)
        chunk = dict(row)
        chunk["id"] = f"{row.get('id') or audio.stem}-{index}"
        chunk["audio"] = str(dest)
        chunk["sentence"] = " ".join(str(word["text"]) for word in group)
        chunk["split_t0"] = round(t0, 3)
        chunk["split_t1"] = round(t1, 3)
        out.append(chunk)
    return out


def split_stored_long_corrections(
    path: Path | None = None,
    *,
    correction_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Replace saved corrections longer than 30 seconds with short turn clips.

    The original row is copied to ``data/asr_gold/split_sources`` before it is
    replaced, and its audio file stays on disk.
    """
    ensure_corrections_table(path)
    with connect(path) as conn:
        rows = [
            row_to_dict(row) or {}
            for row in conn.execute("SELECT * FROM asr_corrections ORDER BY created_at").fetchall()
        ]
    report: list[dict[str, Any]] = []
    backup_dir = gold_dir() / "split_sources"
    from server.asr_review import ignored_clip_ids

    ignored = ignored_clip_ids()
    for row in rows:
        cid = str(row.get("id") or "")
        # New piece ids would lose the decision to ignore this clip.
        if cid in ignored:
            continue
        if correction_ids is not None and cid not in correction_ids:
            continue
        if str(row.get("status") or "") == "silence":
            continue
        seconds = float(row.get("t1") or 0.0) - float(row.get("t0") or 0.0)
        sentence = canonical_gold_text(row.get("after_text"))
        clip = _clip_full_path(str(row.get("clip_path") or ""))
        if seconds <= 30.0 or not sentence or clip is None or not clip.exists():
            continue
        chunks = split_gold_for_whisper(
            {
                "id": cid,
                "audio": str(clip),
                "sentence": sentence,
                "call_id": row.get("call_id") or "",
            }
        )
        if len(chunks) < 2 or any("split_t0" not in chunk for chunk in chunks):
            report.append({"id": cid, "pieces": 0, "skipped": True})
            continue
        kept = " ".join(str(chunk["sentence"]) for chunk in chunks).split()
        if kept != sentence.split():
            report.append({"id": cid, "pieces": 0, "skipped": True, "reason": "words missing"})
            continue

        backup_dir.mkdir(parents=True, exist_ok=True)
        (backup_dir / f"{cid}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        base_t0 = float(row.get("t0") or 0.0)
        new_rows = []
        for index, chunk in enumerate(chunks):
            piece_id = str(uuid.uuid4())
            dest = gold_dir() / f"{piece_id}.wav"
            dest.write_bytes(Path(str(chunk["audio"])).read_bytes())
            try:
                rel = str(dest.relative_to(ROOT))
            except ValueError:
                rel = str(dest)
            new_rows.append(
                (
                    piece_id,
                    row.get("call_id") or "",
                    row.get("speaker") or "mixed",
                    round(base_t0 + float(chunk["split_t0"]), 3),
                    round(base_t0 + float(chunk["split_t1"]), 3),
                    "",
                    chunk["sentence"],
                    rel,
                    row.get("status") or "approved",
                    row.get("adapter_id") or "",
                    row.get("created_at") or _now(),
                )
            )
        with connect(path) as conn:
            conn.execute("DELETE FROM asr_corrections WHERE id = ?", (cid,))
            conn.executemany(
                """
                INSERT INTO asr_corrections(
                  id, call_id, speaker, t0, t1, before_text, after_text,
                  clip_path, status, adapter_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                new_rows,
            )
        report.append(
            {
                "id": cid,
                "call_id": row.get("call_id") or "",
                "seconds": round(seconds, 1),
                "pieces": len(new_rows),
                "longest": round(max(item[4] - item[3] for item in new_rows), 1),
            }
        )
    return report


def export_training_rows(path: Path | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    try:
        from server.asr_score import load_gold_calls

        held_out = set(load_gold_calls())
    except Exception:
        held_out = set()
    from server.asr_review import ignored_clip_ids, load_review_state
    from server.asr_score import load_held_calls

    awaiting_review = set(load_held_calls())
    reviewed = (
        {k for k, v in load_review_state().items() if (v or {}).get("status") == "checked"}
        if awaiting_review
        else set()
    )
    ignored = ignored_clip_ids()
    held_clips = 0
    for row in _all_correction_rows(path):
        if str(row.get("id") or "") in ignored:
            continue
        if str(row.get("call_id") or "") in held_out:
            held_clips += 1
            continue
        if str(row.get("call_id") or "") in awaiting_review and str(row.get("id") or "") not in reviewed:
            continue
        clip = (row.get("clip_path") or "").strip()
        silence = str(row.get("status") or "") == "silence"
        sentence = "" if silence else canonical_gold_text(row.get("after_text"))
        if not clip or (not sentence and not silence):
            continue
        full = ROOT / clip if not Path(clip).is_absolute() else Path(clip)
        if not full.exists():
            continue
        key = (
            str(row.get("call_id") or ""),
            str(row.get("speaker") or ""),
            f"{float(row.get('t0') or 0.0):.1f}-{float(row.get('t1') or 0.0):.1f}",
            sentence,
        )
        if key in seen:
            continue
        seen.add(key)
        item = {
            "id": row.get("id"),
            "audio": str(full),
            "sentence": sentence,
            "silence": silence,
            "speaker": row.get("speaker") or "",
            "call_id": row.get("call_id") or "",
        }
        rows.extend(split_gold_for_whisper(item) if not silence else [item])
    if held_clips:
        logger.info("ASR train held out %s clips from gold-standard calls", held_clips)
    return rows


def _is_noop_correction(row: dict[str, Any]) -> bool:
    return _norm_text(row.get("before_text")) == _norm_text(row.get("after_text"))


def dedupe_corrections(path: Path | None = None) -> dict[str, int]:
    """Keep one gold row per overlapping call/speaker window (newest wins)."""
    ensure_corrections_table(path)
    removed = 0
    with connect(path) as conn:
        rows = [
            row_to_dict(r) or {}
            for r in conn.execute(
                "SELECT * FROM asr_corrections ORDER BY created_at DESC"
            ).fetchall()
        ]
        survivors: list[dict[str, Any]] = []
        for row in rows:
            t0 = float(row.get("t0") or 0.0)
            t1 = float(row.get("t1") or 0.0)
            call_id = str(row.get("call_id") or "")
            speaker = str(row.get("speaker") or "")
            replaced = False
            for idx, live in enumerate(survivors):
                same_window = (
                    str(live.get("call_id") or "") == call_id
                    and str(live.get("speaker") or "") == speaker
                    and _intervals_overlap(
                        t0,
                        t1,
                        float(live.get("t0") or 0.0),
                        float(live.get("t1") or 0.0),
                    )
                )
                if not same_window:
                    continue
                # Newest is already in survivors; drop this older overlapping row.
                # Exception: if the newer survivor is a noop and this older row is
                # a real rewrite, keep the rewrite instead.
                if _is_noop_correction(live) and not _is_noop_correction(row):
                    _delete_correction_row(conn, live)
                    survivors[idx] = row
                    removed += 1
                    replaced = True
                    break
                _delete_correction_row(conn, row)
                removed += 1
                replaced = True
                break
            if not replaced:
                survivors.append(row)
        kept = len(survivors)
    return {"kept": kept, "removed": removed}


def mark_corrections_used(adapter_id: str, path: Path | None = None) -> None:
    ensure_corrections_table(path)
    with connect(path) as conn:
        conn.execute(
            """
            UPDATE asr_corrections
            SET status = 'used_in_adapter', adapter_id = ?
            WHERE status IN ('applied', 'in_dataset')
            """,
            (adapter_id,),
        )


def create_train_job(path: Path | None = None) -> dict:
    ensure_corrections_table(path)
    job_id = str(uuid.uuid4())
    now = _now()
    stats = correction_stats(path=path)
    with connect(path) as conn:
        conn.execute(
            """
            INSERT INTO asr_train_jobs(
              id, status, progress, adapter_path, correction_count, error, created_at, updated_at
            ) VALUES (?, 'queued', 'ממתין להרצה', '', ?, '', ?, ?)
            """,
            (job_id, int(stats["count"]), now, now),
        )
        row = conn.execute(
            "SELECT * FROM asr_train_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return row_to_dict(row) or {}


def update_train_job(
    job_id: str,
    *,
    status: str | None = None,
    progress: str | None = None,
    adapter_path: str = "",
    error: str = "",
    path: Path | None = None,
) -> Optional[dict]:
    ensure_corrections_table(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM asr_train_jobs WHERE id = ?", (job_id,)
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            """
            UPDATE asr_train_jobs
            SET status = ?, progress = ?, adapter_path = ?, error = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                status if status is not None else row["status"],
                progress if progress is not None else row["progress"],
                adapter_path or row["adapter_path"],
                error if error else row["error"],
                _now(),
                job_id,
            ),
        )
        row = conn.execute(
            "SELECT * FROM asr_train_jobs WHERE id = ?", (job_id,)
        ).fetchone()
    return row_to_dict(row)


def latest_train_job(path: Path | None = None) -> Optional[dict]:
    ensure_corrections_table(path)
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM asr_train_jobs ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return row_to_dict(row) if row else None
