"""Screen training clips and cache the base model's alignment of each clip."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from server.config import MODEL, ROOT

ALIGN_CACHE_PATH = ROOT / "data" / "asr_align_cache.json"
QUALITY_PATH = ROOT / "data" / "asr_train_quality.json"

# Levels are RMS in 16-bit PCM units.
SILENT_RMS = 30.0
QUIET_RMS = 150.0
MIN_SECONDS = 0.5
MAX_CHARS_PER_SECOND = 25.0
FAST_CHARS_PER_SECOND = 17.0
SLOW_CHARS_PER_SECOND = 2.0
SLOW_MIN_SECONDS = 4.0


def clip_digest(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def spoken_chars(text: str) -> int:
    # A written digit takes about as long to say as three letters.
    chars = re.sub(r"[^\w]+", "", text or "")
    return len(chars) + 2 * sum(ch.isdigit() for ch in chars)


def assess_clip(
    waveform: np.ndarray,
    text: str,
    *,
    silence: bool = False,
    approved: bool = False,
    sample_rate: int = 16_000,
) -> dict[str, Any]:
    """Return ``{"action": keep|flag|drop, "reason": ...}`` for one clip."""
    samples = np.asarray(waveform, dtype=np.float64).reshape(-1)
    seconds = samples.size / float(sample_rate)
    rms = float(np.sqrt(np.mean(samples**2))) * 32768.0 if samples.size else 0.0
    chars = spoken_chars(text)
    rate = chars / seconds if seconds > 0 else 0.0
    result: dict[str, Any] = {
        "action": "keep",
        "reason": "",
        "seconds": round(seconds, 2),
        "rms": round(rms, 1),
        "chars_per_second": round(rate, 1),
    }
    if silence:
        return result

    def verdict(action: str, reason: str) -> dict[str, Any]:
        return {**result, "action": action, "reason": reason}

    if rms < SILENT_RMS:
        return verdict("drop", "השמע כמעט שקט לגמרי, אבל שמור לקליפ טקסט.")
    if seconds < MIN_SECONDS:
        return verdict("drop", f"הקליפ קצר מ־{MIN_SECONDS} שניות ({seconds:.2f}).")
    if rate > MAX_CHARS_PER_SECOND:
        return verdict("drop", f"יש יותר מדי טקסט ל־{seconds:.1f} שניות שמע.")
    if approved:
        return result
    if rms < QUIET_RMS:
        return verdict("flag", "השמע חלש מאוד. כדאי לוודא שהדיבור נשמע.")
    if rate > FAST_CHARS_PER_SECOND:
        return verdict("flag", f"הטקסט ארוך יחסית ל־{seconds:.1f} שניות שמע.")
    if seconds >= SLOW_MIN_SECONDS and rate < SLOW_CHARS_PER_SECOND:
        return verdict("flag", f"הטקסט קצר יחסית ל־{seconds:.1f} שניות שמע.")
    return result


def source_id(clip_id: str, known: Any) -> str:
    """Map a split piece id (``<id>-<n>``) back to its correction."""
    clip_id = str(clip_id or "")
    if clip_id in known:
        return clip_id
    head, _, tail = clip_id.rpartition("-")
    return head if tail.isdigit() and head in known else clip_id


class AlignCache:
    def __init__(self, path: Path | None = None, model: str = MODEL) -> None:
        self.path = Path(path or ALIGN_CACHE_PATH)
        self.model = model
        self.data = read_json(self.path)
        self.dirty = False
        self.hits = 0

    def heard(self, audio: Path, decode: Callable[[Path], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        key = f"{self.model}|{clip_digest(audio)}"
        cached = self.data.get(key)
        if isinstance(cached, list):
            self.hits += 1
            return cached
        words = decode(audio)
        # An empty result may be a failed decode, so it is retried next time.
        if words:
            self.data[key] = words
            self.dirty = True
        return words

    def save(self) -> None:
        if self.dirty:
            write_json(self.path, self.data)
            self.dirty = False


# A clip is hard when its own loss stays above this and well above the pass mean.
HIGH_CLIP_LOSS = 1.3
HIGH_CLIP_RATIO = 2.0
EXTRA_EDGE_WORDS = 3


def hard_hits(losses: list[float], means: list[float]) -> list[float]:
    """Losses after the first pass that stayed high, when that happened at least twice."""
    hits = [
        v for v, mean in list(zip(losses, means))[1:]
        if v >= max(HIGH_CLIP_LOSS, HIGH_CLIP_RATIO * mean)
    ]
    return hits if len(hits) >= 2 else []


def heard_text(words: list[dict[str, Any]]) -> str:
    text = " ".join(str(w.get("text") or "") for w in words or [])
    text = re.sub(r"[\u200e\u200f\u202a-\u202e]", "", text)
    text = re.sub(r"(?:^|\s)[\-–—]+(?=\S)", " ", text)
    return " ".join(text.split())


def extra_edge_words(sentence: str, heard: str) -> dict[str, Any] | None:
    """Gold words before or after what was heard that have no counterpart in the audio."""
    from difflib import SequenceMatcher

    from server.asr_score import _comparable, _words

    if not sentence or not heard:
        return None

    def split(text: str) -> str:
        return re.sub(r"(?<=[^\W\d])[.,?!]+(?=[^\W\d])", " ", text)

    gold, said = (_words(t) for t in _comparable(split(sentence), split(heard)))
    blocks = [b for b in SequenceMatcher(a=gold, b=said, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return None
    first, last = blocks[0], blocks[-1]
    gold_head, said_head = first.a, first.b
    gold_tail, said_tail = len(gold) - last.a - last.size, len(said) - last.b - last.size
    # Spelled numbers and names can differ in word count without extra speech.
    def excess(g: list[str], h: list[str]) -> int:
        if any(ch.isdigit() for w in g + h for ch in w) and h:
            return max(0, round((spoken_chars(" ".join(g)) - spoken_chars(" ".join(h))) / 4))
        return len(g) - len(h)

    head = excess(gold[:gold_head], said[:said_head])
    tail = excess(gold[len(gold) - gold_tail:], said[len(said) - said_tail:])
    if max(head, tail) < EXTRA_EDGE_WORDS:
        return None
    sides = [name for name, n in (("בתחילת", head), ("בסוף", tail)) if n >= EXTRA_EDGE_WORDS]
    where = "בתחילת ובסוף" if len(sides) == 2 else sides[0]
    count = sum(n for n in (head, tail) if n >= EXTRA_EDGE_WORDS)
    return {
        "words": count,
        "reason": f"{where} הטקסט יש כ־{count} מילים שלא זוהו בשמע. ייתכן שהן שייכות לדובר השני או לתור סמוך.",
    }
