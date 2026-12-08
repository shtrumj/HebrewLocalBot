"""Turn a greeting into the other person's name.

"אהלן סרגיי" is said *to* someone, so that name replaces לקוח/נציג on the
other side. A short form ("סרגי") grows into a longer name already known
for this person ("סרגיי").
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from server.asr_enhance import _FUNCTION_WORDS

_GREETING = re.compile(
    r"(?:^|[.!?]\s+)(?:אהלן|היי|הי|שלום|הלו|יאללה)\s+([א-ת]{2,12})"
)
_AT = re.compile(r"(?:אצל\s+|(?<=\s)ל)([א-ת]{4,12})")
_NOT_NAME = _FUNCTION_WORDS | {
    "נשמע",
    "אחי",
    "יאללה",
    "אהלן",
    "הלו",
    "בוקר",
    "ביי",
    "צחוק",
}


def _bare(text: str) -> str:
    return re.sub(r"[^\u0590-\u05FF]", "", text or "")


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return max(len(a), len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def addressed_name(text: str) -> str:
    """The name that follows a greeting, or empty."""
    match = _GREETING.search(text or "")
    if not match:
        return ""
    name = match.group(1)
    if name in _NOT_NAME or len(name) < 2:
        return ""
    return name


def name_candidates(texts: Iterable[str]) -> set[str]:
    """Names this person has already been called, plus אצל/ל־ forms."""
    found: set[str] = set()
    for text in texts:
        raw = text or ""
        greeted = addressed_name(raw)
        if greeted:
            found.add(greeted)
        for match in _AT.finditer(f" {raw}"):
            token = match.group(1)
            if token and token not in _NOT_NAME:
                found.add(token)
    return found


def complete_name(heard: str, candidates: Iterable[str]) -> str:
    """Grow a clipped name into the longer form we already know."""
    heard = _bare(heard)
    if not heard:
        return ""
    pool = {_bare(item) for item in candidates if _bare(item)}
    pool.discard(heard)
    longer = [
        item
        for item in pool
        if item.startswith(heard) and 0 < len(item) - len(heard) <= 3
    ]
    if longer:
        return max(longer, key=len)
    near = [
        item
        for item in pool
        if item.startswith(heard[:1])
        and len(item) >= len(heard)
        and _levenshtein(heard, item) == 1
    ]
    if len(near) != 1:
        return heard
    base = near[0]
    extended = [item for item in pool if item.startswith(base) and len(item) > len(base)]
    return max(extended, key=len) if extended else base


def known_names_for_phone(phone: str = "") -> list[str]:
    """Full names already used for this phone, plus real lexicon names."""
    found: set[str] = set()
    try:
        from server.lexicon_store import custom_lexicon_terms

        for term in custom_lexicon_terms():
            token = _bare(term)
            if token and token not in _NOT_NAME and len(token) >= 4:
                found.add(token)
    except Exception:
        pass
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) < 7:
        return sorted(found)
    try:
        from server.voice_catalog import CATALOG_ROOT, load_manifest, load_segments
    except Exception:
        return sorted(found)
    if not CATALOG_ROOT.exists():
        return sorted(found)
    for path in CATALOG_ROOT.iterdir():
        if not path.is_dir():
            continue
        manifest = load_manifest(path.name)
        values = {
            re.sub(r"\D", "", str(manifest.get(key) or ""))
            for key in ("caller", "connected_line", "source_phone")
        }
        if digits not in values:
            continue
        texts = [str(seg.get("text") or "") for seg in load_segments(path.name)]
        found.update(name_candidates(texts))
    return sorted(found)


def speaker_names(
    segments: list[dict[str, Any]],
    known_names: Iterable[str] | None = None,
) -> dict[str, str]:
    """Map caller/agent to the name the other person used for them."""
    texts = [str(seg.get("text") or "") for seg in segments]
    pool = name_candidates(texts)
    pool.update(name_candidates([str(item) for item in (known_names or [])]))
    # Known full names are also candidates even when they were not greeted.
    for item in known_names or []:
        token = _bare(str(item))
        if token and token not in _NOT_NAME and len(token) >= 4:
            pool.add(token)
    names: dict[str, str] = {}
    for seg, text in zip(segments, texts):
        heard = addressed_name(text)
        if not heard:
            continue
        speaker = str(seg.get("speaker") or "")
        other = {"agent": "caller", "caller": "agent"}.get(speaker, "")
        if not other or names.get(other):
            continue
        names[other] = complete_name(heard, pool)
    return names
