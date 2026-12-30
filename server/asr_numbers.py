"""Compare spoken Hebrew numbers with digits when scoring transcripts."""

from __future__ import annotations

import re

_UNITS = {
    "אפס": 0, "אחת": 1, "אחד": 1, "שתיים": 2, "שתים": 2, "שניים": 2, "שנים": 2,
    "שתי": 2, "שני": 2, "שלוש": 3, "שלש": 3, "שלושה": 3, "שלשה": 3, "שלושת": 3,
    "ארבע": 4, "ארבעה": 4, "ארבעת": 4, "חמש": 5, "חמישה": 5, "חמשה": 5, "חמשת": 5,
    "שש": 6, "שישה": 6, "ששה": 6, "ששת": 6, "שבע": 7, "שבעה": 7, "שבעת": 7,
    "שמונה": 8, "שמונת": 8, "תשע": 9, "תשעה": 9, "תשעת": 9,
}
_TEN = {"עשר": 10, "עשרה": 10, "עשרת": 10}
_TENS = {
    "עשרים": 20, "שלושים": 30, "שלשים": 30, "ארבעים": 40, "חמישים": 50,
    "שישים": 60, "ששים": 60, "שבעים": 70, "שמונים": 80, "תשעים": 90,
}
_FIXED = {"מאה": 100, "מאתיים": 200, "מאתים": 200, "אלף": 1000, "אלפיים": 2000, "אלפים": 2000}
_WORDS = {**_UNITS, **_TEN, **_TENS, **_FIXED}
# Ordinary words that only count as numbers inside a longer number.
_WEAK = {"שנים", "אלפים"}
_PREFIXES = ("וכש", "וש", "וב", "ול", "ומ", "וכ", "וה", "כש", "שב", "ו", "ב", "ל", "מ", "כ", "ש", "ה")
_TOKEN = re.compile(r"[\u05d0-\u05ea]+|\d+")
_GAP = re.compile(r"[\s,.\-–—/:]*")


def _read(word: str, inner: bool = False):
    """(prefix, bare word) for a number word."""
    if word in _WORDS or (inner and word in ("מאות", "אלפים")):
        return "", word
    for p in _PREFIXES:
        rest = word[len(p):]
        if word.startswith(p) and (rest in _WORDS or (inner and rest in ("מאות", "אלפים"))):
            if inner and p != "ו":
                return None
            if rest in _WEAK and p != "ו":
                return None
            return p, rest
    return None


def _parse(tokens, text, i):
    """Read one number starting at token i. Returns (prefix, value, end)."""
    first = _read(tokens[i].group())
    if not first:
        return None
    prefix, word = first
    total, last, j = 0, "", i

    def peek(k):
        if k >= len(tokens) or text[tokens[k - 1].end():tokens[k].start()].strip():
            return None
        return _read(tokens[k].group(), inner=True)

    while True:
        nxt = peek(j + 1)
        nw = nxt[1] if nxt and not nxt[0] else ""
        if word in _UNITS:
            v = _UNITS[word]
            if nw in ("מאות", "אלפים") and v >= 3:
                scale = 100 if nw == "מאות" else 1000
                if last and (last != "k" or scale != 100):
                    return prefix, total, j
                total += v * scale; last = "h" if scale == 100 else "k"; j += 2
            elif nw in ("עשר", "עשרה") and v >= 1:
                return prefix, total + 10 + v, j + 2
            else:
                return prefix, total + v, j + 1
        elif word in _FIXED:
            v = _FIXED[word]
            if last and not (last == "k" and v < 1000):
                return prefix, total, j
            total += v; last = "h" if v < 1000 else "k"; j += 1
        elif word in _TENS:
            total += _TENS[word]; last = "t"; j += 1
        else:
            return prefix, total + 10, j + 1
        nxt = peek(j)
        if not nxt:
            return prefix, total, j
        _, word = nxt
        if word in _UNITS and last == "t" and _UNITS[word] == 0:
            return prefix, total, j
        if last == "t" and word not in _UNITS:
            return prefix, total, j


def _numbers(text: str):
    """Runs of adjacent numbers: [(start, end, prefix, digits)]."""
    tokens = list(_TOKEN.finditer(text))
    items = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.group().isdigit():
            before = text[:tok.start()]
            m = re.search(r"(?:^|(?<=[\s,.]))((?:ו?[בלמכשה]|וש|כש|שב|ו))[\s\-–־]*$", before)
            start, prefix = (m.start(1), m.group(1)) if m else (tok.start(), "")
            items.append((start, tok.end(), prefix, tok.group()))
            i += 1
            continue
        parsed = _parse(tokens, text, i)
        if not parsed:
            i += 1
            continue
        prefix, value, end = parsed
        if end == i + 1 and _read(tok.group())[1] in _WEAK:
            i += 1
            continue
        items.append((tok.start(), tokens[end - 1].end(), prefix, str(value)))
        i = end
    runs = []
    for it in items:
        if runs and not it[2] and _GAP.fullmatch(text, runs[-1][1], it[0]):
            s, _, p, d = runs[-1]
            runs[-1] = (s, it[1], p, d + it[3])
        else:
            runs.append(it)
    return runs


def _apply(text, runs):
    out, pos = [], 0
    for s, e, p, d in runs:
        out += [text[pos:s], f" {p}{d} "]
        pos = e
    out.append(text[pos:])
    return "".join(out)


def fold_numbers(a: str, b: str) -> tuple[str, str]:
    """Write numbers as digits on both sides when either side used digits."""
    if not (re.search(r"\d", a) or re.search(r"\d", b)):
        return a, b
    return _apply(a, _numbers(a)), _apply(b, _numbers(b))
