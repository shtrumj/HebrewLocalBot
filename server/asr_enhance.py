"""Context-aware ASR helpers: prompts, lexicon repair, optional BERT polish."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Iterable

logger = logging.getLogger(__name__)

BASE_HE_PROMPT = (
    "שיחת טלפון בעברית בחברת טרוט. פתיחה: טרוט שלום. "
    "ברכה: מה נשמע. שמות, טלפונים ושלוחות. "
    "מענה: הנכם מועברים לשירות ממוחשב."
)

# PBX/IVR + brand + common service Hebrew — always available for prompt + repair.
HE_DOMAIN_PHRASES: list[str] = [
    "טרוט שלום",
    "מה נשמע",
    "הנכם מועברים",
    "הינכם מועברים",
    "לשירות ממוחשב",
    "ממוחשב",
    "נא להשאיר שם",
    "שם חברה",
    "מספר טלפון",
    "ומספר טלפון",
    "נחזור אליכם",
    "ואנו נחזור אליכם",
    "בהקדם",
    "תחזרו אליי",
    "תחזרו עליי",
    "פותחת לך קריאה",
    "פותח לך קריאה",
]

HE_DOMAIN_TOKENS: list[str] = [
    "טרוט",
    "נשמע",
    "הנכם",
    "הינכם",
    "מועברים",
    "לשירות",
    "ממוחשב",
    "להשאיר",
    "חברה",
    "מספר",
    "ומספר",
    "טלפון",
    "ואנו",
    "נחזור",
    "אליכם",
    "בהקדם",
    "תחזרו",
    "עליי",
    "אליי",
    "אליזבת",
    "Elizabeth",
    "Enginirike",
    "אינג'ינירייק",
]

# Known Whisper garble → canonical (applied before fuzzy matching).
HE_GARBLE_MAP: dict[str, str] = {
    "ממוכשב": "ממוחשב",
    "ממוקשב": "ממוחשב",
    "ממוחשב.": "ממוחשב",
    "נתכם": "נחזור",
    "נחכם": "נחזור",
    "הנכם.": "הנכם",
    "טורוט": "טרוט",
    "טרוט.": "טרוט",
    "trott": "טרוט",
    "trot": "טרוט",
    "אליזבד": "אליזבת",
    "אליזבט": "אליזבת",
    "אליזבת'": "אליזבת",
    "elizabed": "אליזבת",
    "elizabeth": "אליזבת",
    "אינגיניו": "אינג'ינירייק",
    "אינגיניריק": "אינג'ינירייק",
    "אינגינייריק": "אינג'ינירייק",
    "enginirike": "Enginirike",
}

IVR_CONTEXT_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?:תודה|טורוט|trot|trott)\s+שלום", re.IGNORECASE),
        "טרוט שלום",
    ),
    (
        re.compile(r"קול\s+המועצה"),
        "כל המועצה",
    ),
    # After "טרוט שלום", Whisper often hears "מה שלום X" instead of "מה נשמע X".
    # Keep valid "מה שלומך/שלומכם".
    (
        re.compile(r"מה\s+שלום(?![מךכםה])"),
        "מה נשמע",
    ),
    # Mixed-audio garble of "אטפל אותם"
    (
        re.compile(r"אצטטל\s+אותם"),
        "אטפל אותם",
    ),
    (
        re.compile(r"אצטטל"),
        "אטפל",
    ),
    (
        re.compile(r"טרוט\s+שלום\.\s*שלום"),
        "טרוט שלום. שלום",
    ),
    (
        re.compile(r"נתכם\s+בהקדם"),
        "נחזור אליכם בהקדם",
    ),
    (
        re.compile(r"נחזור\s+אליכם\.\s*נתכם\s+בהקדם"),
        "נחזור אליכם בהקדם",
    ),
    (
        re.compile(r"ואנו\s+נחזור\s+אליכם\.\s*נחזור\s+בהקדם"),
        "ואנו נחזור אליכם בהקדם",
    ),
    (
        re.compile(r"איפה\s+אליזב[דטת']\w*", re.IGNORECASE),
        "איפה אליזבת",
    ),
    (
        re.compile(r"בחברת\s+אינג(?!['׳]?\s*יניר)", re.IGNORECASE),
        "בחברת אינג'ינירייק",
    ),
]

# Dialogue cues that mark the real start of a call turn (after office/TV bleed).
# Avoid bare "שלום" — it appears inside IVR repairs like "תודה שלום" → "טרוט שלום".
_DIALOGUE_START_RE = re.compile(
    r"(הלו[.!]?|האללו|אללו|בוקר\s+טוב|צהריים\s+טובים|ערב\s+טוב|"
    r"טרוט\s+שלום|מה\s+נשמע)"
)

_AGENT_ROLE_RE = re.compile(
    r"טרוט\s+שלום|פותח\w*\s+ל\w*\s+קריאה|בשמחה|אני\s+מחדש\w*|נחזור\s+אלי|"
    r"מה\s+קורה\s+מה\s+נשמע|מה\s+נשמע\s*\?|בסדר,?\s*מי\s+זאת|לא\s+מבינים\s+מילה"
)
_CUSTOMER_ROLE_RE = re.compile(
    r"יש\s+לי\s+תקלה|המייל\s+שלי|תחזרו\s+אליי|דחוף\s+לי|"
    r"בחברת\s+|אני\s+צריך\s+את\s+העזרה|לא\s+מקבל\s+מייל|"
    r"זו\s+\w+\s+מ|מדברת\s+|מהרשות|לפיתוח\s+כלכלי|טל\s*אביב|תל\s*אביב"
)


def strip_leading_background(text: str) -> str:
    """Drop same-channel background chatter before the first real greeting."""
    if not text:
        return text
    m = _DIALOGUE_START_RE.search(text)
    if not m or m.start() == 0 or m.start() > 90:
        return text
    preface = text[: m.start()].strip()
    if not preface:
        return text
    words = preface.split()
    if len(words) > 12:
        return text
    # Keep normal openers (שלום / תודה / טרוט) — only drop bleed/garble prefaces.
    if re.search(r"(שלום|תודה|טרוט|בוקר|הלו|האללו)", preface):
        return text
    if "..." in preface or re.search(r"בברק|מעבר\s+בין|רדיו|טלוויז", preface):
        return text[m.start() :].lstrip(" ,.-–—\t")
    # Short non-greeting garble before הלו/בוקר טוב.
    if len(words) <= 8:
        return text[m.start() :].lstrip(" ,.-–—\t")
    return text


def role_score_agent(text: str) -> int:
    return len(_AGENT_ROLE_RE.findall(text or ""))


def role_score_customer(text: str) -> int:
    return len(_CUSTOMER_ROLE_RE.findall(text or ""))


def maybe_swap_leg_labels(
    agent_text: str, caller_text: str
) -> bool:
    """True when MixMonitor files look role-reversed for this recording."""
    a_agent = role_score_agent(agent_text)
    a_cust = role_score_customer(agent_text)
    c_agent = role_score_agent(caller_text)
    c_cust = role_score_customer(caller_text)
    return (a_cust > a_agent and c_agent > c_cust) or (
        a_cust >= 2 and c_agent >= 1 and a_agent == 0
    )


def filter_whisper_segments(segments: list[dict]) -> list[dict]:
    """Drop weak leading Whisper segments (office bleed / noise hallucinations)."""
    if not segments:
        return []
    out: list[dict] = []
    started = False
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        # A leading non-Hebrew token ("Unterschied") is noise, not the call.
        if not started and not re.search(r"[א-ת]", text):
            continue
        ns = float(seg.get("no_speech_prob") or 0.0)
        lp = float(seg.get("avg_logprob") or 0.0)
        if not started:
            weak = (
                ns >= 0.45
                or lp <= -1.05
                or text.endswith("...")
                or (len(text) <= 24 and "..." in text)
            )
            if weak and not _DIALOGUE_START_RE.search(text):
                continue
            started = True
        out.append(seg)
    return out or list(segments)


def domain_lexicon() -> list[str]:
    """Static IVR/service vocabulary + user-managed recurring terms."""
    out: list[str] = []
    for item in HE_DOMAIN_PHRASES + HE_DOMAIN_TOKENS:
        if item not in out:
            out.append(item)
    try:
        from server.lexicon_store import custom_lexicon_terms

        for item in custom_lexicon_terms():
            if item not in out:
                out.append(item)
    except Exception:
        logger.debug("custom lexicon unavailable", exc_info=True)
    return out


def build_initial_prompt(
    *,
    language: str = "he",
    customer_name: str = "",
    known_terms: Iterable[str] | None = None,
    previous_text: str = "",
) -> str:
    parts: list[str] = []
    if language == "he":
        parts.append(BASE_HE_PROMPT)
    if customer_name:
        parts.append(f"שם הלקוח: {customer_name}.")
    terms = [t.strip() for t in (known_terms or []) if t and t.strip()]
    if language == "he":
        for tok in ("טרוט", "ממוחשב"):
            if tok not in terms:
                terms.append(tok)
        try:
            from server.corrections import correction_lexicon_terms

            for tok in correction_lexicon_terms():
                if tok not in terms:
                    terms.append(tok)
        except Exception:
            pass
    # A long IVR script in the prompt makes Whisper treat the first 30s as
    # that script and drop it. Keep only a few short extra words.
    base = " ".join(parts)
    selected: list[str] = []
    seen: set[str] = set()
    for term in terms:
        if term in seen or term in base:
            continue
        # Multi-word IVR lines ("נא להשאיר שם") make the first window look
        # like the recording already played that script, and Whisper drops it.
        if " " in term or len(term) > 16:
            continue
        trial = ", ".join(selected + [term])
        if len(trial) > 48:
            break
        seen.add(term)
        selected.append(term)
        if len(selected) >= 6:
            break
    if selected:
        parts.append("מילים: " + ", ".join(selected) + ".")
    prev = re.sub(r"\s+", " ", (previous_text or "").strip())
    if prev:
        parts.append(prev[-40:])
    prompt = " ".join(parts).strip()
    return prompt[:180]


def _is_generic_customer_name(name: str) -> bool:
    return bool(re.fullmatch(r"לקוח\s+\d+", (name or "").strip()))


def _looks_like_asr_garbage_name(name: str) -> bool:
    """Skip CRM names that are clearly copied from bad ASR snippets."""
    n = (name or "").strip()
    if not n or _is_generic_customer_name(n):
        return True
    # Too many tokens for a person/company label.
    if len(n.split()) > 4:
        return True
    # Known garble tokens should never enter the bias lexicon.
    if re.search(r"אצטטל|ממוכשב|נתכם", n):
        return True
    return False


def _terms_from_customer(row: dict) -> list[str]:
    terms: list[str] = []
    name = (row.get("name") or "").strip()
    company = (row.get("company") or "").strip()
    if name and not _looks_like_asr_garbage_name(name):
        terms.append(name)
        for part in name.split():
            if len(part) >= 3 and part not in terms:
                terms.append(part)
    if company and not _looks_like_asr_garbage_name(company):
        terms.append(company)
        for part in company.split():
            if len(part) >= 3 and part not in terms:
                terms.append(part)
    phones = (row.get("phones") or "").split(",")
    for phone in phones:
        phone = phone.strip()
        if len(phone) >= 7 and phone not in terms:
            terms.append(phone)
    return terms


def crm_lexicon(phone: str = "") -> list[str]:
    """Pull customer/company names and phones from CRM for prompting/repair."""
    terms: list[str] = []
    try:
        from server.crm import find_customer_by_phone, list_customers

        if phone:
            hit = find_customer_by_phone(phone)
            if hit:
                for term in _terms_from_customer(hit):
                    if term not in terms:
                        terms.append(term)
        rows = list_customers(limit=200)
    except Exception:
        logger.debug("crm lexicon unavailable", exc_info=True)
        return terms
    for row in rows:
        for term in _terms_from_customer(row):
            if term not in terms:
                terms.append(term)
    return terms


def _normalize_token(token: str) -> str:
    return re.sub(r"[^\w\u0590-\u05FF]+", "", token).lower()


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
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


_HE_TO_LATIN = str.maketrans(
    {
        "א": "a",
        "ב": "b",
        "ג": "g",
        "ד": "d",
        "ה": "h",
        "ו": "v",
        "ז": "z",
        "ח": "h",
        "ט": "t",
        "י": "y",
        "כ": "k",
        "ך": "k",
        "ל": "l",
        "מ": "m",
        "ם": "m",
        "נ": "n",
        "ן": "n",
        "ס": "s",
        "ע": "a",
        "פ": "p",
        "ף": "p",
        "צ": "ts",
        "ץ": "ts",
        "ק": "k",
        "ר": "r",
        "ש": "sh",
        "ת": "t",
    }
)


def _hebrew_to_latin_approx(text: str) -> str:
    return _normalize_token(text).translate(_HE_TO_LATIN)


def _token_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    shared = 0
    for x, y in zip(a, b):
        if x == y:
            shared += 1
        else:
            break
    shared_back = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x == y:
            shared_back += 1
        else:
            break
    # Prefix and suffix overlap on short tokens; don't count the same letters twice.
    longest = max(len(a), len(b))
    score = min(shared + shared_back, longest) / longest
    if abs(len(a) - len(b)) > 2:
        score *= 0.7
    # Bonus for containment of short stems.
    if len(a) >= 3 and len(b) >= 3 and (a in b or b in a):
        score = max(score, 0.8)
    # Edit-distance for near-miss Hebrew names (תורם↔שטרום, רוט↔טרוט).
    dist = _levenshtein(a, b)
    maxlen = max(len(a), len(b))
    if dist <= 2 and maxlen >= 3:
        score = max(score, 1.0 - (dist / maxlen))
    elif dist == 3 and maxlen >= 4:
        # One-off longer surname garble when lengths are close.
        score = max(score, 0.5)
    return score


def _phrase_correct(text: str, terms: list[str]) -> str:
    """Replace fuzzy multi-word windows with known CRM phrases (full names)."""
    multi = [t for t in terms if " " in t.strip() and len(t.split()) >= 2]
    if not multi or not text:
        return text
    tokens = text.split()
    norms = [_normalize_token(t) for t in tokens]
    for phrase in sorted(multi, key=len, reverse=True):
        parts = phrase.split()
        pnorms = [_normalize_token(p) for p in parts]
        width = len(parts)
        if width > len(tokens):
            continue
        best_i = -1
        best_score = 0.0
        for i in range(0, len(tokens) - width + 1):
            window = norms[i : i + width]
            ordered = [_token_similarity(window[j], pnorms[j]) for j in range(width)]
            # ASR often swaps given/family name order: "תורם יונתן" vs "יונתן שטרום".
            reversed_scores = [
                _token_similarity(window[j], pnorms[width - 1 - j]) for j in range(width)
            ]
            ordered_ok = min(ordered) >= 0.55 and (sum(ordered) / width) >= 0.78
            reversed_ok = (
                min(reversed_scores) >= 0.55 and (sum(reversed_scores) / width) >= 0.78
            )
            if not (ordered_ok or reversed_ok):
                continue
            avg = max(sum(ordered) / width, sum(reversed_scores) / width)
            if avg > best_score:
                best_score = avg
                best_i = i
        if best_i >= 0 and best_score >= 0.78:
            window = norms[best_i : best_i + width]
            # Don't rewrite already-valid domain tokens (הינכם vs הנכם).
            lexicon_norms = set(pnorms) | {
                _normalize_token(t) for t in terms if " " not in t
            }
            if all(w in lexicon_norms for w in window):
                continue
            # Never replace a higher-quality corrected window with a worse lexicon phrase.
            # (e.g. "אטפל אותם" must not become a stored ASR garble "אצטטל אותם").
            window_text = " ".join(tokens[best_i : best_i + width])
            phrase_text = " ".join(parts)
            if window_text == phrase_text:
                continue
            replaced = list(parts)
            # Preserve Hebrew conjunction prefix (ומספר → don't drop the ו).
            orig_first = _normalize_token(tokens[best_i])
            if (
                orig_first.startswith("ו")
                and not replaced[0].startswith("ו")
                and _normalize_token(replaced[0]) == orig_first[1:]
            ):
                replaced[0] = "ו" + replaced[0]
            tokens[best_i : best_i + width] = replaced
            norms[best_i : best_i + width] = [_normalize_token(t) for t in replaced]
            text = " ".join(tokens)
            tokens = text.split()
            norms = [_normalize_token(t) for t in tokens]
            continue
        # Loose 3-token window: strong first-name hit + fuzzy surname nearby.
        if width == 2 and len(tokens) >= 2:
            for i, norm in enumerate(norms):
                first_hit = _token_similarity(norm, pnorms[0])
                last_hit = _token_similarity(norm, pnorms[1])
                if first_hit < 0.9 and last_hit < 0.68:
                    continue
                # Search neighbors for the other part.
                for j in range(max(0, i - 2), min(len(tokens), i + 3)):
                    if j == i:
                        continue
                    other = norms[j]
                    # Only an adjacent pair. A gap would delete the words between
                    # them ("אשלם לכם מה" must not collapse into "מה נשמע").
                    if abs(i - j) != 1:
                        continue
                    # Exact first-name hit allows weaker surname near-miss (תורם↔שטרום).
                    if first_hit >= 0.9 and _token_similarity(other, pnorms[1]) >= 0.45:
                        lo, hi = sorted((i, j))
                        tokens[lo : hi + 1] = parts
                        text = " ".join(tokens)
                        tokens = text.split()
                        norms = [_normalize_token(t) for t in tokens]
                        break
                    if last_hit >= 0.68 and _token_similarity(other, pnorms[0]) >= 0.9:
                        lo, hi = sorted((i, j))
                        tokens[lo : hi + 1] = parts
                        text = " ".join(tokens)
                        tokens = text.split()
                        norms = [_normalize_token(t) for t in tokens]
                        break
                else:
                    continue
                break
    return text


def _merge_lexicon(lexicon: Iterable[str] | None) -> list[str]:
    terms: list[str] = []
    for t in domain_lexicon():
        if t not in terms:
            terms.append(t)
    src = lexicon if lexicon is not None else crm_lexicon()
    for t in src:
        t = (t or "").strip()
        if t and t not in terms:
            terms.append(t)
    return terms


def _apply_garble_and_context(text: str) -> str:
    if not text:
        return text
    tokens = text.split()
    fixed: list[str] = []
    for tok in tokens:
        bare = _normalize_token(tok)
        if bare in HE_GARBLE_MAP:
            lead = re.match(r"^\W*", tok).group(0) if re.match(r"^\W*", tok) else ""
            trail = re.search(r"\W*$", tok).group(0) if re.search(r"\W*$", tok) else ""
            fixed.append(f"{lead}{HE_GARBLE_MAP[bare]}{trail}")
        else:
            fixed.append(tok)
    out = " ".join(fixed)
    for pattern, repl in IVR_CONTEXT_REPAIRS:
        out = pattern.sub(repl, out)
    # Collapse duplicated IVR tail / missing object after garble map.
    out = re.sub(r"נחזור\s+בהקדם", "נחזור אליכם בהקדם", out)
    out = re.sub(
        r"נחזור\s+אליכם\.?\s*נחזור\s+אליכם\s+בהקדם",
        "נחזור אליכם בהקדם",
        out,
    )
    # After IVR repairs — drop office/TV bleed before the first real greeting.
    out = strip_leading_background(out)
    return out


def _preserves_heard_word(heard: str, replacement: str) -> bool:
    """A lexicon hit may fix a confusable letter, not a different consonant.

    ד/ת and כ/ח are letters the recognizer mixes up. ד/ע/ב are not, so
    להגיד stays להגיד even when להגיע is sitting in the lexicon.
    """
    if heard == replacement:
        return True
    if len(heard) != len(replacement):
        return True
    if sum(x != y for x, y in zip(heard, replacement)) != 1:
        return True
    return confusable_substitution(heard, replacement)


def lexicon_correct(text: str, lexicon: Iterable[str] | None = None) -> str:
    """Fuzzy-repair tokens/phrases toward IVR + CRM terms."""
    terms = _merge_lexicon(lexicon)
    if not text:
        return text
    text = _apply_garble_and_context(text)
    if not terms:
        return text
    text = _phrase_correct(text, terms)
    # Single-token terms only for per-token repair (avoid replacing with full names mid-word).
    single_terms = [t for t in terms if " " not in t.strip()]
    term_norms = {
        t: _normalize_token(t) for t in single_terms if len(_normalize_token(t)) >= 3
    }
    term_latin = {
        t: _hebrew_to_latin_approx(t)
        for t in single_terms
        if re.search(r"[\u0590-\u05FF]", t) and len(_normalize_token(t)) >= 3
    }

    def fix_token(token: str) -> str:
        norm = _normalize_token(token)
        if len(norm) < 3:
            return token
        # Exact phone digit rescue.
        digits = re.sub(r"\D", "", token)
        if len(digits) >= 7:
            for term in terms:
                if re.sub(r"\D", "", term) == digits:
                    return term
        best = None
        best_score = 0.0
        for term, tnorm in term_norms.items():
            if not tnorm:
                continue
            score = _token_similarity(norm, tnorm)
            # Latin ASR garble → Hebrew CRM term via rough transliteration.
            if re.fullmatch(r"[a-z0-9]+", norm) and term in term_latin:
                score = max(score, _token_similarity(norm, term_latin[term]))
            if score > best_score:
                best_score = score
                best = term
        # Exact lexicon hit — keep spoken form (הינכם/הנכם both valid).
        if norm in term_norms.values():
            return token
        if best and best_score >= 0.68 and _normalize_token(best) != norm:
            best_norm = _normalize_token(best)
            # A shorter lexicon word that is only a prefix/suffix of what was
            # heard is not a correction (שיהיה must not become היה).
            if len(norm) > len(best_norm) and (
                norm.endswith(best_norm) or norm.startswith(best_norm)
            ):
                return token
            if not _preserves_heard_word(norm, best_norm):
                return token
            lead = re.match(r"^\W*", token).group(0) if re.match(r"^\W*", token) else ""
            trail = re.search(r"\W*$", token).group(0) if re.search(r"\W*$", token) else ""
            return f"{lead}{best}{trail}"
        return token

    return " ".join(fix_token(tok) for tok in text.split())


@lru_cache(maxsize=1)
def _bert_available() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForMaskedLM, AutoTokenizer  # noqa: F401

        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _load_alephbert():
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    model_id = "onlplab/alephbert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id)
    model.eval()
    return tokenizer, model


def _lexicon_norms(lexicon: Iterable[str]) -> set[str]:
    norms: set[str] = set()
    for term in lexicon:
        for part in str(term).split():
            n = _normalize_token(part)
            if len(n) >= 2:
                norms.add(n)
    return norms


def _best_lexicon_score(norm: str, lexicon_norms: set[str]) -> float:
    if not norm:
        return 0.0
    if norm in lexicon_norms:
        return 1.0
    best = 0.0
    for term in lexicon_norms:
        if abs(len(term) - len(norm)) > 2:
            continue
        best = max(best, _token_similarity(norm, term))
        if best >= 0.95:
            break
    return best


def _is_hebrew_oov_candidate(tok: str, lexicon_norms: set[str]) -> bool:
    """True for suspicious Hebrew tokens that look like ASR garble."""
    bare = _normalize_token(tok)
    if len(bare) < 3:
        return False
    if not re.fullmatch(r"[\u0590-\u05FF]+", bare):
        return False
    if bare in lexicon_norms or bare in HE_GARBLE_MAP:
        return False
    # Close to a known domain/CRM term → lexicon_correct should have fixed it;
    # still allow BERT if score is mediocre.
    score = _best_lexicon_score(bare, lexicon_norms)
    if score >= 0.85:
        return False
    # Short odd tokens or weak lexicon affinity are polish candidates.
    if score < 0.55:
        return True
    # Mid-score near-misses (e.g. ממוכשב vs ממוחשב if map missed).
    return score < 0.72 and len(bare) >= 4


# A recognized word is only eligible for a context swap when the sentence
# model itself finds it a poor fit. Words that already score well stay put,
# even if some other word scores higher.
_CONTEXT_MARGIN = 2.5
_CONTEXT_MAX_ORIGINAL = 4.0
# Letters Whisper commonly confuses in Hebrew. A swap is allowed only inside
# one of these sets, so context cannot paraphrase the call.
_CONFUSIONS = (
    frozenset("אהע"),
    frozenset("כחק"),
    frozenset("טת"),
    frozenset("סש"),
    frozenset("בפ"),
    frozenset("כך"),
    frozenset("מם"),
    frozenset("נן"),
    frozenset("פף"),
    frozenset("צץ"),
)


def confusable_substitution(a: str, b: str) -> bool:
    """True when a and b differ by one letter from the same confusion set."""
    if not a or not b or a == b or len(a) != len(b):
        return False
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    if len(diffs) != 1:
        return False
    left, right = diffs[0]
    return any(left in group and right in group for group in _CONFUSIONS)


def choose_contextual_neighbor(
    original: str,
    scores: dict[str, float],
    margin: float = _CONTEXT_MARGIN,
    max_original: float = _CONTEXT_MAX_ORIGINAL,
) -> str:
    """Swap in a confusable letter only when context clearly prefers it.

    The original is kept when it already fits the sentence, and a higher
    scoring word is ignored unless it is a one-letter confusion of the word
    that was recognized.
    """
    base = scores.get(original)
    if base is None or base >= max_original:
        return original
    best = original
    best_score = base
    for word, score in scores.items():
        if not confusable_substitution(original, word):
            continue
        if score > best_score:
            best = word
            best_score = score
    if best != original and best_score - base >= margin:
        return best
    return original


def is_whole_hebrew_word(word: str) -> bool:
    """True when AlephBERT knows the token as one word, not a smashed syllable."""
    bare = _normalize_token(word)
    if not re.fullmatch(r"[א-ת]{2,}", bare):
        return True
    if not _bert_available():
        return True
    return _bert_single_id(bare) >= 0


def word_is_suspect(text: str, probability: float, *, max_prob: float = 0.6) -> bool:
    """A span needs another listen when it is not a word, or the model is unsure."""
    bare = _normalize_token(text)
    if not re.fullmatch(r"[א-ת]{2,}", bare):
        return False
    if not is_whole_hebrew_word(bare):
        return True
    return float(probability) < max_prob


def choose_spoken_span(
    original: list[dict],
    alternatives: list[list[dict]],
    *,
    real_word=is_whole_hebrew_word,
) -> list[dict]:
    """Keep the real-word reading with the stronger acoustic score.

    A confident real word stays. A non-word or a weak reading yields to an
    alternative whose words are all real and whose mean probability is higher.
    """

    def mean_p(words: list[dict]) -> float:
        if not words:
            return 0.0
        return sum(float(word.get("probability") or 0.0) for word in words) / len(words)

    def all_real(words: list[dict]) -> bool:
        return all(real_word(str(word.get("text") or "")) for word in words)

    if original and all_real(original) and mean_p(original) >= 0.6:
        return original
    best = original
    best_score = mean_p(original) if original and all_real(original) else -1.0
    for alternative in alternatives:
        if not alternative or not all_real(alternative):
            continue
        score = mean_p(alternative)
        if score > best_score:
            best = alternative
            best_score = score
    return best


@lru_cache(maxsize=4096)
def _confusable_variants(word: str) -> tuple[str, ...]:
    found: set[str] = set()
    for i, ch in enumerate(word):
        for group in _CONFUSIONS:
            if ch not in group:
                continue
            for alt in group:
                if alt != ch:
                    found.add(word[:i] + alt + word[i + 1 :])
    return tuple(found)


def _core_hebrew(token: str) -> tuple[str, str, str]:
    match = re.match(r"^(\W*)([א-ת]*)(\W*)$", token or "")
    if not match:
        return "", token or "", ""
    return match.group(1), match.group(2), match.group(3)


@lru_cache(maxsize=20000)
def _bert_single_id(word: str) -> int:
    tokenizer, _model = _load_alephbert()
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        return -1
    if tokenizer.decode([int(ids[0])]).strip() != word:
        return -1
    return int(ids[0])


def contextual_neighbor_polish(
    text: str,
    *,
    before: str = "",
    after: str = "",
    language: str = "he",
) -> str:
    """Rescore short Hebrew words against one-edit alternatives in context.

    `before` / `after` are neighboring turns. A one-word fragment such as a
    greeting has no context of its own; the surrounding turns supply it.
    """
    text = (text or "").strip()
    if language != "he" or not text or not _bert_available():
        return text
    focus = text.split()
    if not focus:
        return text
    left = [t for t in (before or "").split() if re.search(r"[א-ת]", t)][-12:]
    right = [t for t in (after or "").split() if re.search(r"[א-ת]", t)][:12]
    if not left and not right and len(text) < 8:
        return text
    try:
        import torch

        tokenizer, model = _load_alephbert()
    except Exception:
        logger.info("Hebrew BERT model not cached/available; skipping context polish")
        return text

    mask = tokenizer.mask_token or "[MASK]"

    def bare(token: str) -> str:
        _lead, core, _trail = _core_hebrew(token)
        return core or token

    out = list(focus)
    changed = False
    for i, tok in enumerate(list(out)):
        lead, core, trail = _core_hebrew(tok)
        if not re.fullmatch(r"[א-ת]{2,6}", core):
            continue
        window = (
            [bare(t) for t in left]
            + [bare(t) for t in out[:i]]
            + [mask]
            + [bare(t) for t in out[i + 1 :]]
            + [bare(t) for t in right]
        )
        window = [part for part in window if part]
        encoded = tokenizer(" ".join(window), return_tensors="pt")
        with torch.no_grad():
            logits = model(**encoded).logits
        mask_index = (encoded.input_ids == tokenizer.mask_token_id)[0].nonzero(
            as_tuple=True
        )[0]
        if len(mask_index) == 0:
            continue
        row = logits[0, int(mask_index[0])]
        origin = _bert_single_id(core)
        if origin < 0:
            continue
        scores = {core: float(row[origin])}
        for variant in _confusable_variants(core):
            vid = _bert_single_id(variant)
            if vid >= 0:
                scores[variant] = float(row[vid])
        chosen = choose_contextual_neighbor(core, scores)
        if chosen != core:
            out[i] = f"{lead}{chosen}{trail}"
            changed = True
    return " ".join(out) if changed else text


def polish_segments_with_context(
    segments: list[dict],
    *,
    language: str = "he",
) -> list[dict]:
    """Polish each turn using the turns around it, not the turn in isolation."""
    if not segments or language != "he":
        return segments
    texts = [(seg.get("text") or "").strip() for seg in segments]
    polished: list[str] = []
    for i, text in enumerate(texts):
        if not text:
            polished.append(text)
            continue
        before = " ".join(part for part in texts[max(0, i - 4) : i] if part)
        after = " ".join(part for part in texts[i + 1 : i + 5] if part)
        polished.append(
            contextual_neighbor_polish(
                text, before=before, after=after, language=language
            )
        )
    out: list[dict] = []
    for seg, new in zip(segments, polished):
        if new != (seg.get("text") or "").strip():
            seg = {**seg, "text": new}
        out.append(seg)
    return out


def bert_contextual_polish(
    text: str,
    language: str = "he",
    lexicon: Iterable[str] | None = None,
) -> str:
    """
    Hebrew BERT polish for Latin junk and invalid Hebrew OOV tokens.
    Lexicon repair runs first; BERT only fills remaining gaps.
    """
    text = (text or "").strip()
    if language != "he" or len(text) < 8 or not _bert_available():
        return text
    try:
        import torch

        tokenizer, model = _load_alephbert()
    except Exception:
        logger.info("Hebrew BERT model not cached/available; skipping polish")
        return text

    merged = _merge_lexicon(lexicon)
    tokens = lexicon_correct(text, lexicon=merged).split()
    if not tokens or len(tokens) > 100:
        return " ".join(tokens) if tokens else text

    he_present = any(re.search(r"[\u0590-\u05FF]", t) for t in tokens)
    if not he_present:
        return " ".join(tokens)

    changed = False
    out: list[str] = list(tokens)
    for i, tok in enumerate(list(out)):
        # Hebrew words are handled by contextual_neighbor_polish, which will
        # only swap a one-edit neighbor. Taking BERT's favorite word here
        # turns a greeting into whatever backchannel sits nearby.
        latin_junk = bool(re.fullmatch(r"[A-Za-z]{2,8}", tok)) and he_present
        if not latin_junk:
            continue
        masked = list(out)
        masked[i] = tokenizer.mask_token or "[MASK]"
        encoded = tokenizer(" ".join(masked), return_tensors="pt")
        with torch.no_grad():
            logits = model(**encoded).logits
        mask_index = (encoded.input_ids == tokenizer.mask_token_id)[0].nonzero(
            as_tuple=True
        )[0]
        if len(mask_index) == 0:
            continue
        top = torch.topk(logits[0, int(mask_index[0])], k=8)
        scores = top.values.tolist()
        pred = ""
        for rank, pred_id in enumerate(top.indices.tolist()):
            cand = tokenizer.decode([int(pred_id)]).strip()
            if not cand or cand == tok:
                continue
            if not re.search(r"[\u0590-\u05FF]", cand):
                continue
            margin_ok = rank == 0 and (
                len(scores) < 2 or (scores[0] - scores[1]) >= 0.5
            )
            if margin_ok:
                pred = cand
                break
        if not pred or pred == tok:
            continue
        out[i] = pred
        changed = True
    return " ".join(out) if changed else " ".join(tokens)


def enhance_transcript(
    text: str,
    *,
    language: str = "he",
    use_bert: bool = False,
    lexicon: Iterable[str] | None = None,
    context_before: str = "",
    context_after: str = "",
) -> str:
    repaired = lexicon_correct(text, lexicon=lexicon)
    try:
        from server.corrections import apply_correction_pairs
        from server.voice_catalog import collapse_stutter_text

        repaired = apply_correction_pairs(repaired)
        repaired = collapse_stutter_text(repaired)
    except Exception:
        pass
    if use_bert:
        repaired = contextual_neighbor_polish(
            repaired,
            before=context_before,
            after=context_after,
            language=language,
        )
        repaired = bert_contextual_polish(
            repaired, language=language, lexicon=lexicon
        )
        # Re-run cheap rules after BERT in case it left a near-miss.
        repaired = lexicon_correct(repaired, lexicon=lexicon)
        try:
            from server.corrections import apply_correction_pairs
            from server.voice_catalog import collapse_stutter_text

            repaired = apply_correction_pairs(repaired)
            repaired = collapse_stutter_text(repaired)
        except Exception:
            pass
    return repaired.strip()
