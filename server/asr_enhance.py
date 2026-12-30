"""Context-aware ASR helpers: prompts, lexicon repair, optional BERT polish."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_BIDI_RE = re.compile(r"[\u200e\u200f\u202a-\u202e]")
_TOKEN_STRIP = ".,?!;:\"'()[]"
_SHORT_ACK_RE = re.compile(
    r"^(כן|לא|אוקיי|אוקי|בסדר|תודה|תודה הרבה|שלום|הלו|רגע|טוב|יופי|סבבה)[\.!]?$",
    re.IGNORECASE,
)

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
    # IT / fault phrases — keep 3+ words so fuzzy phrase repair
    # does not rewrite short fillers (רגע ↛ נתקע via "המחשב נתקע").
    "ננעל לי המחשב",
    "נתקע לי המחשב",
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

# Latin brand (lower) → Hebrew/phonetic ASR mishears. Applied only when that
# brand is in the active lexicon (custom dictionary / CRM), so adding
# "AnyDesk" actually rewrites «בין הידך» etc. Fuzzy token match cannot:
# Hebrew tokens share almost no edit distance with Latin "AnyDesk".
# Values: (pattern, repl) where repl may use "{c}" for the lexicon spelling.
LATIN_BRAND_HE_ALIASES: dict[str, list[tuple[re.Pattern[str], str]]] = {
    "anydesk": [
        (re.compile(r"בין\s+הידך", re.IGNORECASE), "{c}"),
        (re.compile(r"בין\s+הידיים", re.IGNORECASE), "{c}"),
        # Whisper often hears "be-AnyDesk" as the Hebrew phrase «בני דוד».
        (re.compile(r"בני\s*[\-]?\s*דוד", re.IGNORECASE), "ב{c}"),
        (re.compile(r"בנידוד", re.IGNORECASE), "ב{c}"),
        (re.compile(r"אני\s*דסק\w*", re.IGNORECASE), "{c}"),
        (re.compile(r"אנידסק\w*", re.IGNORECASE), "{c}"),
        (re.compile(r"אניי?\s*[\-_]?\s*דסק\w*", re.IGNORECASE), "{c}"),
        (re.compile(r"any[\s\-]?desk\w*", re.IGNORECASE), "{c}"),
    ],
}

# Desk opener: Whisper often hears "טרוט שלום" as "תראו את שלום" / "תראו שלום".
DESK_GREETING_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?:תודה|טורוט|trot|trott)\s+שלום", re.IGNORECASE),
        "טרוט שלום",
    ),
    (
        re.compile(r"תרא[הוי]?\s+את\s+שלום"),
        "טרוט שלום",
    ),
    (
        re.compile(r"תרא[הוי]?\s+שלום"),
        "טרוט שלום",
    ),
    (
        re.compile(r"תרו+ט\s+שלום"),
        "טרוט שלום",
    ),
    (
        re.compile(r"תראות\s+שלום"),
        "טרוט שלום",
    ),
    # ט/ת and ט/ד swaps: "תורד שלום", "תורט שלום", "תורת שלום", "טורד שלום".
    (
        re.compile(r"תור[דטת]\s+שלום"),
        "טרוט שלום",
    ),
    (
        re.compile(r"טור[דט]\s+שלום"),
        "טרוט שלום",
    ),
    # Gold: "תורות שלום, את אושר" and this desk's "תורות הרבה שלום".
    (
        re.compile(r"תורות\s+(?:הרבה\.?\s*)?שלום"),
        "טרוט שלום",
    ),
    # Gold: "תודה הרבה שלום." / "תודה הרבה. שלום."
    # The clean desk channel is heard as "תודה רבה שלום" (ר, not ה).
    # Bare "תודה רבה" / "תודה הרבה" with no שלום stays a real thank-you.
    (
        re.compile(r"תודה\s+ה?רבה\.?\s*שלום"),
        "טרוט שלום",
    ),
]

# Whisper often hears "ננעל לי המחשב" as "נענה לי המחשב".
IT_FAULT_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"נענה\s+לי\s+המחשב"),
        "ננעל לי המחשב",
    ),
    (
        re.compile(r"נענ[הע]\s+לי\s+המחשב"),
        "ננעל לי המחשב",
    ),
]

IVR_CONTEXT_REPAIRS: list[tuple[re.Pattern[str], str]] = [
    *DESK_GREETING_REPAIRS,
    *IT_FAULT_REPAIRS,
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


def _tokenize_he(text: str) -> list[str]:
    cleaned = _BIDI_RE.sub("", text or "")
    return [
        tok.strip(_TOKEN_STRIP)
        for tok in cleaned.split()
        if tok.strip(_TOKEN_STRIP)
    ]


def is_repetition_hallucination(text: str) -> bool:
    """True for Whisper loop nonsense (e.g. repeating «חברה גולדן הכנסת…»)."""
    tokens = _tokenize_he(text)
    n = len(tokens)
    if n < 6:
        return False
    unique_ratio = len(set(tokens)) / n
    # Long low-diversity loops are almost never real dialogue.
    if n >= 16 and unique_ratio < 0.25:
        return True
    if n >= 12 and unique_ratio < 0.2:
        return True
    # Multi-word phrase loops (including short bleeds of a longer loop).
    for gram_n in (3, 4, 5):
        if n < gram_n * 2:
            continue
        counts: dict[tuple[str, ...], int] = {}
        for i in range(n - gram_n + 1):
            gram = tuple(tokens[i : i + gram_n])
            counts[gram] = counts.get(gram, 0) + 1
        if not counts:
            continue
        top = max(counts.values())
        if top >= 3:
            return True
        # Two full repeats that cover most of the segment (bleed of a TV loop).
        if top >= 2 and top * gram_n >= n * 0.5 and unique_ratio <= 0.65:
            return True
    return False


def segment_window_rms(
    wav_path: Path | str | None = None,
    t0: float = 0.0,
    t1: float = 0.0,
    *,
    samples: Any = None,
    sample_rate: int = 16000,
) -> float:
    """PCM16 mono RMS for [t0, t1). Prefers in-memory samples when provided."""
    start = max(0.0, float(t0) or 0.0)
    end = max(start, float(t1) or start)
    if samples is not None:
        try:
            import numpy as np

            arr = np.asarray(samples, dtype=np.float64).reshape(-1)
            i0 = int(start * sample_rate)
            i1 = int(end * sample_rate)
            chunk = arr[i0:i1]
            if chunk.size == 0:
                return 0.0
            return float(np.sqrt(np.mean(np.square(chunk))))
        except Exception:
            logger.debug("segment_window_rms samples failed", exc_info=True)
            return 0.0
    if not wav_path:
        return 0.0
    path = Path(wav_path)
    if not path.is_file():
        return 0.0
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or sample_rate
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            nframes = handle.getnframes()
            i0 = min(nframes, max(0, int(start * rate)))
            i1 = min(nframes, max(i0, int(end * rate)))
            handle.setpos(i0)
            raw = handle.readframes(i1 - i0)
        if width != 2 or not raw:
            return 0.0
        import array

        samples_arr = array.array("h")
        samples_arr.frombytes(raw)
        if channels > 1:
            # Mix to mono.
            vals = [
                sum(samples_arr[i : i + channels]) / channels
                for i in range(0, len(samples_arr), channels)
            ]
        else:
            vals = samples_arr
        if not vals:
            return 0.0
        return math.sqrt(sum(float(v) * float(v) for v in vals) / len(vals))
    except Exception:
        logger.debug("segment_window_rms wav failed for %s", wav_path, exc_info=True)
        return 0.0


def _speech_median_rms(
    segments: list[dict],
    *,
    speaker: str,
    audio_by_speaker: dict[str, Path | str] | None,
    samples_by_speaker: dict[str, Any] | None,
    sample_rate: int,
) -> float:
    """Median RMS of non-loop segments for this speaker (fallback: mixed)."""
    values: list[float] = []
    for seg in segments:
        if (seg.get("speaker") or "") != speaker:
            continue
        text = (seg.get("text") or "").strip()
        if not text or is_repetition_hallucination(text):
            continue
        rms = _resolve_seg_rms(
            seg,
            speaker=speaker,
            audio_by_speaker=audio_by_speaker,
            samples_by_speaker=samples_by_speaker,
            sample_rate=sample_rate,
        )
        if rms >= 400.0:
            values.append(rms)
    if not values:
        return 0.0
    values.sort()
    return values[len(values) // 2]


def _resolve_seg_rms(
    seg: dict,
    *,
    speaker: str,
    audio_by_speaker: dict[str, Path | str] | None,
    samples_by_speaker: dict[str, Any] | None,
    sample_rate: int,
) -> float:
    t0 = float(seg.get("t0") or 0.0)
    t1 = float(seg.get("t1") or t0)
    samples = None
    wav = None
    if samples_by_speaker:
        samples = samples_by_speaker.get(speaker)
        if samples is None:
            samples = samples_by_speaker.get("mixed")
    if audio_by_speaker:
        wav = audio_by_speaker.get(speaker) or audio_by_speaker.get("mixed")
    return segment_window_rms(
        wav, t0, t1, samples=samples, sample_rate=sample_rate
    )


def _kind_available(
    kind: str,
    *,
    audio_by_speaker: dict[str, Path | str] | None,
    samples_by_speaker: dict[str, Any] | None,
) -> bool:
    if samples_by_speaker and samples_by_speaker.get(kind) is not None:
        return True
    if audio_by_speaker and audio_by_speaker.get(kind):
        return True
    return False


def _rms_for_kind(
    seg: dict,
    kind: str,
    *,
    audio_by_speaker: dict[str, Path | str] | None,
    samples_by_speaker: dict[str, Any] | None,
    sample_rate: int,
) -> float | None:
    """RMS of one recording. None when that leg was not supplied."""
    if not _kind_available(
        kind,
        audio_by_speaker=audio_by_speaker,
        samples_by_speaker=samples_by_speaker,
    ):
        return None
    t0 = float(seg.get("t0") or 0.0)
    t1 = float(seg.get("t1") or t0)
    samples = samples_by_speaker.get(kind) if samples_by_speaker else None
    wav = audio_by_speaker.get(kind) if audio_by_speaker else None
    return segment_window_rms(
        wav, t0, t1, samples=samples, sample_rate=sample_rate
    )


def _louder_speech_leg(
    seg: dict,
    *,
    labeled: str,
    labeled_rms: float,
    audio_by_speaker: dict[str, Path | str] | None,
    samples_by_speaker: dict[str, Any] | None,
    sample_rate: int,
    min_rms: float,
) -> tuple[str, float] | None:
    """Find another leg that actually contains the speech of a quiet label.

    Live commits follow the last side-leg burst. A caller sentence can be
    stored as agent, then the silent agent WAV makes the energy filter delete
    real speech. Keep the line when mixed or the other leg is loud.
    """
    best_kind = ""
    best_rms = labeled_rms
    for kind in ("caller", "agent", "mixed"):
        if kind == labeled:
            continue
        other = _rms_for_kind(
            seg,
            kind,
            audio_by_speaker=audio_by_speaker,
            samples_by_speaker=samples_by_speaker,
            sample_rate=sample_rate,
        )
        if other is None:
            continue
        if other > best_rms:
            best_rms = other
            best_kind = kind
    if not best_kind or best_rms < min_rms:
        return None
    if best_rms < max(400.0, labeled_rms * 2.5):
        return None
    speaker = best_kind
    if speaker == "mixed":
        caller = _rms_for_kind(
            seg,
            "caller",
            audio_by_speaker=audio_by_speaker,
            samples_by_speaker=samples_by_speaker,
            sample_rate=sample_rate,
        )
        agent = _rms_for_kind(
            seg,
            "agent",
            audio_by_speaker=audio_by_speaker,
            samples_by_speaker=samples_by_speaker,
            sample_rate=sample_rate,
        )
        if caller is not None or agent is not None:
            caller_rms = caller or 0.0
            agent_rms = agent or 0.0
            if caller_rms >= 400.0 and caller_rms >= agent_rms:
                speaker = "caller"
            elif agent_rms >= 400.0 and agent_rms > caller_rms:
                speaker = "agent"
    return speaker, best_rms


def drop_noise_hallucinations(
    segments: list[dict],
    *,
    audio_by_speaker: dict[str, Path | str] | None = None,
    samples_by_speaker: dict[str, Any] | None = None,
    sample_rate: int = 16000,
) -> list[dict]:
    """Remove mid-call Whisper loops and quiet-background false speech.

    Drops a segment when either:
    - text is a high-repetition hallucination loop, or
    - window RMS is below max(400, 0.12 * median speech RMS) for that leg.
    """
    if not segments:
        return []
    has_audio = bool(audio_by_speaker) or bool(samples_by_speaker)
    median_cache: dict[str, float] = {}
    kept: list[dict] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        if is_repetition_hallucination(text):
            logger.info(
                "drop repetition hallucination speaker=%s t0=%.1f text=%s",
                seg.get("speaker"),
                float(seg.get("t0") or 0.0),
                text[:80],
            )
            continue
        if has_audio:
            speaker = str(seg.get("speaker") or "mixed")
            if speaker not in median_cache:
                median_cache[speaker] = _speech_median_rms(
                    segments,
                    speaker=speaker,
                    audio_by_speaker=audio_by_speaker,
                    samples_by_speaker=samples_by_speaker,
                    sample_rate=sample_rate,
                )
            median = median_cache[speaker]
            if median <= 0 and "mixed" not in median_cache:
                median_cache["mixed"] = _speech_median_rms(
                    segments,
                    speaker="mixed",
                    audio_by_speaker=audio_by_speaker,
                    samples_by_speaker=samples_by_speaker,
                    sample_rate=sample_rate,
                )
                # Fall back to any speaker's median if this leg has none.
                if median <= 0:
                    for other, val in median_cache.items():
                        if val > 0:
                            median = val
                            break
            rms = _resolve_seg_rms(
                seg,
                speaker=speaker,
                audio_by_speaker=audio_by_speaker,
                samples_by_speaker=samples_by_speaker,
                sample_rate=sample_rate,
            )
            dur = max(0.0, float(seg.get("t1") or 0.0) - float(seg.get("t0") or 0.0))
            tokens = _tokenize_he(text)
            unique_ratio = (len(set(tokens)) / len(tokens)) if tokens else 1.0
            # Soft real speech (e.g. «תודה הרבה») must not be dropped on energy alone.
            # Energy drops quiet windows that also look sparse / loop-like, or are long
            # near-silence with a fabricated sentence.
            hard_thr = max(250.0, 0.08 * median) if median > 0 else 250.0
            soft_thr = max(400.0, 0.12 * median) if median > 0 else 400.0
            energy_drop = False
            bare = " ".join(tokens)
            short_ack = bool(_SHORT_ACK_RE.match(bare))
            # Zero-width / click-timed fragments left by word merge bugs.
            if dur < 0.08 and len(tokens) <= 6 and not short_ack:
                energy_drop = True
            # Near-silent scraps (TV bleed fragments like «חברי הכנסת»).
            elif (
                rms < 150.0
                and dur >= 0.05
                and len(tokens) <= 6
                and not short_ack
                and not _DIALOGUE_START_RE.search(text)
            ):
                energy_drop = True
            elif rms > 0 and dur >= 2.0 and rms < hard_thr and not short_ack:
                energy_drop = True
            elif (
                rms > 0
                and dur >= 1.0
                and rms < soft_thr
                and not short_ack
                and (unique_ratio <= 0.45 or len(tokens) >= 12)
            ):
                energy_drop = True
            if energy_drop:
                rescued = _louder_speech_leg(
                    seg,
                    labeled=speaker,
                    labeled_rms=rms,
                    audio_by_speaker=audio_by_speaker,
                    samples_by_speaker=samples_by_speaker,
                    sample_rate=sample_rate,
                    min_rms=hard_thr,
                )
                if rescued is not None:
                    new_speaker, heard_rms = rescued
                    logger.info(
                        "keep cross-leg speech labeled=%s heard=%s t0=%.1f labeled_rms=%.1f heard_rms=%.1f",
                        speaker,
                        new_speaker,
                        float(seg.get("t0") or 0.0),
                        rms,
                        heard_rms,
                    )
                    kept.append({**seg, "speaker": new_speaker})
                    continue
                logger.info(
                    "drop low-energy hallucination speaker=%s t0=%.1f rms=%.1f hard=%.1f soft=%.1f",
                    speaker,
                    float(seg.get("t0") or 0.0),
                    rms,
                    hard_thr,
                    soft_thr,
                )
                continue
        kept.append(seg)
    return kept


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


def is_desk_opener_call(
    *,
    channel: str = "",
    caller: str = "",
    connected_line: str = "",
) -> bool:
    """True when the monitored leg is a desk extension (agent answers).

    Not limited to ext↔ext: outside callers answered on SIP/209 still open
    with "טרוט שלום" ~95% of the time.
    """
    try:
        from server.extension_aliases import is_desk_extension, resolve_call_parties

        parties = resolve_call_parties(
            channel=channel,
            caller=caller,
            connected_line=connected_line,
        )
        if parties.get("local_extension"):
            return True
        if parties.get("is_internal"):
            return True
        return is_desk_extension(caller) and is_desk_extension(connected_line)
    except Exception:
        logger.debug("desk opener detect failed", exc_info=True)
        return False


def repair_desk_greeting(text: str) -> str:
    """Force common Whisper garbles of the Trott desk opener to canonical form."""
    if not text:
        return text
    out = text
    for pattern, repl in DESK_GREETING_REPAIRS:
        out = pattern.sub(repl, out)
    # Collapse "טרוט שלום — טרוט שלום" / duplicated opener from dual decode.
    out = re.sub(r"(טרוט\s+שלום)(?:\s*[—\-–,.]?\s*\1)+", r"\1", out)
    return out


# Short tokens that must not be rewritten into a company name.
_INTRO_STOP = {
    "מה",
    "מי",
    "עם",
    "מחר",
    "מאוד",
    "ממש",
    "משהו",
    "מקום",
    "מחשב",
    "מספר",
    "מתי",
    "מזה",
    "מאד",
}


def known_party(phone: str = "") -> tuple[str, str]:
    """CRM contact name and company for a phone, or empty strings."""
    try:
        from server.crm import find_customer_by_phone, normalize_phone

        number = normalize_phone(phone)
        if len(number) < 9:
            return "", ""
        customer = find_customer_by_phone(number) or {}
    except Exception:
        logger.debug("known party lookup failed", exc_info=True)
        return "", ""
    if not (customer.get("company") or customer.get("email")):
        return "", ""
    name = (customer.get("name") or "").strip()
    if _is_generic_customer_name(name) or _looks_like_asr_garbage_name(name):
        name = ""
    company = (customer.get("company") or "").strip()
    if _looks_like_asr_garbage_name(company):
        company = ""
    return name, company


def repair_known_intro(text: str, *, name: str = "", company: str = "") -> str:
    """Use the known contact so the opener is "טרוט שלום" and the company.

    A token glued to the person's name ("טלי לוי מצדד") becomes "מסגם"
    when the company is סגם. A ש/ס twin of the company ("שמג") becomes סגם.
    """
    text = repair_desk_greeting(text or "")
    company = (company or "").strip()
    name = (name or "").strip()
    if not text or not company:
        return text
    from_company = company if company.startswith("מ") else "מ" + company
    labels = []
    if name:
        labels.append(name)
        first = name.split()[0]
        if first and first != name:
            labels.append(first)
    for label in labels:
        pattern = re.compile(
            rf"({re.escape(label)})\s+([א-ת]{{3,5}})(?=[\s,.:!?]|$)"
        )

        def _repl(match: re.Match[str]) -> str:
            token = match.group(2)
            if token in _INTRO_STOP or token in {company, from_company}:
                return match.group(0)
            if not token.startswith("מ"):
                return match.group(0)
            return f"{match.group(1)} {from_company}"

        text = pattern.sub(_repl, text)
    twin = company.translate(str.maketrans({"ס": "ש", "ש": "ס"}))
    forms = {twin}
    if twin:
        last = twin[-1]
        finals = {"מ": "ם", "ם": "מ", "נ": "ן", "ן": "נ", "כ": "ך", "ך": "כ", "פ": "ף", "ף": "פ", "צ": "ץ", "ץ": "צ"}
        if last in finals:
            forms.add(twin[:-1] + finals[last])
    for form in forms:
        if form == company:
            continue
        text = re.sub(rf"(?<![א-ת]){re.escape(form)}(?![א-ת])", company, text)
    return text


def build_initial_prompt(
    *,
    language: str = "he",
    customer_name: str = "",
    company: str = "",
    known_terms: Iterable[str] | None = None,
    previous_text: str = "",
    desk_opener: bool = False,
) -> str:
    """Bias Whisper toward expected Hebrew / Trott phrases.

    For desk-extension answers, pass desk_opener=True — ~95% of those
    legs open with "טרוט שלום". When the contact is known, the company
    and the name follow that greeting so the first words are not guessed.
    """
    parts: list[str] = []
    company = (company or "").strip()
    customer_name = (customer_name or "").strip()
    lead: list[str] = []
    if language == "he" and (desk_opener or company or customer_name):
        if desk_opener or company:
            lead.append("טרוט שלום.")
        if company:
            lead.append(company + ".")
        if customer_name:
            lead.append(customer_name + ".")
    if language == "he":
        tail = "שיחת תמיכה בעברית." if lead else BASE_HE_PROMPT
        if not desk_opener and not lead:
            parts.append(BASE_HE_PROMPT)
        else:
            parts.append((" ".join(lead) + " " + tail).strip() if lead else "טרוט שלום. " + BASE_HE_PROMPT)
    elif customer_name:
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


def _apply_latin_brand_aliases(text: str, terms: list[str]) -> str:
    """Rewrite Hebrew phonetic mishears when the Latin brand is in the lexicon."""
    if not text or not terms:
        return text
    preferred: dict[str, str] = {}
    for term in terms:
        t = (term or "").strip()
        if not t:
            continue
        key = re.sub(r"[\s\-_]+", "", t).lower()
        if key in LATIN_BRAND_HE_ALIASES and key not in preferred:
            preferred[key] = t
    if not preferred:
        return text
    out = text
    for key, rules in LATIN_BRAND_HE_ALIASES.items():
        canon = preferred.get(key)
        if not canon:
            continue
        for pattern, repl in rules:
            out = pattern.sub(repl.replace("{c}", canon), out)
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
    text = _apply_latin_brand_aliases(text, terms)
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


def _bert_device_name() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=1)
def _load_alephbert():
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    model_id = "onlplab/alephbert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForMaskedLM.from_pretrained(model_id)
    device = _bert_device_name()
    try:
        model.to(device)
    except Exception:
        logger.info("AlephBERT could not move to %s; using CPU", device)
        device = "cpu"
        model.to(device)
    model.eval()
    logger.info("AlephBERT ready on %s", "GPU" if device == "mps" else "CPU")
    return tokenizer, model


def _bert_logits(model, encoded):
    """Run one masked forward on the model device and return CPU logits."""
    import torch

    device = next(model.parameters()).device
    moved = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**moved).logits
    return logits.detach().to("cpu")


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
        logits = _bert_logits(model, encoded)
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


_NAME_COMPANY_RE = re.compile(
    r"(?<![א-ת])([א-ת]{2,12})\s+מ([א-ת]{4,20})(?![א-ת])"
)
_NAME_REPEAT_COMPANY_RE = re.compile(
    r"(?<![א-ת])([א-ת]{2,12})\s*[,.]?\s*(?:אולי\s*[,.]?\s*)?\1\s+מ([א-ת]{4,20})(?![א-ת])"
)
_LEADING_NAME_PARTICLES = frozenset({"מה", "היה", "האם", "מי", "זה"})
_BRAND_GARBLE_RE = re.compile(
    r"^(?:ה)?(?:מיקרוסופ[טס]?|מיקרוסופס|גוגל|וואטסאפ|פייסבוק|אינסטגרם)$",
    re.IGNORECASE,
)
_NAME_STOP = frozenset(
    {
        "שלום",
        "תודה",
        "בוקר",
        "ערב",
        "נשמע",
        "בסדר",
        "רגע",
        "כמו",
        "עוד",
        "אין",
        "יש",
        "אני",
        "אתה",
        "אתם",
        "אנחנו",
        "היום",
        "ממש",
        "כבר",
        "רק",
        "גם",
        "אז",
        "כי",
        "אם",
        "לא",
        "כן",
        "אוקיי",
        "הלו",
    }
)


def _strip_trail_punct(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    m = re.search(r"([?!.,;:…]+)$", raw)
    if not m:
        return raw, ""
    return raw[: m.start()].rstrip(), m.group(1)


def harvest_call_name_phrases(
    segments: list[dict],
    *,
    extra_terms: Iterable[str] | None = None,
) -> list[str]:
    """Pull Name + מCompany phrases revealed later in the call (and lexicon)."""
    texts = [(seg.get("text") or "").strip() for seg in segments if (seg.get("text") or "").strip()]
    blob = " ".join(texts)
    given_counts: dict[str, int] = {}
    for text in texts:
        for tok in _tokenize_he(text):
            if 2 <= len(tok) <= 12 and tok not in _NAME_STOP and tok not in _LEADING_NAME_PARTICLES:
                given_counts[tok] = given_counts.get(tok, 0) + 1

    found: list[str] = []
    seen: set[str] = set()

    def add(phrase: str) -> None:
        cleaned = " ".join((phrase or "").split())
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        found.append(cleaned)

    def company_ok(company: str) -> bool:
        # «קומפלוט» after the מ-preposition — reject verb-like / function tails.
        if not company or company in _NAME_STOP or len(company) < 5:
            return False
        if company in {"שלכם", "שלהם", "שלנו", "אתכם", "אותם", "יותר", "מאוד", "ספיק", "ישהו"}:
            return False
        if company.endswith(("ת", "ים", "ות", "ין")):
            # Block מתחברת/משתמשים-style stems; proper nouns rarely need this.
            return False
        return True

    # Strong signal only: «מאיה, אולי, מאיה מקומפלוט» (repeated given + מCompany).
    for match in _NAME_REPEAT_COMPANY_RE.finditer(blob):
        given, company = match.group(1), match.group(2)
        if given in _NAME_STOP or not company_ok(company):
            continue
        add(f"{given} מ{company}")

    # Also accept «NAME מCompany» when the given name is clearly repeated (≥3)
    # and the company tail looks like a proper noun (blocks משלכם/מתחברת).
    for match in _NAME_COMPANY_RE.finditer(blob):
        given, company = match.group(1), match.group(2)
        if given in _NAME_STOP or not company_ok(company):
            continue
        if given_counts.get(given, 0) < 3:
            continue
        # Company should not look like a conjugated verb/adjective stem.
        if re.search(r"(חבר|משיך|צליח|בצע|שתמש|טען)", company):
            continue
        add(f"{given} מ{company}")

    def maybe_add_lexicon_phrase(term: str) -> None:
        tokens = _tokenize_he(str(term))
        if not tokens or tokens[0] in _NAME_STOP:
            return
        # Name + מCompany only (skip IVR like «טרוט שלום»).
        if len(tokens) != 2 or not tokens[1].startswith("מ"):
            return
        company_tail = tokens[1][1:]
        if not company_ok(company_tail):
            return
        add(" ".join(tokens))

    for term in extra_terms or []:
        maybe_add_lexicon_phrase(term)

    try:
        from server.lexicon_store import custom_lexicon_terms

        for term in custom_lexicon_terms():
            maybe_add_lexicon_phrase(term)
    except Exception:
        logger.debug("lexicon harvest skipped", exc_info=True)

    return found


def _company_token_match(heard: str, company: str) -> bool:
    h = _normalize_token(heard)
    c = _normalize_token(company)
    if not h or not c:
        return False
    if _token_similarity(h, c) >= 0.55:
        return True
    if _token_similarity(_hebrew_to_latin_approx(h), _hebrew_to_latin_approx(c)) >= 0.55:
        return True
    # Optional י after מ: מיק… ≈ מק…
    h2 = re.sub(r"^מי", "מ", h)
    c2 = re.sub(r"^מי", "מ", c)
    if len(h2) >= 3 and len(c2) >= 3 and (h2[:3] == c2[:3] or h2[:2] == c2[:2]):
        return True
    if _BRAND_GARBLE_RE.match(h):
        return True
    return False


def _first_name_match(heard_tokens: list[str], given: str) -> bool:
    if not heard_tokens or not given:
        return False
    g = _normalize_token(given)
    # Direct first token.
    if _token_similarity(_normalize_token(heard_tokens[0]), g) >= 0.55:
        return True
    # Collapse leading particles: מה היה → מההיה ≈ מאיה
    leading: list[str] = []
    rest = list(heard_tokens)
    while rest and _normalize_token(rest[0]) in _LEADING_NAME_PARTICLES:
        leading.append(_normalize_token(rest.pop(0)))
        if len(leading) >= 3:
            break
    if leading:
        collapsed = "".join(leading)
        if _token_similarity(collapsed, g) >= 0.55:
            return True
        if _token_similarity(_hebrew_to_latin_approx(collapsed), _hebrew_to_latin_approx(g)) >= 0.55:
            return True
    return False


def _phrase_matches_heard(heard: str, phrase: str) -> bool:
    heard_core, _punct = _strip_trail_punct(heard)
    heard_tokens = _tokenize_he(heard_core)
    phrase_tokens = _tokenize_he(phrase)
    if not heard_tokens or not phrase_tokens:
        return False
    if len(heard_tokens) > 5:
        return False
    if len(phrase_tokens) < 2:
        # Single lexicon name: require strong whole-string similarity only.
        return _token_similarity(
            _normalize_token("".join(heard_tokens)), _normalize_token(phrase)
        ) >= 0.72

    given = phrase_tokens[0]
    company = phrase_tokens[-1]
    if not _first_name_match(heard_tokens, given):
        return False
    # Company = last heard token (after stripping particles from the front).
    body = list(heard_tokens)
    while body and _normalize_token(body[0]) in _LEADING_NAME_PARTICLES:
        body.pop(0)
    if not body:
        return False
    last = body[-1]
    return _company_token_match(last, company)


_PERSON_NAME_STOP = frozenset(
    {
        *_NAME_STOP,
        *_LEADING_NAME_PARTICLES,
        "השם",
        "שם",
        "משתמש",
        "המשתמש",
        "יוזר",
        "היוזר",
        "בעיה",
        "לכם",
        "להם",
        "שלכם",
        "שלהם",
        "זאת",
        "אומרת",
        "אומר",
        "וואי",
        "איך",
        "עכשיו",
        "ועכשיו",
        "סיסמה",
        "בסיסמה",
        "קבוצה",
        "אחרי",
        "לפני",
        "במקום",
        "גדולה",
        "גדול",
        "קטן",
        "שניה",
        "שנייה",
        "רגע",
        "בבקשה",
        "אולי",
        "פשוט",
        "ממש",
        "נכון",
        "אוקיי",
        "בסדר",
        "כאילו",
        "תוכלי",
        "יכול",
        "יכולה",
        "צריך",
        "צריכה",
        "בעברית",
        "לרשום",
        "רשום",
        "מקומית",
        "הצבעה",
        "המועצה",
        "מועצה",
        "מחשב",
        "במחשב",
        "עמדה",
        "לעמדה",
        "עובדים",
        "אחד",
        "מישהו",
        "כלום",
        "חלקית",
        "הבנה",
        "להבין",
    }
)


def _looks_like_person_name_token(tok: str) -> bool:
    t = _normalize_token(tok)
    if not t or not re.fullmatch(r"[א-ת]{3,12}", t):
        return False
    if t in _PERSON_NAME_STOP or t in _FUNCTION_WORDS:
        return False
    # Definite-article common nouns (השם / המשתמש) are not surnames.
    if t.startswith("ה") and (t[1:] in _PERSON_NAME_STOP or t[1:] in _FUNCTION_WORDS):
        return False
    return True


def harvest_person_full_names(segments: list[dict]) -> list[str]:
    """Confirmed First+Last pairs that appear as a clear bigram in the call.

    Used to repair earlier near-miss forms (צביל רענן → צבי רענן) once the
    speakers themselves settle on the real spelling later in the call.
    """
    texts = [
        (seg.get("text") or "").strip()
        for seg in segments
        if (seg.get("text") or "").strip()
    ]
    blob = " ".join(texts)
    counts: dict[str, int] = {}
    for text in texts:
        tokens = _tokenize_he(text)
        for i in range(len(tokens) - 1):
            a, b = tokens[i], tokens[i + 1]
            if not _looks_like_person_name_token(a) or not _looks_like_person_name_token(b):
                continue
            if a == b:
                continue
            phrase = f"{a} {b}"
            counts[phrase] = counts.get(phrase, 0) + 1

    alone: dict[str, int] = {}
    for text in texts:
        for tok in _tokenize_he(text):
            if _looks_like_person_name_token(tok):
                alone[tok] = alone.get(tok, 0) + 1

    def spelling_cue(token: str) -> bool:
        # «או רק צבי» / «לרשום צבי» — speakers clarifying the real given name.
        return bool(
            re.search(
                rf"(?:או\s+רק|לרשום|בעברית)\s+{re.escape(token)}(?![א-ת])",
                blob,
            )
        )

    ranked: list[tuple[int, str]] = []
    for phrase, n in counts.items():
        given, family = phrase.split(" ", 1)
        # Reject ASR stutters / variants glued together («רענן רעננה»).
        if _token_similarity(given, family) >= 0.72 or _levenshtein(given, family) <= 2:
            continue
        given_cue = spelling_cue(given)
        family_cue = spelling_cue(family)
        # Repeated full name is enough.
        if n >= 2:
            score = 10 + n + (2 if given_cue else 0) + (1 if family_cue else 0)
        # Single mention only if speakers clarify BOTH parts (או רק צבי / או רק רענן)
        # and reuse them elsewhere — avoids random bigrams that merely contain a name.
        elif (
            n == 1
            and given_cue
            and family_cue
            and alone.get(given, 0) >= 2
            and alone.get(family, 0) >= 2
        ):
            score = 8
        else:
            continue
        ranked.append((score, phrase))
    ranked.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    out: list[str] = []
    seen_tokens: set[str] = set()
    for _score, phrase in ranked:
        given, family = phrase.split(" ", 1)
        # One canonical full name per family / given keeps false positives down.
        if family in seen_tokens or given in seen_tokens:
            continue
        seen_tokens.add(family)
        seen_tokens.add(given)
        out.append(phrase)
        if len(out) >= 6:
            break
    return out


def _person_name_near_misses(text: str, canon_names: list[str]) -> list[tuple[str, str]]:
    """Return (heard_bigram, canonical) pairs for First+Last near misses."""
    if not text or not canon_names:
        return []
    tokens = _tokenize_he(text)
    if len(tokens) < 2:
        return []
    hits: list[tuple[str, str]] = []
    seen: set[str] = set()
    for canon in canon_names:
        parts = _tokenize_he(canon)
        if len(parts) != 2:
            continue
        given, family = parts
        g_norm, f_norm = _normalize_token(given), _normalize_token(family)
        for i in range(len(tokens) - 1):
            a, b = tokens[i], tokens[i + 1]
            a_n, b_n = _normalize_token(a), _normalize_token(b)
            if b_n != f_norm:
                continue
            if a_n == g_norm:
                continue
            # Near-miss given name only: צביל↔צבי (same stem), not בלי↔צבי.
            dist = _levenshtein(a_n, g_norm)
            if dist == 0 or dist > 2:
                continue
            if min(len(a_n), len(g_norm)) < 3:
                continue
            same_stem = a_n[0] == g_norm[0] and (
                a_n.startswith(g_norm[:2]) or g_norm.startswith(a_n[:2])
            )
            if dist == 1 and same_stem:
                pass
            elif dist == 2 and same_stem and _token_similarity(a_n, g_norm) >= 0.72:
                pass
            else:
                continue
            heard = f"{a} {b}"
            if heard in seen or heard == canon:
                continue
            seen.add(heard)
            hits.append((heard, canon))
    return hits


def person_name_consistency_marks(segments: list[dict]) -> list[dict]:
    """Suggest fixing early garble once a First+Last form is confirmed later."""
    names = harvest_person_full_names(segments)
    if not names:
        return []
    marks: list[dict] = []
    seen: set[str] = set()
    for seg in segments:
        text = seg.get("text") or ""
        for heard, canon in _person_name_near_misses(text, names):
            if heard in seen:
                continue
            # Only mark when the canonical form also appears somewhere in the call.
            if not any(canon in (s.get("text") or "") for s in segments):
                continue
            seen.add(heard)
            marks.append({"text": heard, "alt": canon, "level": "call"})
    return marks


def repair_person_name_near_misses(
    segments: list[dict],
) -> list[dict]:
    """Rewrite צביל רענן → צבי רענן when the call later confirms צבי רענן."""
    names = harvest_person_full_names(segments)
    if not names:
        return segments
    # Require the canonical phrase to appear at least once as-is.
    names = [
        name
        for name in names
        if any(name in (seg.get("text") or "") for seg in segments)
    ]
    if not names:
        return segments
    out: list[dict] = []
    for seg in segments:
        text = seg.get("text") or ""
        if not text:
            out.append(seg)
            continue
        new_text = text
        for heard, canon in _person_name_near_misses(new_text, names):
            if heard not in new_text:
                continue
            patched = new_text.replace(heard, canon)
            if patched != new_text:
                logger.info(
                    "person name near-miss repair t0=%.1f %r -> %r",
                    float(seg.get("t0") or 0.0),
                    heard,
                    canon,
                )
                new_text = patched
        if new_text != text:
            out.append({**seg, "text": new_text})
        else:
            out.append(seg)
    return out


def retroactive_name_repair(
    segments: list[dict],
    *,
    extra_terms: Iterable[str] | None = None,
) -> list[dict]:
    """Rewrite short early nonsense once a real Name+Company appears later.

    Also repairs First+Last near-misses (צביל רענן) once the call confirms the
    canonical person name.
    """
    if not segments:
        return segments
    phrases = harvest_call_name_phrases(segments, extra_terms=extra_terms)

    out: list[dict] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            out.append(seg)
            continue
        core, punct = _strip_trail_punct(text)
        tokens = _tokenize_he(core)
        if not tokens or len(tokens) > 5 or not phrases:
            out.append(seg)
            continue
        replaced = False
        for phrase in phrases:
            if phrase in core:
                continue
            if not _phrase_matches_heard(core, phrase):
                continue
            new_text = f"{phrase}{punct}"
            logger.info(
                "retroactive name repair t0=%.1f %r -> %r",
                float(seg.get("t0") or 0.0),
                text,
                new_text,
            )
            out.append({**seg, "text": new_text})
            replaced = True
            break
        if not replaced:
            out.append(seg)
    return repair_person_name_near_misses(out)


# Glue and greetings. A loose mark is for a word that does not belong,
# so these stay unmarked even when a model scores them poorly.
_FUNCTION_WORDS = frozenset(
    {
        "של",
        "את",
        "על",
        "עם",
        "מה",
        "זה",
        "זו",
        "לא",
        "כן",
        "אני",
        "אתה",
        "את",
        "היא",
        "הוא",
        "יש",
        "אין",
        "כל",
        "גם",
        "רק",
        "עוד",
        "כבר",
        "טוב",
        "שלום",
        "היי",
        "הי",
        "אה",
        "או",
        "אם",
        "כי",
        "אז",
        "פה",
        "שם",
        "לי",
        "לך",
        "לו",
        "לה",
        "הם",
        "הן",
        "אנחנו",
        "אותו",
        "אותה",
        "אותי",
        "מאוד",
        "קצת",
        "עכשיו",
        "היום",
        "מחר",
        "אתמול",
        "בסדר",
        "תודה",
        "בבקשה",
        "נו",
    }
)
_NAME_CUES = frozenset({"היי", "הי", "שלום"})
_LOOSE_HEARD_MAX = 1.0
_LOOSE_MARGIN = 3.5
_LOOSE_MLM_LIMIT = 96
_LOOSE_MARK_LIMIT = 36
_LOOSE_ALT_LIMIT = 4
_LOOSE_RELISTEN_LIMIT = 8
_PARTICLE_PREFIXES = frozenset({"כמו", "כאילו"})
_FINAL_LETTERS = str.maketrans("ךםןףץ", "כמנפצ")
_VOWEL_LETTERS = frozenset("וי")
_LOOSE_PROMPT = (
    "אתה בודק תמליל של שיחת טלפון שלמה בעברית, בכל אורך ובכל נושא. "
    "החזר מערך JSON בלבד. כל פריט הוא אובייקט עם text ו-alt. "
    "text הוא ציטוט קצר, מילה אחת עד ארבע, שמופיע כלשונו בתמליל "
    "ויש לו התאמה חלשה לשאר השיחה: לא ממשיך את הנושא, או נשמע כטעות זיהוי. "
    "alt הוא ניסוח קצר ששומר את העיצורים שנשמעו ומתאים יותר להקשר, "
    "או מחרוזת ריקה אם אין הצעה ששומרת את מה שנשמע. "
    "אל תציע מילה שמתאימה רק לנושא השיחה אם העיצורים שלה שונים. "
    "בשיחות תמיכה במחשבים העדף ביטויי תקלה נפוצים כשמתאימים להקשר: "
    "ננעל לי המחשב, נתקע לי המחשב, לא נדלק, אין אינטרנט, לא עולה. "
    "אל תכלול שמות, מספרים, מונחי דומיין, או (צחוק). "
    "אם תור מבקש אישור, כמו תאשרי לי, תשובה קצרה שנשמעת כמו אישרתי "
    "ופוענחה כמילה אחרת היא התאמה חלשה, וה-alt הוא פועל האישור. "
    "אם הכל מתחבר, החזר []. בלי הסבר ובלי לשנות את שאר התמליל."
)
_CONFIRM_REQUEST_RE = re.compile(
    r"(?<![א-ת])(?:תאשר(?:י|ו)?|לאשר|אישור)(?![א-ת])"
)
_CONFIRM_REPLIES = ("אישרתי", "מאשרת", "מאשר", "אישרנו", "אישרה", "אישר")
_DIALOGUE_REPLY_GAP_S = 12.0
_LOOSE_LEVELS = ("word", "turn", "call")


def _call_transcript(segments: list[dict]) -> str:
    labels = {"caller": "לקוח", "agent": "נציג", "mixed": "משולב"}
    lines: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        who = labels.get(str(seg.get("speaker") or ""), str(seg.get("speaker") or ""))
        lines.append(f"{who}: {text}")
    return "\n".join(lines)


def _protected_core(core: str) -> bool:
    if not core or core in _FUNCTION_WORDS or core == "צחוק":
        return True
    return bool(re.fullmatch(r"\d+", core))


def _is_lexicon_core(core: str, norms: set[str]) -> bool:
    if not core:
        return False
    if core in norms:
        return True
    if len(core) >= 4 and core[0] in "בהולמשכ" and core[1:] in norms:
        return True
    return False


def _quote_cores(quote: str) -> list[str]:
    cores: list[str] = []
    for token in quote.split():
        _lead, core, _trail = _core_hebrew(token)
        if core:
            cores.append(core)
    return cores


def _quote_is_loose_candidate(quote: str, norms: set[str]) -> bool:
    quote = " ".join((quote or "").split())
    if not quote or not re.search(r"[א-ת]", quote):
        return False
    if re.fullmatch(r"[()\s]*צחוק[()\s]*", quote):
        return False
    words = quote.split()
    if not 1 <= len(words) <= 4:
        return False
    if all(re.fullmatch(r"[\d+\-().]+", word) for word in words):
        return False
    cores = _quote_cores(quote)
    if not cores:
        return False
    return any(
        not _protected_core(core) and not _is_lexicon_core(core, norms) for core in cores
    )


def _is_person_reference(quote: str, segments: list[dict]) -> bool:
    """A name after a greeting or אצל, including לסרגיי when סרגי is said too."""
    if _is_greeting_name(quote, segments):
        return True
    cores = _quote_cores(quote)
    if len(cores) != 1:
        return False
    core = cores[0]
    bare = core[1:] if len(core) >= 4 and core[0] in "בהולמשכ" else core
    cues = {"אצל", "עם", "אל"}
    others: set[str] = set()
    for seg in segments:
        prev = ""
        for token in (seg.get("text") or "").split():
            other = _core_hebrew(token)[1]
            if other in {core, bare} and prev in cues:
                return True
            if other:
                others.add(other)
                prev = other
    if bare != core:
        for other in others:
            if other == core or len(other) < 3:
                continue
            if other.startswith(bare) or bare.startswith(other):
                return True
    return False


def _is_greeting_name(quote: str, segments: list[dict]) -> bool:
    """A single word that only follows היי / שלום is a name, not a loose fit."""
    cores = _quote_cores(quote)
    if len(cores) != 1:
        return False
    target = cores[0]
    found = False
    for seg in segments:
        prev = ""
        for token in (seg.get("text") or "").split():
            core = _core_hebrew(token)[1]
            if core == target:
                found = True
                if prev not in _NAME_CUES:
                    return False
            if core:
                prev = core
    return found


def _quote_in_text(quote: str, text: str) -> re.Match[str] | None:
    if not quote or quote not in text:
        return None
    return re.search(rf"(?<![א-ת]){re.escape(quote)}(?![א-ת])", text)


def _as_loose_mark(raw, *, level: str = "call") -> dict | None:
    if isinstance(raw, str):
        text = " ".join(raw.split())
        alt = ""
        mark_level = level
    elif isinstance(raw, dict):
        text = " ".join(str(raw.get("text") or raw.get("quote") or "").split())
        alt = " ".join(str(raw.get("alt") or raw.get("suggestion") or "").split())
        mark_level = str(raw.get("level") or level)
    else:
        return None
    if mark_level not in _LOOSE_LEVELS:
        mark_level = "call"
    if not text:
        return None
    return {"text": text, "alt": _clean_alt(text, alt), "level": mark_level}


def _clean_alt(text: str, alt: str) -> str:
    alt = " ".join((alt or "").split())
    if not alt or alt == text:
        return ""
    cores = _quote_cores(alt)
    if len(cores) == 1 and _protected_core(cores[0]):
        return ""
    return alt


def _fold_consonant(ch: str) -> str:
    ch = ch.translate(_FINAL_LETTERS)
    for group in _CONFUSIONS:
        if ch in group:
            return sorted(group)[0]
    return ch


def consonant_skeleton(text: str) -> str:
    """Stable consonants, in order. Vowel letters and final forms stay flexible."""
    parts: list[str] = []
    for raw in (text or "").split():
        letters: list[str] = []
        for ch in raw:
            if not ("א" <= ch <= "ת" or ch in "ךםןףץ"):
                continue
            folded = ch.translate(_FINAL_LETTERS)
            if folded in _VOWEL_LETTERS:
                continue
            letters.append(_fold_consonant(folded))
        if letters:
            parts.append("".join(letters))
    return " ".join(parts)


def _skeleton_distance(heard: str, candidate: str) -> tuple[int, int]:
    left = consonant_skeleton(heard).replace(" ", "")
    right = consonant_skeleton(candidate).replace(" ", "")
    if not left or not right:
        return 99, max(len(left), len(right), 1)
    return _levenshtein(left, right), max(len(left), len(right))


def _clitic_skeleton_near(heard: str, candidate: str) -> bool:
    """A leading ב/ה/ל/מ/ש/כ/ו can be the only extra consonant."""
    left = consonant_skeleton(heard).replace(" ", "")
    right = consonant_skeleton(candidate).replace(" ", "")
    if not left or not right:
        return False
    clitics = set("בהלמשכו")
    pairs = ((left, right), (right, left))
    for longer, shorter in pairs:
        if longer[:1] in clitics and _levenshtein(longer[1:], shorter) <= 1:
            return True
    return False


_WEAK_LETTERS = frozenset("אהוי")
_CLITIC_PREFIXES = "בהלמשכו"


def _stable_letters(text: str) -> str:
    letters: list[str] = []
    for ch in text or "":
        if not ("א" <= ch <= "ת" or ch in "ךםןףץ"):
            continue
        folded = ch.translate(_FINAL_LETTERS)
        if folded in _WEAK_LETTERS:
            continue
        letters.append(_fold_consonant(folded))
    return "".join(letters)


def _confusion_lcs(left: str, right: str) -> int:
    if not left or not right:
        return 0
    prev = [0] * (len(right) + 1)
    for a in left:
        cur = [0]
        for j, b in enumerate(right, start=1):
            if a == b:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def suggestion_keeps_heard(heard: str, candidate: str) -> bool:
    """True when the candidate keeps the consonants that were heard.

    A close letter repair passes. A topic guess with a different skeleton,
    such as פקקים for תקדושים, does not. Dropping a heard word is not a repair.
    """
    heard = " ".join((heard or "").split())
    candidate = " ".join((candidate or "").split())
    if not heard or not candidate or heard == candidate:
        return False
    heard_words = [_normalize_token(word) for word in heard.split() if _normalize_token(word)]
    cand_words = [_normalize_token(word) for word in candidate.split() if _normalize_token(word)]
    if not heard_words or not cand_words or heard_words == cand_words:
        return False
    if set(cand_words) <= set(heard_words):
        return False
    if len(cand_words) > len(heard_words):
        return False
    if len(heard_words) == len(cand_words) and len(heard_words) > 1:
        return all(
            suggestion_keeps_heard(left, right) or _normalize_token(left) == _normalize_token(right)
            for left, right in zip(heard.split(), candidate.split())
        )
    def _folded_letters(text: str) -> str:
        letters: list[str] = []
        for ch in _normalize_token(text):
            if "א" <= ch <= "ת" or ch in "ךםןףץ":
                letters.append(_fold_consonant(ch.translate(_FINAL_LETTERS)))
        return "".join(letters)

    if _levenshtein(_folded_letters(heard), _folded_letters(candidate)) > 2:
        return False
    heard_stable = _stable_letters(heard)
    cand_stable = _stable_letters(candidate)
    if not heard_stable or not cand_stable:
        return False
    shared = _confusion_lcs(heard_stable, cand_stable)
    ratio = shared / max(len(heard_stable), len(cand_stable))
    # Short repairs such as החור → הכל keep one confused consonant.
    if (
        max(len(heard_stable), len(cand_stable)) <= 2
        and shared >= 1
        and heard_stable[0] == cand_stable[0]
    ):
        return True
    heard_norm = _normalize_token(heard)
    if (
        len(heard_stable) == len(cand_stable) + 1
        and heard_norm[:1] in _CLITIC_PREFIXES
        and heard_stable[1:] == cand_stable
    ):
        return True
    if abs(len(heard_stable) - len(cand_stable)) == 1 and (
        heard_stable.startswith(cand_stable) or cand_stable.startswith(heard_stable)
    ):
        return True
    if ratio < 0.75:
        return False
    if abs(len(heard_stable) - len(cand_stable)) > 2:
        return False
    start_ok = heard_stable[0] == cand_stable[0]
    rest_ok = heard_stable[1:] == cand_stable[1:] or cand_stable[1:] == heard_stable[1:]
    return start_ok or rest_ok or _clitic_skeleton_near(heard, candidate)


def _context_overlap(candidate: str, context: str) -> float:
    cand = {
        _normalize_token(part)
        for part in candidate.split()
        if len(_normalize_token(part)) >= 2
    }
    ctx = {
        _normalize_token(part)
        for part in (context or "").split()
        if len(_normalize_token(part)) >= 2
    }
    if not cand:
        return 0.0
    return len(cand & ctx) / len(cand)


def rank_context_suggestions(
    heard: str,
    candidates: Iterable[str],
    *,
    sentence: str = "",
    turn: str = "",
    call: str = "",
    heard_again: Iterable[str] | None = None,
) -> list[str]:
    """Keep consonant-compatible candidates and rank them by heard sound, then context."""
    heard_again = [" ".join(str(item).split()) for item in (heard_again or []) if str(item).strip()]
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for raw in candidates:
        candidate = " ".join(re.findall(r"[A-Za-z0-9'\-]+|[א-ת]+", str(raw or "")))
        if not candidate or candidate in seen or candidate == heard:
            continue
        heard_match = suggestion_keeps_heard(heard, candidate)
        again_match = heard_match and any(
            suggestion_keeps_heard(item, candidate)
            or " ".join(re.findall(r"[א-ת]+", item)) == candidate
            for item in heard_again
        )
        if not heard_match:
            continue
        seen.add(candidate)
        dist, longest = _skeleton_distance(heard, candidate)
        skeleton = 1.0 - (dist / max(longest, 1))
        skeleton = max(skeleton, _token_similarity(_normalize_token(heard), _normalize_token(candidate)))
        if again_match:
            skeleton = max(skeleton, 0.92)
        cores = [_normalize_token(part) for part in candidate.split()]
        if cores and all(core in _FUNCTION_WORDS or len(core) <= 2 for core in cores):
            skeleton -= 0.35
        sentence_fit = _context_overlap(candidate, sentence)
        turn_fit = _context_overlap(candidate, turn)
        call_fit = _context_overlap(candidate, call)
        score = (
            0.55 * skeleton
            + 0.20 * sentence_fit
            + 0.15 * turn_fit
            + 0.10 * call_fit
        )
        scored.append((score, candidate))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [candidate for _score, candidate in scored[:_LOOSE_ALT_LIMIT]]


def _merge_loose_marks(marks: Iterable[dict]) -> list[dict]:
    """Same span keeps the finer resolution and any suggestion."""
    order = {"word": 0, "turn": 1, "call": 2}
    merged: dict[str, dict] = {}
    for raw in marks:
        mark = raw if raw.get("text") else None
        if mark is None:
            continue
        prev = merged.get(mark["text"])
        if prev is None:
            merged[mark["text"]] = dict(mark)
            continue
        if not prev.get("alt") and mark.get("alt"):
            prev["alt"] = mark["alt"]
        if order.get(mark["level"], 9) < order.get(prev["level"], 9):
            prev["level"] = mark["level"]
    return list(merged.values())


def apply_loose_quotes(
    segments: list[dict],
    quotes: Iterable,
    *,
    lexicon: Iterable[str] | None = None,
) -> list[dict]:
    """Attach poor-fit spans and suggestions. Segment text is copied as-is."""
    norms = _lexicon_norms(lexicon or ())
    kept = _merge_loose_marks(
        mark
        for raw in quotes or []
        if (mark := _as_loose_mark(raw)) is not None
        and _quote_is_loose_candidate(mark["text"], norms)
        and not _is_person_reference(mark["text"], segments)
    )
    out: list[dict] = []
    for seg in segments:
        text = seg.get("text") or ""
        hits: list[tuple[int, dict]] = []
        for mark in kept:
            match = _quote_in_text(mark["text"], text)
            if match is not None:
                hits.append((match.start(), mark))
        hits.sort(key=lambda item: item[0])
        loose: list[dict] = []
        seen: set[str] = set()
        for _pos, mark in hits:
            if mark["text"] in seen:
                continue
            seen.add(mark["text"])
            stored = {"text": mark["text"], "level": mark["level"]}
            if mark.get("alt"):
                stored["alt"] = mark["alt"]
            loose.append(stored)
        copied = {key: value for key, value in seg.items() if key != "loose"}
        copied["text"] = text
        if loose:
            copied["loose"] = loose
        out.append(copied)
    return out


def _parse_quote_list(raw: str) -> list[dict] | None:
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    quotes: list[dict] = []
    for item in data:
        mark = _as_loose_mark(item, level="call")
        if mark is not None:
            quotes.append(mark)
    return quotes


def _llm_loose_quotes(transcript: str) -> list[str] | None:
    """One whole-call pass. None means the model was unavailable."""
    if not (transcript or "").strip():
        return []
    try:
        import httpx

        from server.assistant import resolve_llm_config

        cfg = resolve_llm_config()
    except Exception:
        logger.debug("loose-context llm config unavailable", exc_info=True)
        return None
    provider = cfg.get("provider") or "auto"
    anthropic_key = cfg.get("anthropic_api_key") or ""
    gemini_key = cfg.get("gemini_api_key") or ""
    raw = ""
    try:
        if provider in {"auto", "anthropic"} and anthropic_key:
            headers = {
                "x-api-key": anthropic_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": os.getenv("WHISPER_LLM_MODEL", "claude-haiku-4-5"),
                "max_tokens": 800,
                "temperature": 0,
                "system": _LOOSE_PROMPT,
                "messages": [{"role": "user", "content": transcript}],
            }
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
            parts = [
                block.get("text", "")
                for block in data.get("content", [])
                if block.get("type") == "text"
            ]
            raw = " ".join(parts).strip()
        elif provider in {"auto", "gemini"} and gemini_key:
            model = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent"
            )
            payload = {
                "system_instruction": {"parts": [{"text": _LOOSE_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": transcript}]}],
                "generationConfig": {
                    "maxOutputTokens": 800,
                    "temperature": 0,
                    "responseMimeType": "application/json",
                    "thinkingConfig": {"thinkingBudget": 0},
                    "responseSchema": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "text": {"type": "STRING"},
                                "alt": {"type": "STRING"},
                            },
                            "required": ["text", "alt"],
                        },
                    },
                },
            }
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    url,
                    headers={"x-goog-api-key": gemini_key},
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
            candidates = data.get("candidates") or []
            if candidates:
                parts = candidates[0].get("content", {}).get("parts") or []
                visible = [
                    part.get("text") or ""
                    for part in parts
                    if not part.get("thought") and (part.get("text") or "").strip()
                ]
                if not visible:
                    visible = [
                        part.get("text") or ""
                        for part in parts
                        if (part.get("text") or "").strip()
                    ]
                raw = "\n".join(visible).strip()
        else:
            return None
    except Exception:
        logger.info("loose-context llm failed; falling back to local scores")
        return None
    parsed = _parse_quote_list(raw)
    if parsed is None:
        logger.info("loose-context llm returned an unreadable list")
        return None
    return parsed


def _score_is_loose(core: str, scored: dict, norms: set[str]) -> bool:
    if _protected_core(core) or _is_lexicon_core(core, norms):
        return False
    if scored.get("unknown"):
        return True
    heard = scored.get("heard")
    other = scored.get("best_other")
    if heard is None or other is None:
        return False
    return float(heard) < _LOOSE_HEARD_MAX and float(other) - float(heard) >= _LOOSE_MARGIN


def known_hebrew_stem(word: str) -> str:
    """Surface word, or the stem left after one normal prefix, when BERT knows it."""
    bare = _normalize_token(word)
    if not bare:
        return ""
    if not _bert_available():
        return bare
    if _bert_single_id(bare) >= 0:
        return bare
    if len(bare) >= 4 and bare[0] in _CLITIC_PREFIXES and _bert_single_id(bare[1:]) >= 0:
        return bare[1:]
    return ""


def _bert_loose_score(
    word: str,
    left: list[str],
    right: list[str],
    head: list[str],
) -> dict:
    if not _bert_available():
        return {}
    scored_word = known_hebrew_stem(word) or word
    if _bert_single_id(scored_word) < 0:
        return {"unknown": True}
    word = scored_word
    try:
        import torch

        tokenizer, model = _load_alephbert()
    except Exception:
        logger.info("Hebrew BERT model not cached/available; skipping loose marks")
        return {}
    mask = tokenizer.mask_token or "[MASK]"
    window = [part for part in [*head, *left, mask, *right] if part]
    if len(window) > 180:
        window = [*window[:12], *window[-148:]]
        if mask not in window:
            window = [*window[:70], mask, *window[-70:]]
    encoded = tokenizer(
        " ".join(window), return_tensors="pt", truncation=True, max_length=256
    )
    logits = _bert_logits(model, encoded)
    mask_index = (encoded.input_ids == tokenizer.mask_token_id)[0].nonzero(
        as_tuple=True
    )[0]
    if len(mask_index) == 0:
        return {}
    row = logits[0, int(mask_index[0])]
    origin = _bert_single_id(word)
    if origin < 0:
        return {"unknown": True}
    heard = float(row[origin])
    top = torch.topk(row, k=12)
    best_other = None
    alt = ""
    alt_score = None
    for score, index in zip(top.values.tolist(), top.indices.tolist()):
        decoded = tokenizer.decode([int(index)]).strip()
        if decoded == word or not re.fullmatch(r"[א-ת]{2,8}", decoded):
            continue
        if _protected_core(decoded):
            continue
        score = float(score)
        if best_other is None or score > best_other:
            best_other = score
        if confusable_substitution(word, decoded) and (
            alt_score is None or score > alt_score
        ):
            alt = decoded
            alt_score = score
    if best_other is None:
        return {"heard": heard}
    if alt_score is None or alt_score - heard < _LOOSE_MARGIN:
        alt = ""
    fills: list[str] = []
    for score, index in zip(top.values.tolist(), top.indices.tolist()):
        decoded = tokenizer.decode([int(index)]).strip()
        if decoded == word or not re.fullmatch(r"[א-ת]{2,12}", decoded):
            continue
        if _protected_core(decoded):
            continue
        if suggestion_keeps_heard(word, decoded):
            fills.append(decoded)
    return {
        "heard": heard,
        "best_other": best_other,
        "alt": alt,
        "candidates": fills,
    }


def _nearest_lexicon_term(core: str, lexicon: Iterable[str] | None) -> str:
    best = ""
    best_score = 0.0
    for term in lexicon or []:
        for part in str(term).split():
            norm = _normalize_token(part)
            if len(norm) < 2 or norm == core or abs(len(norm) - len(core)) > 2:
                continue
            score = _token_similarity(core, norm)
            if score > best_score:
                best_score = score
                best = part
    if best_score >= 0.62:
        return best
    return ""


def _context_window(cores: list[str], index: int, level: str) -> tuple[list[str], list[str], list[str]]:
    """word is the token's sentence, turn is the neighboring speech, call is the whole transcript."""
    if level == "word":
        left = [item for item in cores[max(0, index - 6) : index] if item]
        right = [item for item in cores[index + 1 : index + 4] if item]
        return left, right, []
    if level == "turn":
        left = [item for item in cores[max(0, index - 18) : index] if item]
        right = [item for item in cores[index + 1 : index + 12] if item]
        return left, right, []
    left = [item for item in cores[max(0, index - 40) : index] if item]
    right = [item for item in cores[index + 1 : index + 25] if item]
    head = [item for item in cores[:16] if item] if index > 56 else []
    return left, right, head


def _local_loose_marks(
    segments: list[dict],
    *,
    lexicon: Iterable[str] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    levels: tuple[str, ...] = ("word", "turn"),
    use_model: bool = True,
) -> list[dict]:
    """Score each content word at the requested resolutions. Never edits text."""
    norms = _lexicon_norms(lexicon or ())
    cores: list[str] = []
    for seg in segments:
        for token in (seg.get("text") or "").split():
            cores.append(_core_hebrew(token)[1])
    counts: dict[str, int] = {}
    for core in cores:
        if core:
            counts[core] = counts.get(core, 0) + 1
    candidates: list[tuple[int, int, str]] = []
    for index, core in enumerate(cores):
        if not re.fullmatch(r"[א-ת]{2,14}", core or ""):
            continue
        if _protected_core(core) or _is_lexicon_core(core, norms):
            continue
        prev = next((cores[j] for j in range(index - 1, -1, -1) if cores[j]), "")
        if prev in _NAME_CUES:
            continue
        candidates.append((counts.get(core, 1), index, core))
    candidates.sort()
    marks: list[dict] = []
    marked: set[str] = set()
    mlm = 0
    for level in levels:
        for _count, index, core in candidates:
            if core in marked or len(marks) >= _LOOSE_MARK_LIMIT:
                continue
            left, right, head = _context_window(cores, index, level)
            context = " ".join([*head, *left, *right])
            if score_fn is not None:
                scored = score_fn(core, context) or {}
            elif not use_model:
                continue
            else:
                if not _bert_available():
                    return marks
                if not known_hebrew_stem(core):
                    scored = {"unknown": True}
                elif mlm >= _LOOSE_MLM_LIMIT:
                    continue
                else:
                    mlm += 1
                    scored = _bert_loose_score(core, left, right, head)
            if not _score_is_loose(core, scored, norms):
                continue
            alt = _clean_alt(core, str(scored.get("alt") or ""))
            if scored.get("unknown") and not alt:
                alt = _clean_alt(core, _nearest_lexicon_term(core, lexicon))
            marks.append({"text": core, "alt": alt, "level": level})
            marked.add(core)
    return _promote_particle_phrases(segments, marks)


def _promote_particle_phrases(segments: list[dict], marks: list[dict]) -> list[dict]:
    """A loose word after כמו is marked together with that particle."""
    extra: list[dict] = []
    seen = {mark["text"] for mark in marks}
    for mark in marks:
        word = mark.get("text") or ""
        if not word or " " in word:
            continue
        for seg in segments:
            text = seg.get("text") or ""
            match = re.search(
                rf"(?<![א-ת])((?:{'|'.join(_PARTICLE_PREFIXES)})\s+{re.escape(word)})(?![א-ת])",
                text,
            )
            if match is None:
                continue
            phrase = " ".join(match.group(1).split())
            if phrase in seen:
                continue
            seen.add(phrase)
            extra.append({**mark, "text": phrase})
            break
    return [*marks, *extra]


def _segment_context(segments: list[dict], index: int) -> tuple[str, str, str]:
    sentence = segments[index].get("text") or ""
    turn = " ".join(
        (seg.get("text") or "")
        for seg in segments[max(0, index - 1) : index + 2]
    )
    call = " ".join((seg.get("text") or "") for seg in segments)
    return sentence, turn, call


def _lexicon_candidates(lexicon: Iterable[str] | None) -> list[str]:
    out: list[str] = []
    for term in lexicon or []:
        text = " ".join(str(term).split())
        if text and text not in out:
            out.append(text)
        for part in text.split():
            if part not in out:
                out.append(part)
    return out


def _call_candidates(segments: list[dict]) -> list[str]:
    out: list[str] = []
    for seg in segments:
        words = (seg.get("text") or "").split()
        for width in (1, 2):
            for i in range(0, max(0, len(words) - width + 1)):
                phrase = " ".join(words[i : i + width])
                core = " ".join(_quote_cores(phrase))
                if core and core not in out:
                    out.append(core)
    return out


def _correction_candidates(heard: str) -> list[str]:
    try:
        from server.corrections import correction_pairs
    except Exception:
        return []
    found: list[str] = []
    heard_core = " ".join(_quote_cores(heard))
    try:
        pairs = correction_pairs(limit=40)
    except Exception:
        return []
    for before, after in pairs:
        before_core = " ".join(_quote_cores(before))
        after_core = " ".join(_quote_cores(after))
        if not after_core:
            continue
        if heard_core and (heard_core in before_core or before_core in heard_core):
            if after_core not in found:
                found.append(after_core)
        for left, right in zip(before.split(), after.split()):
            if _normalize_token(left) == _normalize_token(heard) and right not in found:
                found.append(right)
    return found


def _bert_candidates(heard: str, sentence: str, turn: str) -> list[str]:
    words = _quote_cores(heard)
    if len(words) != 1 or not _bert_available():
        return []
    left = _quote_cores(sentence)
    scored = _bert_loose_score(words[0], left, [], _quote_cores(turn)[:16])
    found = [str(item) for item in (scored.get("candidates") or [])]
    alt = str(scored.get("alt") or "")
    if alt:
        found.append(alt)
    return found


def _drop_fitting_marks(
    segments: list[dict],
    *,
    lexicon: Iterable[str] | None,
    score_fn: Callable[[str, str], dict] | None,
    use_model: bool,
) -> list[dict]:
    """Drop a mark when every content word is known and fits its sentence."""
    norms = _lexicon_norms(lexicon or ())
    cores: list[str] = []
    for seg in segments:
        for token in (seg.get("text") or "").split():
            cores.append(_core_hebrew(token)[1])
    out: list[dict] = []
    cursor = 0
    spans: list[tuple[int, int]] = []
    for seg in segments:
        count = len((seg.get("text") or "").split())
        spans.append((cursor, cursor + count))
        cursor += count
    for seg, (start, _end) in zip(segments, spans):
        kept: list[dict] = []
        for mark in seg.get("loose") or []:
            words = _quote_cores(str(mark.get("text") or ""))
            content = [word for word in words if not _protected_core(word)]
            if not content:
                kept.append(mark)
                continue
            fitting = True
            for word in content:
                stem = known_hebrew_stem(word) if use_model and score_fn is None else word
                if use_model and score_fn is None and not stem:
                    fitting = False
                    break
                index = next(
                    (start + offset for offset, token in enumerate((seg.get("text") or "").split()) if _core_hebrew(token)[1] == word),
                    start,
                )
                level = str(mark.get("level") or "word")
                if level not in _LOOSE_LEVELS:
                    level = "word"
                left, right, head = _context_window(cores, index, level)
                context = " ".join([*head, *left, *right])
                if score_fn is not None:
                    scored = score_fn(word, context) or {}
                elif use_model:
                    scored = _bert_loose_score(stem or word, left, right, head)
                else:
                    fitting = False
                    break
                if _score_is_loose(stem or word, scored, norms) or scored.get("unknown"):
                    fitting = False
                    break
            if not fitting:
                kept.append(mark)
        copied = {key: value for key, value in seg.items() if key != "loose"}
        if kept:
            copied["loose"] = kept
        out.append(copied)
    return out


def suggest_heard_span(
    heard: str,
    *,
    sentence: str = "",
    turn: str = "",
    call: str = "",
    lexicon: Iterable[str] | None = None,
    call_words: Iterable[str] | None = None,
    use_model: bool = True,
) -> list[str]:
    """Rank spelling suggestions for one uncertain span. Empty when nothing fits the sound."""
    candidates = [
        *_correction_candidates(heard),
        *_lexicon_candidates(lexicon),
        *list(call_words or []),
    ]
    if use_model:
        candidates.extend(_bert_candidates(heard, sentence, turn))
    return rank_context_suggestions(
        heard,
        candidates,
        sentence=sentence,
        turn=turn,
        call=call,
    )


def attach_context_suggestions(
    segments: list[dict],
    *,
    lexicon: Iterable[str] | None = None,
    relisten_fn: Callable[[dict, str], list[str]] | None = None,
    use_model: bool = True,
) -> list[dict]:
    """Fill alt and alts from heard consonants and the sentence, turn, and call."""
    lexicon_words = _lexicon_candidates(lexicon)
    call_words = _call_candidates(segments)
    relistens = 0
    out: list[dict] = []
    for index, seg in enumerate(segments):
        marks = list(seg.get("loose") or [])
        if not marks:
            out.append(seg)
            continue
        sentence, turn, call = _segment_context(segments, index)
        updated: list[dict] = []
        for raw in marks:
            mark = dict(raw) if isinstance(raw, dict) else {"text": str(raw), "level": "call"}
            heard = " ".join(str(mark.get("text") or "").split())
            if not heard:
                continue
            heard_again: list[str] = []
            if relisten_fn is not None and relistens < _LOOSE_RELISTEN_LIMIT:
                relistens += 1
                try:
                    heard_again = [
                        " ".join(str(item).split())
                        for item in (relisten_fn(seg, heard) or [])
                        if str(item).strip()
                    ]
                except Exception:
                    logger.debug("context relisten failed", exc_info=True)
                    heard_again = []
            candidates = [
                str(mark.get("alt") or ""),
                *list(mark.get("alts") or []),
                *heard_again,
                *lexicon_words,
                *call_words,
                *_correction_candidates(heard),
            ]
            if use_model:
                candidates.extend(_bert_candidates(heard, sentence, turn))
            # A laughter token is not a spelling suggestion for a spoken word.
            candidates = [
                candidate
                for candidate in candidates
                if not re.fullmatch(
                    r"[\s.,!?]*(?:\(צחוק\)|ח{2,}|(?:חה\s*){1,}|(?:הה\s*){2,})[\s.,!?]*",
                    str(candidate or ""),
                )
            ]
            ranked = rank_context_suggestions(
                heard,
                candidates,
                sentence=sentence,
                turn=turn,
                call=call,
                heard_again=heard_again,
            )
            stored = {"text": heard, "level": mark.get("level") or "call"}
            if ranked:
                stored["alt"] = ranked[0]
                stored["alts"] = ranked
            updated.append(stored)
        copied = {key: value for key, value in seg.items() if key != "loose"}
        if updated:
            copied["loose"] = updated
        out.append(copied)
    return out


def mark_loose_context(
    segments: list[dict],
    *,
    language: str = "he",
    lexicon: Iterable[str] | None = None,
    quote_fn: Callable[[str], list | None] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    relisten_fn: Callable[[dict, str], list[str]] | None = None,
) -> list[dict]:
    """Mark a poor fit at word, turn, and whole-call resolution.

    The heard text is never replaced. Each mark can carry suggested alts
    that keep the consonants that were heard.
    Word, turn, and call scores all run. The call pass also asks the
    configured model for short spans; without a model, the same words are
    scored against the whole transcript.
    """
    if not segments or language != "he":
        return segments
    if lexicon is None:
        lexicon = domain_lexicon()
    originals = [seg.get("text") for seg in segments]
    transcript = _call_transcript(segments)
    if not transcript:
        return apply_loose_quotes(segments, [], lexicon=lexicon)
    # Word and turn decide the mark. Call context is applied when ranking suggestions,
    # and the whole-call model can still add a span the sentence model missed.
    marks = _local_loose_marks(
        segments,
        lexicon=lexicon,
        score_fn=score_fn,
        levels=("word", "turn"),
        use_model=score_fn is not None or quote_fn is None,
    )
    if quote_fn is not None:
        call_marks = quote_fn(transcript)
    else:
        call_marks = _llm_loose_quotes(transcript)
    if call_marks is None:
        call_marks = _local_loose_marks(
            segments,
            lexicon=lexicon,
            score_fn=score_fn,
            levels=("call",),
            use_model=score_fn is not None or quote_fn is None,
        )
    marked = apply_loose_quotes(segments, [*marks, *(call_marks or [])], lexicon=lexicon)
    marked = _drop_fitting_marks(
        marked,
        lexicon=lexicon,
        score_fn=score_fn,
        use_model=score_fn is not None or quote_fn is None,
    )
    # Person First+Last near-misses are excluded from the generic loose pass
    # (names are protected). Attach them explicitly with a canonical alt.
    try:
        name_marks = person_name_consistency_marks(segments)
    except Exception:
        logger.debug("person name consistency marks failed", exc_info=True)
        name_marks = []
    if name_marks:
        marked = _attach_person_name_marks(marked, name_marks)
    marked = attach_context_suggestions(
        marked,
        lexicon=lexicon,
        relisten_fn=relisten_fn,
        use_model=score_fn is None and quote_fn is None,
    )
    marked = attach_dialogue_marks(marked)
    for seg, text in zip(marked, originals):
        seg["text"] = text
    return marked


def _loose_tokens(loose: Iterable | None) -> set[str]:
    tokens: set[str] = set()
    for mark in loose or []:
        raw = mark if isinstance(mark, str) else str((mark or {}).get("text") or "")
        for part in raw.split():
            core = _core_hebrew(part)[1] or _normalize_token(part)
            if core:
                tokens.add(core)
    return tokens


def _word_context_fit(core: str, scored: dict, norms: set[str], *, marked: bool) -> float:
    if marked:
        return 0.22
    if _protected_core(core) or _is_lexicon_core(core, norms):
        return 0.96
    if not scored:
        return 0.88
    if scored.get("unknown"):
        return 0.18
    if _score_is_loose(core, scored, norms):
        return 0.28
    heard = scored.get("heard")
    other = scored.get("best_other")
    if heard is None:
        return 0.86
    if other is None:
        return 0.92
    margin = float(other) - float(heard)
    # A closer rival lowers the fit even when the word is not marked loose.
    fit = 0.9 - max(0.0, margin) * 0.06
    if float(heard) < _LOOSE_HEARD_MAX:
        fit -= 0.08
    return max(0.35, min(1.0, fit))


def _known_past_stem(word: str) -> str:
    """אישרתי is often missing as one BERT token; the stem אישר is enough to score it."""
    bare = _normalize_token(word)
    if len(bare) < 5 or not bare.endswith("תי"):
        return ""
    return known_hebrew_stem(bare[:-2])


def _is_confirm_request(text: str) -> bool:
    return bool(_CONFIRM_REQUEST_RE.search(text or ""))


def _confirm_sound_near(heard: str, expected: str) -> bool:
    left = consonant_skeleton(heard).replace(" ", "")
    right = consonant_skeleton(expected).replace(" ", "")
    if not left or not right or left == right:
        return False
    if min(len(left), len(right)) < 3:
        return False
    if len(set(left) & set(right)) < 2:
        return False
    return _levenshtein(left, right) <= 2


def _nearest_confirm_reply(heard: str) -> str:
    ranked: list[tuple[int, str]] = []
    heard_skel = consonant_skeleton(heard).replace(" ", "")
    for reply in _CONFIRM_REPLIES:
        if not _confirm_sound_near(heard, reply):
            continue
        reply_skel = consonant_skeleton(reply).replace(" ", "")
        ranked.append((_levenshtein(heard_skel, reply_skel), reply))
    if not ranked:
        return ""
    ranked.sort()
    return ranked[0][1]


def _previous_spoken(segments: list[dict], index: int) -> dict | None:
    for cursor in range(index - 1, -1, -1):
        if str(segments[cursor].get("text") or "").strip():
            return segments[cursor]
    return None


def dialogue_reply_hint(segments: list[dict] | None, index: int | None) -> dict | None:
    """A short reply after a confirmation request. Does not rewrite text."""
    rows = list(segments or [])
    if index is None or index <= 0 or index >= len(rows):
        return None
    current = rows[index]
    previous = _previous_spoken(rows, index)
    if previous is None or not _is_confirm_request(str(previous.get("text") or "")):
        return None
    gap = float(current.get("t0") or 0.0) - float(previous.get("t1") or previous.get("t0") or 0.0)
    if gap > _DIALOGUE_REPLY_GAP_S:
        return None
    cores = [
        _core_hebrew(token)[1]
        for token in str(current.get("text") or "").split()
        if _core_hebrew(token)[1]
    ]
    content = [core for core in cores if not _protected_core(core)]
    if len(content) != 1:
        return None
    heard = content[0]
    if heard in _CONFIRM_REPLIES:
        return {"heard": heard, "expected": heard, "matched": True}
    expected = _nearest_confirm_reply(heard)
    if not expected:
        return None
    return {"heard": heard, "expected": expected, "matched": False}


def attach_dialogue_marks(segments: list[dict]) -> list[dict]:
    """Mark a near-miss reply to a confirmation request and suggest the reply."""
    out: list[dict] = []
    for index, seg in enumerate(segments or []):
        copied = dict(seg)
        if str(copied.get("source") or "") == "correction":
            out.append(copied)
            continue
        hint = dialogue_reply_hint(segments, index)
        if not hint or hint.get("matched"):
            out.append(copied)
            continue
        heard = str(hint["heard"])
        expected = str(hint["expected"])
        loose = [
            dict(mark) if isinstance(mark, dict) else {"text": str(mark), "level": "turn"}
            for mark in (copied.get("loose") or [])
        ]
        found = False
        for mark in loose:
            if _core_hebrew(str(mark.get("text") or ""))[1] != heard:
                continue
            mark["text"] = heard
            mark["level"] = mark.get("level") or "turn"
            mark["alt"] = expected
            alts = [expected, *[str(item) for item in (mark.get("alts") or []) if str(item) != expected]]
            mark["alts"] = alts[:_LOOSE_ALT_LIMIT]
            found = True
            break
        if not found:
            loose.append({"text": heard, "level": "turn", "alt": expected, "alts": [expected]})
        copied["loose"] = loose
        out.append(copied)
    return out


def sentence_consistency(
    text: str,
    *,
    context_segments: list[dict] | None = None,
    segment_index: int | None = None,
    loose: Iterable | None = None,
    lexicon: Iterable[str] | None = None,
    score_fn: Callable[[str, str], dict] | None = None,
    use_model: bool = True,
) -> float:
    """How well this sentence sits in the turn and the rest of the call.

    1.0 is a clean fit. A loose or unknown content word pulls the score down.
    The heard text is never rewritten.
    """
    sentence = " ".join(str(text or "").split())
    if not sentence:
        return 1.0
    norms = _lexicon_norms(lexicon or ())
    marked = _loose_tokens(loose)
    segments = [dict(seg) for seg in (context_segments or [{"text": sentence}])]
    index = 0 if segment_index is None else int(segment_index)
    if 0 <= index < len(segments):
        segments[index] = {**segments[index], "text": sentence}
    else:
        segments.append({"text": sentence})
        index = len(segments) - 1
    cores: list[str] = []
    owner: list[int] = []
    for seg_i, seg in enumerate(segments):
        for token in (seg.get("text") or "").split():
            cores.append(_core_hebrew(token)[1])
            owner.append(seg_i)
    fits: list[float] = []
    mlm = 0
    for pos, core in enumerate(cores):
        if owner[pos] != index:
            continue
        if not re.fullmatch(r"[א-ת]{2,14}", core or ""):
            continue
        if core in marked:
            fits.append(0.22)
            continue
        prev = next((cores[j] for j in range(pos - 1, -1, -1) if cores[j]), "")
        if prev in _NAME_CUES or _protected_core(core) or _is_lexicon_core(core, norms):
            fits.append(0.96)
            continue
        left, right, head = _context_window(cores, pos, "turn")
        context = " ".join([*head, *left, *right])
        scored: dict = {}
        if score_fn is not None:
            scored = score_fn(core, context) or {}
        elif use_model and _bert_available() and mlm < _LOOSE_MLM_LIMIT:
            stem = known_hebrew_stem(core) or _known_past_stem(core)
            if not stem:
                scored = {"unknown": True}
            else:
                mlm += 1
                scored = _bert_loose_score(stem, left, right, head)
        fits.append(_word_context_fit(core, scored, norms, marked=False))
    hint = dialogue_reply_hint(segments, index)
    if hint and hint.get("heard") and not hint.get("matched"):
        fits.append(0.22)
    elif hint and hint.get("matched"):
        fits = [max(fit, 0.9) for fit in fits] or [0.94]
    if not fits:
        return 0.94 if not marked else 0.28
    score = sum(fits) / len(fits)
    if marked:
        score = min(score, 0.48)
    if hint and hint.get("heard") and not hint.get("matched"):
        score = min(score, 0.36)
    return round(max(0.0, min(1.0, score)), 3)


def _attach_person_name_marks(
    segments: list[dict],
    marks: list[dict],
) -> list[dict]:
    """Attach name near-miss suggestions without the person-reference filter."""
    if not marks:
        return segments
    kept = _merge_loose_marks(
        mark for raw in marks if (mark := _as_loose_mark(raw)) is not None
    )
    out: list[dict] = []
    for seg in segments:
        text = seg.get("text") or ""
        existing = list(seg.get("loose") or [])
        seen = {str(item.get("text") or "") for item in existing}
        for mark in kept:
            match = _quote_in_text(mark["text"], text)
            if match is None or mark["text"] in seen:
                continue
            seen.add(mark["text"])
            stored = {"text": mark["text"], "level": mark.get("level") or "call"}
            if mark.get("alt"):
                stored["alt"] = mark["alt"]
            existing.append(stored)
        copied = {key: value for key, value in seg.items() if key != "loose"}
        copied["text"] = text
        if existing:
            copied["loose"] = existing
        out.append(copied)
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
        logits = _bert_logits(model, encoded)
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
    if is_repetition_hallucination(text or ""):
        return ""
    repaired = lexicon_correct(text, lexicon=lexicon)
    try:
        from server.corrections import apply_correction_pairs
        from server.voice_catalog import collapse_stutter_text

        repaired = apply_correction_pairs(repaired)
        repaired = collapse_stutter_text(repaired)
    except Exception:
        pass
    if is_repetition_hallucination(repaired):
        return ""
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
