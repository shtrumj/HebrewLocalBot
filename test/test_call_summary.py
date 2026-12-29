from __future__ import annotations

from pathlib import Path

from server.call_summary import (
    discover_recordings,
    extension_from_channel,
    list_summaries,
    recover_dropped_openings,
    save_call_record,
    save_summary,
    summarize_transcript,
)


def test_save_and_list_summaries(tmp_path: Path):
    path = tmp_path / "call_summaries.jsonl"
    first = save_summary(
        {
            "source_name": "a.wav",
            "transcript": "שלום",
            "summary": "שיחת ברכה",
            "language": "he",
        },
        path=path,
    )
    second = save_summary(
        {
            "source_name": "b.wav",
            "transcript": "hello",
            "summary": "greeting call",
            "language": "en",
        },
        path=path,
    )
    rows = list_summaries(limit=10, path=path)
    assert len(rows) == 2
    assert rows[0]["id"] == second["id"]
    assert rows[1]["id"] == first["id"]
    assert first["summary"] == "שיחת ברכה"


def test_discover_recordings(tmp_path: Path):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    wav = tmp_path / "call-1.wav"
    wav.write_bytes(b"RIFF")
    nested = tmp_path / "nested"
    nested.mkdir()
    mp3 = nested / "call-2.mp3"
    mp3.write_bytes(b"ID3")

    found = discover_recordings(tmp_path)
    names = {p.name for p in found}
    assert names == {"call-1.wav", "call-2.mp3"}


def test_extension_from_channel():
    assert extension_from_channel("SIP/100-0000001") == "100"
    assert extension_from_channel("DAHDI/1-1") == "1"
    assert extension_from_channel("") == ""


def test_save_call_record_local_fields(tmp_path: Path):
    path = tmp_path / "call_summaries.jsonl"
    row = save_call_record(
        text="שלום מה נשמע",
        source_phone="0521234567",
        extension="100",
        started_at="2026-12-07T05:00:00+00:00",
        ended_at="2026-12-07T05:01:10+00:00",
        channel="SIP/100-0001",
        uniqueid="1.2",
        path=path,
    )
    assert row["stored_on"] == "local"
    assert row["kind"] == "pbx_call"
    assert row["source_phone"] == "0521234567"
    assert row["extension"] == "100"
    assert row["text"] == "שלום מה נשמע"
    assert row["started_at"].startswith("2026-12-07")
    listed = list_summaries(limit=5, path=path)
    assert listed[0]["extension"] == "100"


def test_summarize_transcript_fallback_hebrew(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    result = summarize_transcript("לקוח ביקש עדכון על הזמנה", language="he")
    assert result["provider"] == "fallback"
    assert "סיכום" in result["summary"] or "לקוח" in result["summary"]
    assert result["processing_ms"] >= 0


def test_normalize_three_line_summary():
    from server.call_summary import _normalize_three_line_summary

    raw = "בעיה: החיבור נופל\nפתרון: תיאמו AnyDesk\nסנטימנט: ניטרלי, השיחה עניינית\nשורה ארבע"
    assert _normalize_three_line_summary(raw) == (
        "בעיה: החיבור נופל\nפתרון: תיאמו AnyDesk\nסנטימנט: ניטרלי, השיחה עניינית"
    )
    para = "החיבור נופל. הסכימו על AnyDesk. הלקוח נשמע רגוע."
    out = _normalize_three_line_summary(para)
    assert out.splitlines() == [
        "בעיה: החיבור נופל.",
        "פתרון: הסכימו על AnyDesk.",
        "סנטימנט: הלקוח נשמע רגוע.",
    ]


def test_summarize_prefers_openrouter_qwen_when_available(monkeypatch):
    from server import call_summary

    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-or-key")
    monkeypatch.setattr(
        call_summary,
        "resolve_llm_config",
        lambda: {
            "provider": "auto",
            "anthropic_api_key": "",
            "gemini_api_key": "fake-gemini",
            "openrouter_api_key": "fake-or-key",
        },
    )

    def fake_openrouter(*_a, **_k):
        return "נושא: חיבור\nמה קרה: תיקנו\nהמשך: מעקב מחר"

    def boom(*_a, **_k):
        raise AssertionError("gemini should not run when openrouter succeeds")

    monkeypatch.setattr(call_summary, "_openrouter_summarize", fake_openrouter)
    monkeypatch.setattr(call_summary, "_gemini_summarize", boom)
    result = call_summary.summarize_transcript("תמליל בדיקה", language="he")
    assert result["provider"] == "openrouter"
    assert result["model"] == "qwen/qwen4-35b-a3b"
    assert result["summary"].count("\n") == 2


def test_summarize_falls_back_to_gemini_when_openrouter_fails(monkeypatch):
    from server import call_summary

    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-or-key")
    monkeypatch.setattr(
        call_summary,
        "resolve_llm_config",
        lambda: {
            "provider": "auto",
            "anthropic_api_key": "",
            "gemini_api_key": "fake-gemini",
            "openrouter_api_key": "fake-or-key",
        },
    )

    def fail_or(*_a, **_k):
        raise RuntimeError("openrouter HTTP 503: overloaded")

    def fake_gemini(*_a, **_k):
        return "נושא: חיבור\nמה קרה: תיקנו\nהמשך: מעקב מחר"

    monkeypatch.setattr(call_summary, "_openrouter_summarize", fail_or)
    monkeypatch.setattr(call_summary, "_gemini_summarize", fake_gemini)
    result = call_summary.summarize_transcript("תמליל בדיקה", language="he")
    assert result["provider"] == "gemini"
    assert result["model"] == "gemini-3.5-flash-lite"


def test_summarize_crm_call_skips_empty_transcript(monkeypatch):
    from server import call_summary

    monkeypatch.setattr(
        "server.crm.get_call",
        lambda cid, path=None: {
            "id": cid,
            "transcript": "",
            "summary": "",
            "subject": "",
            "segments": [],
        },
    )
    monkeypatch.setattr(
        call_summary,
        "summarize_transcript",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should not call LLM")),
    )
    result = call_summary.summarize_crm_call("empty.1")
    assert result["skipped"] is True
    assert result["provider"] == "empty"


def test_summarize_all_only_missing_skips_existing_llm(monkeypatch, tmp_path: Path):
    """סכם הכל with only_missing must not call Gemini for calls that already have a summary."""
    from server import call_summary
    from server.db import ensure_db, connect

    db = tmp_path / "crm.db"
    ensure_db(db)
    with connect(db) as conn:
        conn.execute(
            """
            INSERT INTO calls (id, started_at, ended_at, created_at, transcript, summary, subject)
            VALUES
              ('has-llm', '2026-12-13T10:00:00+00:00', '2026-12-13T10:01:00+00:00',
               '2026-12-13T10:01:00+00:00', 'תמליל ישן',
               'נושא קיים\nמה קרה\nהמשך', 'נושא קיים'),
              ('needs', '2026-12-13T11:00:00+00:00', '2026-12-13T11:01:00+00:00',
               '2026-12-13T11:01:00+00:00', 'תמליל חדש בלי סיכום',
               '', ''),
              ('fallback', '2026-12-13T12:00:00+00:00', '2026-12-13T12:01:00+00:00',
               '2026-12-13T12:01:00+00:00', 'תמליל עם fallback',
               'סיכום אוטומטי: קטע', '')
            """
        )
        conn.commit()

    called: list[str] = []

    def fake_summarize(cid, language="he", force=False):
        called.append(cid)
        return {"call_id": cid, "skipped": False, "provider": "gemini"}

    monkeypatch.setattr(call_summary, "summarize_crm_call", fake_summarize)
    progress = call_summary.summarize_all_crm_calls(only_missing=True, path=db)
    assert set(called) == {"needs", "fallback"}
    assert "has-llm" not in called
    assert progress["total"] == 2
    assert progress["skipped_existing"] == 1
    assert progress["only_missing"] is True


def test_uncovered_gaps_include_a_long_missed_sentence():
    import numpy as np

    from server.call_summary import _uncovered_speech_gaps

    rate = 16_000
    samples = np.zeros(rate * 6, dtype=np.float32)
    samples[rate : rate * 5] = 2000.0
    gaps = _uncovered_speech_gaps(samples, [], sample_rate=rate)
    assert gaps
    covered = sum(max(0.0, gap1 - gap0) for gap0, gap1 in gaps)
    assert covered >= 3.0
    assert all(gap1 - gap0 <= 2.6 for gap0, gap1 in gaps)


def test_uncovered_recovery_skips_crosstalk_gibberish(monkeypatch):
    """A sub-second bleed spike must not become a fake Hebrew word like חככה."""
    import numpy as np

    from server import call_summary

    samples = np.zeros(16_000, dtype=np.float32)
    # 0.2s loud click with no real speech around it.
    samples[int(0.5 * 16_000) : int(0.7 * 16_000)] = 3000.0
    words = [
        {"text": "אוקיי.", "t0": 0.0, "t1": 0.3, "probability": 0.95, "speaker": "agent"},
        {"text": "אוקיי.", "t0": 1.2, "t1": 1.5, "probability": 0.95, "speaker": "agent"},
    ]

    def fake_decode(*_args, **_kwargs):
        return [
            {
                "text": "חככה",
                "t0": 0.45,
                "t1": 0.75,
                "probability": 0.35,
            }
        ]

    monkeypatch.setattr(call_summary, "_decode_clip", fake_decode)
    monkeypatch.setattr(
        call_summary,
        "_uncovered_speech_gaps",
        lambda *_a, **_k: [(0.5, 0.7)],
    )
    recovered = call_summary._recover_uncovered_words(
        words,
        samples,
        speaker="agent",
        model_id="test",
        language="he",
        sample_rate=16_000,
    )
    assert not any("חככה" in str(w.get("text") or "") for w in recovered)


def test_adapter_text_keeps_whisper_word_times():
    from server.call_summary import align_adapter_words

    original = [
        {"text": "אופק", "t0": 1.20, "t1": 1.74, "probability": 0.99},
        {"text": "זה", "t0": 1.74, "t1": 1.90, "probability": 0.97},
        {"text": "שוב", "t0": 1.90, "t1": 2.18, "probability": 0.97},
        {"text": "עידו.", "t0": 2.18, "t1": 2.48, "probability": 0.92},
    ]
    adapted = [
        {"text": text, "t0": 0.0, "t1": 0.1, "probability": 1.0}
        for text in ("אופק", "זה", "שוב", "וידאו.")
    ]
    aligned = align_adapter_words(adapted, original, 0.0, 4.9)
    assert [word["text"] for word in aligned] == ["אופק", "זה", "שוב", "וידאו."]
    assert [(word["t0"], word["t1"]) for word in aligned] == [
        (1.20, 1.74),
        (1.74, 1.90),
        (1.90, 2.18),
        (2.18, 2.48),
    ]
    assert aligned[0]["probability"] == 0.99


def test_opening_words_come_back_in_front_of_the_sentence():
    words = [
        {"text": "!", "t0": 0.0, "t1": 0.1, "speaker": "caller"},
        {"text": "רוצה...", "t0": 0.2, "t1": 0.8, "speaker": "caller"},
        {"text": "מה", "t0": 0.44, "t1": 0.7, "speaker": "agent"},
        {"text": "נשמע?", "t0": 0.74, "t1": 1.2, "speaker": "agent"},
    ]

    def decode(t0, t1):
        if t1 < 1.5:
            return [
                {"text": "אני", "t0": 0.1, "t1": 0.35},
                {"text": "רוצה...", "t0": 0.4, "t1": 0.9},
            ]
        return [
            {"text": "יאללה", "t0": 0.0, "t1": 0.4},
            {"text": "סגי,", "t0": 0.5, "t1": 0.9},
            {"text": "מה", "t0": 1.1, "t1": 1.2},
            {"text": "נשמע?", "t0": 1.24, "t1": 1.5},
        ]

    # One speaker at a time, the way each leg is recovered.
    caller = recover_dropped_openings(words[:2], decode)
    agent = recover_dropped_openings(words[2:], decode)
    assert [word["text"] for word in caller] == ["אני", "רוצה..."]
    assert [word["text"] for word in agent] == ["יאללה", "סגי,", "מה", "נשמע?"]
    assert agent[2]["t0"] == 1.1


def test_voiced_thank_you_written_as_laughter_is_rechecked(monkeypatch):
    import numpy as np

    from server import call_summary

    seen = []

    def fake_base(samples, t0, t1, **_kwargs):
        seen.append((t0, t1))
        return "תודה רבה."

    monkeypatch.setattr(call_summary, "_base_text", fake_base)
    audio = np.zeros(16_000 * 10, dtype=np.float32)
    segments = [
        {"speaker": "caller", "text": "תודה.", "t0": 1.0, "t1": 1.6},
        {
            "speaker": "caller",
            "text": "חיכנך. חחח.",
            "t0": 5.0,
            "t1": 5.56,
            "loose": [{"text": "חיכנך", "level": "call", "alt": "חחח"}],
        },
    ]
    fixed = call_summary.recheck_laughter_turns(
        segments, {"caller": audio}, model_id="base", language="he"
    )
    assert fixed[1]["text"] == "תודה רבה."
    assert "loose" not in fixed[1]
    assert (2.0, 8.56) in [(round(a, 2), round(b, 2)) for a, b in seen]


def test_unvoiced_burst_written_as_a_word_is_dropped(monkeypatch):
    import numpy as np

    from server import call_summary

    monkeypatch.setattr(call_summary, "_base_text", lambda *a, **k: "חחחח")
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 6000, 16_000 * 6).astype(np.float32)
    segments = [{"speaker": "caller", "text": "כן,", "t0": 4.05, "t1": 4.33}]
    fixed = call_summary.recheck_laughter_turns(
        segments, {"caller": noise}, model_id="base", language="he"
    )
    assert fixed == []


def test_laughter_confirmed_by_second_listen_stays(monkeypatch):
    import numpy as np

    from server import call_summary

    monkeypatch.setattr(call_summary, "_base_text", lambda *a, **k: "חחח.")
    segments = [{"speaker": "agent", "text": "(צחוק)", "t0": 2.0, "t1": 2.6}]
    fixed = call_summary.recheck_laughter_turns(
        segments, {"agent": np.zeros(16_000 * 5, dtype=np.float32)}, model_id="base"
    )
    assert fixed[0]["text"] == "(צחוק)"


def test_opening_name_follows_mixed_recording_and_later_mentions(monkeypatch):
    import numpy as np

    from server import call_summary

    monkeypatch.setattr(
        call_summary, "_base_text", lambda *a, **k: "אהלו. אופק זה שוב עידו."
    )
    segments = [
        {"speaker": "agent", "text": "הלו.", "t0": 0.0, "t1": 1.16},
        {"speaker": "caller", "text": "אופק זה שוב וידאו.", "t0": 1.44, "t1": 2.48},
        {"speaker": "caller", "text": "אופק.", "t0": 7.26, "t1": 7.65},
        {"speaker": "caller", "text": "עידו?", "t0": 780.5, "t1": 781.0},
        {"speaker": "caller", "text": "הרגע, עידו, מה הסיסמה שלך?", "t0": 814.3, "t1": 816.3},
    ]
    fixed = call_summary.repair_opening_name_from_mix(
        segments, np.zeros(16_000 * 4, dtype=np.float32), model_id="base"
    )
    assert [seg["text"] for seg in fixed] == [
        "הלו.",
        "אופק זה שוב עידו.",
        "אופק.",
        "עידו?",
        "הרגע, עידו, מה הסיסמה שלך?",
    ]
