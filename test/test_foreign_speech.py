from server.foreign_speech import (
    apply_foreign_recovery,
    merge_bilingual_words,
    merge_opening_words,
    recover_russian_call,
    scores_invite_language_check,
    translate_lines,
)


def _low_rows(count: int = 6) -> list[dict]:
    return [
        {
            "speaker": "agent",
            "text": f"משפט {index}",
            "t0": float(index),
            "t1": float(index) + 0.8,
            "consistency": 0.22,
            "asr_confidence": 0.58,
        }
        for index in range(count)
    ]


def test_opening_window_replaces_a_late_full_decode():
    full = [{"text": "вайфай", "t0": 2.8, "t1": 3.4, "speaker": "agent"}]
    opening = [
        {"text": "Доброе", "t0": 1.1, "t1": 1.6, "speaker": "agent"},
        {"text": "утро", "t0": 1.6, "t1": 2.1, "speaker": "agent"},
        {"text": "вайфай", "t0": 8.2, "t1": 8.8, "speaker": "agent"},
    ]
    merged = merge_opening_words(full, opening)
    assert [word["text"] for word in merged] == ["Доброе", "утро", "вайфай"]


def test_low_context_and_asr_invite_a_language_check():
    assert scores_invite_language_check(_low_rows()) is True


def test_clear_hebrew_scores_do_not_invite_a_language_check():
    rows = _low_rows()
    for row in rows:
        row["consistency"] = 0.91
        row["asr_confidence"] = 0.94
    assert scores_invite_language_check(rows) is False


def test_missing_asr_still_checks_when_context_is_low():
    rows = _low_rows()
    for row in rows:
        row.pop("asr_confidence")
    assert scores_invite_language_check(rows) is True


def test_translate_lines_keeps_russian_when_the_model_returns_the_wrong_count():
    lines = ["привет", "как дела"]
    assert translate_lines(lines, translate_fn=lambda _chunk: ["שלום"]) == lines


def test_russian_call_is_replaced_with_hebrew(monkeypatch, tmp_path):
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "server.foreign_speech._speech_sources",
        lambda _call_id, _segments: [("agent", audio)],
    )

    def detect(_path):
        return {"language": "ru", "probability": 0.96, "russian": 0.96}

    def transcribe(_path):
        return {
            "segments": [
                {
                    "text": "Доброе утро",
                    "start": 0.4,
                    "end": 1.6,
                    "words": [
                        {"word": "Доброе", "start": 0.4, "end": 0.9, "probability": 0.91},
                        {"word": "утро", "start": 0.95, "end": 1.6, "probability": 0.88},
                    ],
                }
            ]
        }

    recovered = recover_russian_call(
        "call-ru",
        _low_rows(),
        detect_fn=detect,
        transcribe_fn=transcribe,
        translate_fn=lambda lines: ["בוקר טוב" for _ in lines],
    )
    assert recovered is not None
    assert recovered[0]["text"] == "בוקר טוב"
    assert recovered[0]["source_text"] == "Доброе утро"
    assert recovered[0]["source_language"] == "ru"
    assert recovered[0]["translated"] is True
    assert recovered[0]["speaker"] == "agent"


def test_hebrew_language_leaves_the_transcript(monkeypatch, tmp_path):
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "server.foreign_speech._speech_sources",
        lambda _call_id, _segments: [("agent", audio)],
    )
    recovered = recover_russian_call(
        "call-he",
        _low_rows(),
        detect_fn=lambda _path: {"language": "he", "probability": 0.99, "russian": 0.01},
        transcribe_fn=lambda _path: (_ for _ in ()).throw(AssertionError("should not decode")),
        translate_fn=lambda lines: lines,
    )
    assert recovered is None


def test_apply_foreign_recovery_scores_the_hebrew_lines(monkeypatch, tmp_path):
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "server.foreign_speech._speech_sources",
        lambda _call_id, _segments: [("agent", audio)],
    )
    monkeypatch.setattr(
        "server.sentence_scores.attach_consistency_scores",
        lambda segments, **_kwargs: [{**seg, "consistency": 0.8} for seg in segments],
    )
    recovered, meta = apply_foreign_recovery(
        "call-ru",
        _low_rows(),
        detect_fn=lambda _path: {"language": "ru", "russian": 0.97},
        transcribe_fn=lambda _path: {
            "segments": [
                {
                    "words": [
                        {"word": "Здравствуйте", "start": 0.2, "end": 1.1, "probability": 0.9}
                    ]
                }
            ]
        },
        translate_fn=lambda lines: ["שלום" for _ in lines],
    )
    assert meta["translated_from"] == "ru"
    assert recovered[0]["text"] == "שלום"
    assert recovered[0]["consistency"] == 0.8


def test_bilingual_merge_keeps_confident_hebrew_and_russian():
    hebrew = [
        {"text": "שירון", "t0": 0.1, "t1": 0.6, "probability": 0.96, "speaker": "agent"},
        {"text": "היה", "t0": 0.6, "t1": 0.9, "probability": 0.94, "speaker": "agent"},
        {"text": "אמור", "t0": 0.9, "t1": 1.3, "probability": 0.95, "speaker": "agent"},
        {"text": "שלום", "t0": 3.0, "t1": 3.4, "probability": 0.55, "speaker": "agent"},
    ]
    russian = [
        {"text": "Ярона", "t0": 0.1, "t1": 0.6, "probability": 0.42, "speaker": "agent"},
        {"text": "амур", "t0": 0.7, "t1": 1.2, "probability": 0.38, "speaker": "agent"},
        {"text": "Доброе", "t0": 2.8, "t1": 3.3, "probability": 0.93, "speaker": "agent"},
        {"text": "утро", "t0": 3.3, "t1": 3.7, "probability": 0.91, "speaker": "agent"},
    ]
    merged = merge_bilingual_words(hebrew, russian)
    texts = [word["text"] for word in merged]
    assert "שירון" in texts
    assert "אמור" in texts
    assert "Доброе" in texts
    assert "утро" in texts
    assert "Ярона" not in texts
    assert "שלום" not in texts


def test_recovery_drops_a_hallucinated_ending(monkeypatch, tmp_path):
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "server.foreign_speech._speech_sources",
        lambda _call_id, _segments: [("agent", audio)],
    )
    recovered = recover_russian_call(
        "call-end",
        _low_rows(),
        detect_fn=lambda _path: {"language": "ru", "russian": 0.96},
        transcribe_fn=lambda _path: {
            "segments": [
                {
                    "words": [
                        {"word": "Спасибо", "start": 1.0, "end": 1.6, "probability": 0.9},
                        {"word": "Продолжение", "start": 4.0, "end": 4.6, "probability": 0.8},
                        {"word": "следует", "start": 4.6, "end": 5.1, "probability": 0.8},
                    ]
                }
            ]
        },
        translate_fn=lambda lines: ["תודה" if "Спасибо" in line else "המשך" for line in lines],
    )
    assert recovered is not None
    assert [row["text"] for row in recovered] == ["תודה"]


def test_mixed_call_translates_only_the_russian_lines(monkeypatch, tmp_path):
    audio = tmp_path / "mixed.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "server.foreign_speech._speech_sources",
        lambda _call_id, _segments: [("agent", audio)],
    )

    def russian_decode(_path):
        return {
            "segments": [
                {
                    "words": [
                        {"word": "Ярона", "start": 0.1, "end": 0.6, "probability": 0.40},
                        {"word": "амур", "start": 0.7, "end": 1.2, "probability": 0.36},
                        {"word": "Доброе", "start": 3.0, "end": 3.5, "probability": 0.94},
                        {"word": "утро", "start": 3.5, "end": 3.9, "probability": 0.92},
                    ]
                }
            ]
        }

    def hebrew_decode(_path):
        return {
            "segments": [
                {
                    "words": [
                        {"word": "שירון", "start": 0.1, "end": 0.6, "probability": 0.97},
                        {"word": "אמור", "start": 0.7, "end": 1.2, "probability": 0.95},
                        {"word": "בוקר", "start": 3.0, "end": 3.5, "probability": 0.50},
                    ]
                }
            ]
        }

    recovered = recover_russian_call(
        "call-mixed",
        _low_rows(),
        detect_fn=lambda _path: {"language": "ru", "russian": 0.96},
        transcribe_fn=russian_decode,
        hebrew_transcribe_fn=hebrew_decode,
        translate_fn=lambda lines: ["בוקר טוב" for _ in lines],
    )
    assert recovered is not None
    texts = [row["text"] for row in recovered]
    assert any("שירון" in text for text in texts)
    assert any(text == "בוקר טוב" for text in texts)
    hebrew_rows = [row for row in recovered if row.get("source_language") == "he"]
    russian_rows = [row for row in recovered if row.get("source_language") == "ru"]
    assert hebrew_rows
    assert russian_rows
    assert all(row.get("translated") is False for row in hebrew_rows)
