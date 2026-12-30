from pathlib import Path

import pytest

from server.asr_enhance import sentence_consistency
from server.sentence_scores import (
    apply_edited_asr,
    asr_stats,
    asr_weak_tokens,
    attach_asr_weak_marks,
    backfill_asr_confidence,
    call_quality_scores,
    consistency_allows_tika,
    ensure_sentence_scores,
    remaining_asr_confidence,
    score_draft_sentence,
    slice_asr_words,
)
from server.voice_catalog import (
    catalog_dir,
    group_words_into_turns,
    load_segments,
    save_manifest,
    save_segments,
    split_long_segment,
    write_wav_pcm16,
)


def _loose_score(core: str, _context: str) -> dict:
    if core in {"החור", "מיטרוץ"}:
        return {"heard": 0.2, "best_other": 5.0, "alt": "לאחור"}
    return {"heard": 4.2, "best_other": 4.4}


def test_slice_asr_words_skips_the_same_word_from_an_earlier_sentence():
    words = [
        {"text": "של", "t0": 84.98, "t1": 85.7, "probability": 1.0},
        {"text": "בעיקר", "t0": 90.0, "t1": 90.6, "probability": 0.83},
        {"text": "של", "t0": 92.84, "t1": 93.14, "probability": 1.0},
    ]
    matched = slice_asr_words(
        words,
        t0=88.47,
        t1=94.29,
        text="בעיקר איות וסגנון של מיילים.",
    )
    shel = [word for word in matched if word["text"] == "של"]
    assert shel and shel[0]["t0"] == 92.84


def test_group_words_keeps_min_asr_confidence():
    turns = group_words_into_turns(
        [
            {"text": "אני", "t0": 0.0, "t1": 0.2, "probability": 0.91, "speaker": "agent"},
            {"text": "בודק", "t0": 0.2, "t1": 0.5, "probability": 0.33, "speaker": "agent"},
            {"text": "עכשיו", "t0": 0.5, "t1": 0.8, "probability": 0.88, "speaker": "agent"},
        ]
    )
    assert len(turns) == 1
    assert turns[0]["asr_confidence"] == 0.33
    assert abs(turns[0]["asr_confidence_mean"] - ((0.91 + 0.33 + 0.88) / 3)) < 1e-9
    assert [word["text"] for word in turns[0]["asr_words"]] == ["אני", "בודק", "עכשיו"]


def test_split_keeps_weak_word_on_its_piece():
    text = (
        "אושר מיכל, יצאתי לקחת את הכלב הביתה ואני חוזרת, יש לי פגישה בשלוש, "
        "אני הודעתי לבחור שאני אאחר בכמה דקות. שאני אגיע בשלוש וכמה דקות, "
        "אבל הוא וכנראה יגיע בזמן. קוראים לו אלון, הוא איש לראות איש מוויז'ואל, "
        "מכירות אני כבר איתן לך, השנייה, אני איתן לך את המספר לרכב שלום."
    )
    words = []
    cursor = 2.0
    for token in text.split():
        prob = 0.21 if "מכירות" in token else 0.9
        words.append({"text": token, "probability": prob, "t0": cursor, "t1": cursor + 0.3})
        cursor += 0.35
    pieces = split_long_segment(
        {
            "speaker": "caller",
            "text": text,
            "t0": 2.0,
            "t1": cursor,
            "asr_words": words,
            "asr_confidence": 0.21,
            "asr_confidence_mean": 0.88,
        }
    )
    assert len(pieces) > 1
    marked = [piece for piece in pieces if "מכירות" in piece["text"]]
    assert marked
    assert marked[0]["asr_confidence"] == 0.21
    clean = [piece for piece in pieces if "מכירות" not in piece["text"] and piece.get("asr_confidence") is not None]
    assert clean
    assert all(piece["asr_confidence"] >= 0.9 for piece in clean)


def test_loose_sentence_gets_low_consistency():
    clean = sentence_consistency(
        "אני בודק את המחשב עכשיו",
        lexicon=["טרוט"],
        score_fn=_loose_score,
        use_model=False,
    )
    weak = sentence_consistency(
        "אני בודק את החור עכשיו",
        loose=[{"text": "החור", "alt": "לאחור"}],
        lexicon=["טרוט"],
        score_fn=_loose_score,
        use_model=False,
    )
    assert clean > 0.75
    assert weak < 0.5
    assert weak < clean


def test_manual_edit_does_not_invent_asr_certainty():
    original = [
        {"text": "אני", "probability": 0.9},
        {"text": "בודק", "probability": 0.31},
        {"text": "החור", "probability": 0.22},
    ]
    kept = remaining_asr_confidence("אני בודק לאחור", original, original_confidence=0.22)
    assert kept["asr_manual"] is False
    assert kept["asr_confidence"] == 0.31
    near = remaining_asr_confidence(
        "אושר מטרות",
        [
            {"text": "עושר", "probability": 0.81},
            {"text": "מיטרוץ.", "probability": 0.54},
        ],
        original_confidence=0.54,
    )
    assert near["asr_manual"] is False
    assert near["asr_confidence"] == 0.81
    replaced = remaining_asr_confidence("משפט חדש לגמרי", original, original_confidence=0.22)
    assert replaced["asr_manual"] is True
    assert replaced["asr_confidence"] == 0.22
    assert asr_stats(original)["asr_confidence"] == 0.22


def test_backfill_and_draft_do_not_rewrite_text(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.get_call_storage_path", lambda call_id, path=None: "")
    call_id = "call-scores"
    base = catalog_dir(call_id)
    write_wav_pcm16(base / "agent.wav", b"\x00\x10" * 1600)
    save_manifest(call_id, {"caller": "0500000000"})
    original = "אני בודק את החור עכשיו"
    save_segments(
        call_id,
        [
            {
                "speaker": "agent",
                "text": original,
                "t0": 0.0,
                "t1": 1.4,
                "final": True,
                "loose": [{"text": "החור", "alt": "לאחור"}],
            }
        ],
    )

    def decode(_path: Path):
        return [
            {"text": "אני", "t0": 0.0, "t1": 0.2, "probability": 0.93},
            {"text": "בודק", "t0": 0.2, "t1": 0.5, "probability": 0.81},
            {"text": "את", "t0": 0.5, "t1": 0.6, "probability": 0.9},
            {"text": "החור", "t0": 0.6, "t1": 0.9, "probability": 0.27},
            {"text": "עכשיו", "t0": 0.9, "t1": 1.3, "probability": 0.88},
        ]

    filled = backfill_asr_confidence(call_id, load_segments(call_id), decode_fn=decode)
    assert filled[0]["text"] == original
    assert filled[0]["asr_confidence"] == 0.27

    scored = ensure_sentence_scores(
        call_id,
        decode_fn=decode,
        score_fn=_loose_score,
        use_model=False,
    )
    assert scored[0]["text"] == original
    assert scored[0]["asr_confidence"] == 0.27
    assert scored[0]["consistency"] < 0.5

    same = score_draft_sentence(
        call_id,
        text=original,
        speaker="agent",
        t0=0.0,
        t1=1.4,
        segment_index=0,
        score_fn=_loose_score,
        use_model=False,
    )
    assert same["consistency"] < 0.5
    draft = score_draft_sentence(
        call_id,
        text="אני בודק את המחשב עכשיו",
        speaker="agent",
        t0=0.0,
        t1=1.4,
        segment_index=0,
        score_fn=_loose_score,
        use_model=False,
    )
    saved = load_segments(call_id)
    assert saved[0]["text"] == original
    assert draft["text_unchanged"] is True
    assert draft["consistency"] > scored[0]["consistency"]
    assert draft["asr_manual"] is False
    assert draft["asr_confidence"] == 0.81

    rewritten = score_draft_sentence(
        call_id,
        text="נוסח אחר לגמרי כאן",
        speaker="agent",
        t0=0.0,
        t1=1.4,
        segment_index=0,
        score_fn=_loose_score,
        use_model=False,
    )
    assert load_segments(call_id)[0]["text"] == original
    assert rewritten["asr_manual"] is True
    assert rewritten["asr_confidence"] == 0.27


def test_sentence_asr_points_at_the_weak_word():
    marks = asr_weak_tokens(
        {
            "text": "יש לי פה... או... אה...",
            "asr_words": [
                {"text": "יש", "probability": 1.0},
                {"text": "לי", "probability": 1.0},
                {"text": "פה...", "probability": 0.953},
                {"text": "או...", "probability": 0.405},
                {"text": "אה...", "probability": 0.973},
            ],
        }
    )
    assert [mark["text"] for mark in marks] == ["או..."]
    assert marks[0]["probability"] == 0.405
    assert marks[0]["occurrence"] == 0
    repeated = asr_weak_tokens(
        {
            "text": "שאני לא לא יודע",
            "asr_words": [
                {"text": "שאני", "probability": 0.99},
                {"text": "לא", "probability": 0.98},
                {"text": "לא", "probability": 0.41},
                {"text": "יודע", "probability": 0.97},
            ],
        }
    )
    assert repeated == [{"text": "לא", "probability": 0.41, "occurrence": 1}]
    assert asr_weak_tokens(
        {
            "text": "בירוק.",
            "asr_words": [{"text": "בירוק.", "probability": 0.884}],
        }
    ) == []

    marked = attach_asr_weak_marks(
        [
            {
                "text": "צריך להחליף שם",
                "asr_words": [
                    {"text": "צריך", "probability": 0.99},
                    {"text": "להחליף", "probability": 0.41},
                    {"text": "שם", "probability": 0.98},
                ],
            }
        ],
        use_model=False,
        suggest_fn=lambda heard, _sentence: ["להחליק", "הכלב"] if "להחליף" in heard else [],
    )
    assert marked[0]["text"] == "צריך להחליף שם"
    assert marked[0]["asr_weak"][0]["text"] == "להחליף"
    assert marked[0]["asr_weak"][0]["alts"] == ["להחליק"]


def test_saved_correction_keeps_remaining_asr_and_manual_rewrite():
    original = [
        {"text": "אני", "probability": 0.93},
        {"text": "בודק", "probability": 0.81},
        {"text": "את", "probability": 0.9},
        {"text": "החור", "probability": 0.22},
        {"text": "עכשיו", "probability": 0.88},
    ]
    partial = apply_edited_asr(
        {
            "text": "אני בודק את המחשב עכשיו",
            "source": "correction",
            "asr_confidence": 0.22,
            "asr_confidence_mean": 0.75,
            "asr_words": original,
        }
    )
    assert partial["asr_manual"] is False
    assert partial["asr_confidence"] == 0.81
    assert [word["text"] for word in partial["asr_words"]] == [
        "אני",
        "בודק",
        "את",
        "החור",
        "עכשיו",
    ]

    rewritten = apply_edited_asr(
        {
            "text": "נוסח אחר לגמרי כאן",
            "source": "correction",
            "asr_confidence": 0.22,
            "asr_confidence_mean": 0.75,
            "asr_words": original,
        }
    )
    assert rewritten["asr_manual"] is True
    assert rewritten["asr_confidence"] == 0.22


def test_correction_save_updates_sentence_meters(tmp_path: Path, monkeypatch):
    from server import corrections
    from server.corrections import apply_correction

    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.get_call_storage_path", lambda call_id, path=None: "")
    monkeypatch.setattr(corrections, "GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr(corrections, "ROOT", tmp_path)
    monkeypatch.setattr(corrections, "_promote_lexicon", lambda after_text: None)
    db = tmp_path / "test.db"
    monkeypatch.setattr("server.db.DB_PATH", db)

    call_id = "call-save-meters"
    base = catalog_dir(call_id)
    write_wav_pcm16(base / "agent.wav", b"\x00\x10" * 16000)
    save_manifest(call_id, {"caller": "0500000000"})
    save_segments(
        call_id,
        [
            {
                "speaker": "agent",
                "text": "אני בודק את החור עכשיו",
                "t0": 0.0,
                "t1": 1.4,
                "final": True,
                "loose": [{"text": "החור", "alt": "לאחור"}],
                "consistency": 0.31,
                "asr_confidence": 0.22,
                "asr_confidence_mean": 0.75,
                "asr_words": [
                    {"text": "אני", "probability": 0.93, "t0": 0.0, "t1": 0.2},
                    {"text": "בודק", "probability": 0.81, "t0": 0.2, "t1": 0.5},
                    {"text": "את", "probability": 0.9, "t0": 0.5, "t1": 0.6},
                    {"text": "החור", "probability": 0.22, "t0": 0.6, "t1": 0.9},
                    {"text": "עכשיו", "probability": 0.88, "t0": 0.9, "t1": 1.3},
                ],
            }
        ],
    )

    partial = apply_correction(
        call_id,
        text="אני בודק את המחשב עכשיו",
        speaker="agent",
        t0=0.0,
        t1=1.4,
        path=db,
    )
    saved = partial["segments"][0]
    assert saved["text"] == "אני בודק את המחשב עכשיו"
    assert saved["consistency"] > 0.31
    assert saved["asr_manual"] is False
    assert saved["asr_confidence"] == 0.81

    rewritten = apply_correction(
        call_id,
        text="נוסח אחר לגמרי כאן",
        speaker="agent",
        t0=0.0,
        t1=1.4,
        path=db,
    )
    rewritten_seg = rewritten["segments"][0]
    assert rewritten_seg["text"] == "נוסח אחר לגמרי כאן"
    assert rewritten_seg["asr_manual"] is True
    assert rewritten_seg["consistency"] is not None


def test_call_quality_scores_average_consistency_and_asr():
    scores = call_quality_scores(
        [
            {"text": "שלום", "consistency": 0.8, "asr_confidence": 0.9},
            {"text": "מה נשמע", "consistency": 0.4, "asr_confidence": 0.5},
            {"text": "  "},
        ]
    )
    assert scores["consistency"] == pytest.approx(0.6)
    assert scores["asr_confidence"] == pytest.approx(0.7)
    assert scores["scored_sentences"] == 2


def test_tika_is_blocked_below_the_consistency_floor():
    assert consistency_allows_tika(0.59) is False
    assert consistency_allows_tika(0.60) is True
    assert consistency_allows_tika(None) is True


def _unscored_call(tmp_path: Path, monkeypatch, call_id: str) -> None:
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.STAGING_ROOT", tmp_path / "catalog")
    monkeypatch.setattr("server.storage.get_call_storage_path", lambda call_id, path=None: "")
    base = catalog_dir(call_id)
    for kind in ("caller", "agent", "mixed"):
        write_wav_pcm16(base / f"{kind}.wav", b"\x00\x10" * 1600)
    save_manifest(call_id, {"caller": "0500000000"})
    save_segments(
        call_id,
        [
            {"speaker": "agent", "text": "אני בודק", "t0": 0.0, "t1": 1.0, "final": True},
            {"speaker": "agent", "text": "שלום לך", "t0": 5.0, "t1": 6.0, "final": True},
        ],
    )


def test_backfill_decodes_only_needed_channels_and_keeps_newer_edits(tmp_path: Path, monkeypatch):
    _unscored_call(tmp_path, monkeypatch, "call-edit")
    decoded = []

    def decode(path: Path):
        decoded.append(path.stem)
        edited = load_segments("call-edit")
        edited[1]["text"] = "טקסט שנערך בינתיים"
        edited[1]["source"] = "correction"
        save_segments("call-edit", edited)
        return [{"text": "אני", "t0": 0.1, "t1": 0.4, "probability": 0.7}]

    scored = ensure_sentence_scores(
        "call-edit", decode_fn=decode, score_fn=_loose_score, use_model=False
    )
    assert decoded == ["agent"]
    assert scored[1]["text"] == "טקסט שנערך בינתיים"
    saved = load_segments("call-edit")
    assert saved[1]["text"] == "טקסט שנערך בינתיים"
    assert saved[0]["asr_confidence"] == 0.7


def test_background_scores_run_once_per_call(tmp_path: Path, monkeypatch):
    import threading
    import time

    from server import sentence_scores

    _unscored_call(tmp_path, monkeypatch, "call-bg")
    release = threading.Event()
    runs = []

    def fake(call_id):
        runs.append(call_id)
        release.wait(5)
        return ensure_sentence_scores(
            call_id, decode_fn=lambda _p: [], score_fn=_loose_score, use_model=False
        )

    monkeypatch.setattr(sentence_scores, "ensure_sentence_scores", fake)
    segments = load_segments("call-bg")
    assert sentence_scores.schedule_sentence_scores("call-bg", segments) is True
    assert sentence_scores.schedule_sentence_scores("call-bg", segments) is True
    release.set()
    deadline = time.time() + 10
    while sentence_scores.sentence_scores_pending("call-bg") and time.time() < deadline:
        time.sleep(0.02)
    assert runs == ["call-bg"]
    assert sentence_scores.schedule_sentence_scores("call-bg", load_segments("call-bg")) is False
