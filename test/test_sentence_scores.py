from pathlib import Path

from server.asr_enhance import sentence_consistency
from server.sentence_scores import (
    asr_stats,
    backfill_asr_confidence,
    ensure_sentence_scores,
    remaining_asr_confidence,
    score_draft_sentence,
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
