from server.voice_catalog import split_long_segment, split_long_segments


LONG = (
    "אושר מיכל, יצאתי לקחת את הכלב הביתה ואני חוזרת, יש לי פגישה בשלוש, "
    "אני הודעתי לבחור שאני אאחר בכמה דקות. שאני אגיע בשלוש וכמה דקות, "
    "אבל הוא וכנראה יגיע בזמן. קוראים לו אלון, הוא איש לראות איש מוויז'ואל, "
    "מכירות אני כבר איתן לך, השנייה, אני איתן לך את המספר לרכב שלום, "
    "אמרתי לו שנכניס שנכניס אותו. ועכשיו, אני יודעת שיש הרבה אנשים חני, "
    "אבל הוא בא לחצי שעה פגישה, אז שצריך לאפשר לו. לאפשר נגיד משלוש עד ארבע, "
    "הוא יוצא רק לפני זה פגישה. קוראים לו און."
)


def test_short_segment_stays_one_piece():
    seg = {"speaker": "agent", "text": "טרוט שלום.", "t0": 0.8, "t1": 1.7, "final": True}
    assert split_long_segment(seg) == [seg]


def test_long_segment_splits_and_keeps_the_words():
    seg = {
        "speaker": "caller",
        "text": LONG,
        "t0": 2.74,
        "t1": 34.74,
        "final": True,
        "loose": [{"text": "מכירות", "alt": "מקרית"}],
    }
    pieces = split_long_segment(seg)
    assert len(pieces) > 1
    assert " ".join(piece["text"] for piece in pieces) == LONG
    assert pieces[0]["t0"] == 2.74
    assert pieces[-1]["t1"] == 34.74
    for prev, nxt in zip(pieces, pieces[1:]):
        assert prev["t1"] == nxt["t0"]
        assert prev["t1"] > prev["t0"]
        assert nxt["speaker"] == "caller"
    marked = [piece for piece in pieces if piece.get("loose")]
    assert len(marked) == 1
    assert "מכירות" in marked[0]["text"]
    assert split_long_segments(pieces) == pieces


def test_split_recomputes_asr_confidence_per_piece():
    text = LONG
    words = []
    cursor = 2.74
    for token in text.split():
        words.append(
            {
                "text": token,
                "probability": 0.2 if "מכירות" in token else 0.95,
                "t0": cursor,
                "t1": cursor + 0.2,
            }
        )
        cursor += 0.25
    pieces = split_long_segment(
        {
            "speaker": "caller",
            "text": text,
            "t0": 2.74,
            "t1": 34.74,
            "final": True,
            "asr_words": words,
            "asr_confidence": 0.2,
        }
    )
    weak = [piece for piece in pieces if "מכירות" in piece["text"]]
    assert weak and weak[0]["asr_confidence"] == 0.2


def test_split_cuts_a_clause_that_is_still_longer_than_the_review_window():
    text = (
        "это не вы но и насколько я помню тогда когда вы приходили когда шарат Я приходил, "
        "да, два дня."
    )
    words = []
    cursor = 12.42
    for token in text.split():
        words.append({"text": token, "t0": cursor, "t1": cursor + 0.7, "probability": 0.9})
        cursor += 0.85
    pieces = split_long_segment(
        {
            "speaker": "agent",
            "text": text,
            "t0": 12.42,
            "t1": cursor,
            "asr_words": words,
        }
    )
    assert len(pieces) > 2
    assert all(
        float(piece["t1"]) - float(piece["t0"]) <= 8.05 or len(piece["text"].split()) < 2
        for piece in pieces
    )
    assert " ".join(piece["text"] for piece in pieces) == text


def test_split_cuts_on_word_times_not_character_share():
    text = "יופי, זה סוג של תוכנה שבודקת לך. בעיקר איות וסגנון של מיילים. ו..."
    words = [
        {"text": "יופי,", "t0": 82.66, "t1": 83.18, "probability": 0.99},
        {"text": "זה", "t0": 83.46, "t1": 83.8, "probability": 0.96},
        {"text": "סוג", "t0": 83.8, "t1": 84.98, "probability": 0.99},
        {"text": "של", "t0": 84.98, "t1": 85.7, "probability": 1.0},
        {"text": "תוכנה", "t0": 85.7, "t1": 87.46, "probability": 0.99},
        {"text": "שבודקת", "t0": 87.46, "t1": 89.28, "probability": 0.96},
        {"text": "לך.", "t0": 89.28, "t1": 89.58, "probability": 0.99},
        {"text": "בעיקר", "t0": 90.0, "t1": 90.6, "probability": 0.83},
        {"text": "איות", "t0": 90.6, "t1": 91.52, "probability": 0.93},
        {"text": "וסגנון", "t0": 91.52, "t1": 92.84, "probability": 0.99},
        {"text": "של", "t0": 92.84, "t1": 93.14, "probability": 1.0},
        {"text": "מיילים.", "t0": 93.14, "t1": 93.84, "probability": 0.93},
        {"text": "ו...", "t0": 93.83, "t1": 94.29, "probability": 0.75},
    ]
    pieces = split_long_segment(
        {
            "speaker": "caller",
            "text": text,
            "t0": 82.66,
            "t1": 94.29,
            "final": True,
            "asr_words": words,
        }
    )
    assert pieces[0]["text"].endswith("לך.")
    assert pieces[0]["t1"] >= 89.58
    assert pieces[1]["t0"] >= 89.58
    assert pieces[1]["text"].startswith("בעיקר")
    later_shel = [word for word in pieces[1]["asr_words"] if word["text"] == "של"]
    assert later_shel and later_shel[0]["t0"] == 92.84


def test_cover_extends_clip_to_its_words_and_leaves_corrections():
    from server.voice_catalog import cover_segment_windows

    repaired = cover_segment_windows(
        [
            {
                "speaker": "caller",
                "text": "חברי אממ.",
                "t0": 125.0,
                "t1": 126.13,
                "source": "retranscribe",
                "asr_words": [
                    {"text": "חברי", "t0": 126.59, "t1": 127.39, "probability": 1.0},
                    {"text": "אממ.", "t0": 126.65, "t1": 127.29, "probability": 0.65},
                ],
            },
            {
                "speaker": "caller",
                "text": "הכנסת, בוא ניקח.",
                "t0": 126.13,
                "t1": 131.04,
                "source": "retranscribe",
                "asr_words": [
                    {"text": "הכנסת,", "t0": 128.0, "t1": 128.4, "probability": 0.9},
                    {"text": "בוא", "t0": 128.4, "t1": 128.7, "probability": 0.9},
                    {"text": "ניקח.", "t0": 128.7, "t1": 129.2, "probability": 0.9},
                ],
            },
            {
                "speaker": "caller",
                "text": "יופי, זה סוג של תוכנה ש",
                "t0": 82.66,
                "t1": 88.47,
                "source": "correction",
                "asr_words": [
                    {"text": "שבודקת", "t0": 87.46, "t1": 89.28, "probability": 0.96},
                    {"text": "לך.", "t0": 89.28, "t1": 89.58, "probability": 0.99},
                ],
            },
        ]
    )
    assert repaired[0]["t0"] == 125.0
    assert repaired[0]["t1"] >= 127.39
    assert repaired[1]["t0"] >= 127.39
    assert repaired[2]["t0"] == 82.66
    assert repaired[2]["t1"] == 88.47
