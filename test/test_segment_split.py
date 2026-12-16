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
