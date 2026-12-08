from server.speaker_names import complete_name, speaker_names


def test_greeting_names_the_other_person():
    segments = [
        {"speaker": "agent", "text": "אהלן סרגיי מה נשמע?"},
        {"speaker": "caller", "text": "אני רוצה להתקשר."},
    ]
    assert speaker_names(segments) == {"caller": "סרגיי"}


def test_clipped_name_grows_into_the_known_full_name():
    segments = [
        {"speaker": "agent", "text": "יאללה סגי, מה נשמע?"},
        {"speaker": "caller", "text": "אני רוצה."},
    ]
    names = speaker_names(segments, known_names=["היי אופק", "אצל סרגי", "תגיד לסרגיי"])
    assert names["caller"] == "סרגיי"
    assert complete_name("סרגי", ["סרגיי"]) == "סרגיי"


def test_question_after_hi_is_not_a_name():
    segments = [
        {"speaker": "caller", "text": "היי, מה קורה? אני בסדר."},
        {"speaker": "agent", "text": "היי אופק."},
    ]
    assert speaker_names(segments) == {"caller": "אופק"}
