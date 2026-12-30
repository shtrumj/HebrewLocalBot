from __future__ import annotations

from pathlib import Path

from server.asr_enhance import (
    _apply_latin_brand_aliases,
    attach_dialogue_marks,
    build_initial_prompt,
    dialogue_reply_hint,
    enhance_transcript,
    choose_contextual_neighbor,
    confusable_substitution,
    drop_noise_hallucinations,
    filter_whisper_segments,
    harvest_call_name_phrases,
    is_repetition_hallucination,
    lexicon_correct,
    mark_loose_context,
    maybe_swap_leg_labels,
    rank_context_suggestions,
    retroactive_name_repair,
    sentence_consistency,
    strip_leading_background,
    suggestion_keeps_heard,
)
from server.voice_catalog import (
    catalog_dir,
    finalize_call_audio,
    save_segments,
    write_wav_pcm16,
)


def test_build_initial_prompt_includes_terms():
    prompt = build_initial_prompt(
        language="he",
        customer_name="יונתן שטרום",
        known_terms=["פרוט", "801"],
        previous_text="שלום מה נשמע",
    )
    assert "יונתן" in prompt
    assert "פרוט" in prompt
    assert len(prompt) <= 180


def test_prompt_does_not_become_an_ivr_script():
    from server.asr_enhance import domain_lexicon

    prompt = build_initial_prompt(language="he", known_terms=domain_lexicon())
    assert "נא להשאיר שם" not in prompt
    assert "הינכם מועברים" not in prompt
    assert len(prompt) <= 180


def test_desk_opener_prompt_leads_with_trott_greeting():
    prompt = build_initial_prompt(language="he", desk_opener=True)
    assert prompt.startswith("טרוט שלום")
    assert len(prompt) <= 180
    known = build_initial_prompt(
        language="he",
        desk_opener=True,
        customer_name="טלי לוי",
        company="סגם",
    )
    assert known.startswith("טרוט שלום. סגם. טלי לוי.")
    assert len(known) <= 180


def test_known_company_repairs_opener():
    from server.asr_enhance import repair_known_intro

    fixed = repair_known_intro(
        "תורת שלום.",
        name="טלי לוי",
        company="סגם",
    )
    assert fixed == "טרוט שלום."
    fixed = repair_known_intro(
        "טלי לוי מצדד, מה נשמע? יאללה. טלי מפגע, מי זו?",
        name="טלי לוי",
        company="סגם",
    )
    assert "טלי לוי מסגם" in fixed
    assert "טלי מסגם" in fixed
    assert "מצדד" not in fixed
    assert "מפגע" not in fixed
    assert "מה נשמע" in fixed
    untouched = repair_known_intro(
        "טלי לוי מה נשמע? המחשב ננעל.",
        name="טלי לוי",
        company="סגם",
    )
    assert "מה נשמע" in untouched
    assert "מסגם" not in untouched


def test_lexicon_correct_phone_and_name():
    fixed = lexicon_correct(
        "הלקוח בטלפון 052-1234567",
        lexicon=["יונתן שטרום", "0521234567"],
    )
    assert "0521234567" in fixed


def test_lexicon_correct_latin_near_miss():
    fixed = lexicon_correct("שלום AnyDeskk מה נשמע", lexicon=["AnyDesk"])
    assert "AnyDesk " in fixed
    assert "AnyDeskk" not in fixed


def test_lexicon_does_not_strip_prefix_down_to_shorter_word():
    fixed = lexicon_correct("אז תשלחי לי שיהיה לך", lexicon=["היה", "לך"])
    assert "שיהיה" in fixed
    assert "היה" not in fixed.replace("שיהיה", "")


def test_lexicon_keeps_a_heard_consonant():
    fixed = lexicon_correct(
        "אין לו איך להגיד לי במייל. אני אשלם לכם מה שצריך",
        lexicon=["להגיע", "להגיב", "מה נשמע", "מה נשמע שצריך", "לא מצליחה להגיע"],
    )
    assert "להגיד" in fixed
    assert "להגיע" not in fixed
    assert "להגיב" not in fixed
    assert "אשלם" in fixed
    assert "מה נשמע" not in fixed


def test_lexicon_correct_name_near_miss():
    fixed = lexicon_correct(
        "יונתן שטרון, ליאוניד, תחזרו עליי",
        lexicon=["יונתן שטרום", "שטרום", "יונתן", "לאוניד"],
    )
    assert fixed == "יונתן שטרום, לאוניד, תחזרו עליי"


def test_lexicon_leaves_ordinary_words_alone():
    text = "רגע, בוקר טוב. זה לא קרה עכשיו, אני אשמח לדבר על זה עוד עשר דקות."
    lexicon = ["ברגע", "טובה ולר", "טובה", "במקרה", "ועכשיו", "אני אכתב", "בעשר", "בעוד", "דבר"]
    assert lexicon_correct(text, lexicon=lexicon) == text


def test_late_farewell_is_not_the_desk_greeting():
    from server.asr_enhance import repair_known_intro

    assert enhance_transcript("תודה שלום.", lexicon=[], opening=False) == "תודה שלום."
    assert repair_known_intro("תודה שלום.", opening=False) == "תודה שלום."
    assert enhance_transcript("דוד, בוקר טוב", lexicon=[]) == "דוד, בוקר טוב"
    assert enhance_transcript("ביי ביי", lexicon=[]) == "ביי ביי"


def test_enhance_transcript_noop_without_bert():
    text = "שלום מה נשמע"
    assert enhance_transcript(text, use_bert=False) == text


def test_trot_shalom_greeting_repair():
    fixed = enhance_transcript("תודה שלום. שלום, מה נשמע?", use_bert=False)
    assert "טרוט שלום" in fixed
    assert "תודה שלום" not in fixed


def test_neena_li_hamachshev_is_locked_computer():
    fixed = enhance_transcript(
        "היי שמעון. נענה לי המחשב. רגע. וזה נענה לי המחשב.",
        use_bert=False,
    )
    assert "ננעל לי המחשב" in fixed
    assert "נענה לי המחשב" not in fixed
    assert "רגע" in fixed
    assert "נתקע" not in fixed


def test_tiru_et_shalom_is_trott_greeting():
    # Common Whisper garble on desk-extension openers.
    from server.asr_enhance import is_desk_opener_call, repair_desk_greeting

    fixed = enhance_transcript("תראו את שלום", use_bert=False)
    assert fixed == "טרוט שלום"
    fixed2 = enhance_transcript("תראה את שלום, מה נשמע?", use_bert=False)
    assert fixed2.startswith("טרוט שלום")
    assert repair_desk_greeting("תראו את שלום — תראו שלום") == "טרוט שלום"
    assert repair_desk_greeting("תורד שלום") == "טרוט שלום"
    assert repair_desk_greeting("תורות הרבה שלום. היי, מה נשמע?") == (
        "טרוט שלום. היי, מה נשמע?"
    )
    assert repair_desk_greeting("תורות שלום, את אושר.") == "טרוט שלום, את אושר."
    assert repair_desk_greeting("תודה הרבה שלום.") == "טרוט שלום."
    assert repair_desk_greeting("תודה הרבה. שלום.") == "טרוט שלום."
    assert repair_desk_greeting("תודה רבה שלום.") == "טרוט שלום."
    assert repair_desk_greeting("תודה רבה. שלום.") == "טרוט שלום."
    assert repair_desk_greeting("תודה הרבה") == "תודה הרבה"
    assert repair_desk_greeting("תודה רבה") == "תודה רבה"
    assert enhance_transcript("תורד שלום, מה נשמע?", use_bert=False).startswith(
        "טרוט שלום"
    )
    # Outside caller answered on desk SIP/209 still counts as desk opener.
    assert is_desk_opener_call(
        channel="SIP/209-00003904",
        caller="0559461215",
        connected_line="0559461215",
    )


def test_ma_nishma_not_ma_shalom():
    fixed = enhance_transcript(
        "טרוט שלום, טרוט שלום, מה שלום שרון? כן, תחזרו אליי",
        use_bert=False,
    )
    assert "מה נשמע שרון" in fixed
    assert "מה שלום שרון" not in fixed
    # Do not rewrite valid "מה שלומך"
    keep = enhance_transcript("מה שלומך היום?", use_bert=False)
    assert "מה שלומך" in keep


def test_choose_spoken_span_keeps_a_confident_word_and_replaces_a_non_word():
    from server.asr_enhance import choose_spoken_span

    def real(word: str) -> bool:
        return word.strip("?.!,") != "זייץ"

    kept = choose_spoken_span(
        [{"text": "איפה", "probability": 0.9}],
        [[{"text": "אצל", "probability": 0.4}]],
        real_word=real,
    )
    assert kept[0]["text"] == "איפה"

    replaced = choose_spoken_span(
        [{"text": "זייץ", "probability": 0.8}],
        [
            [{"text": "יצא", "probability": 0.45}],
            [{"text": "זה", "probability": 0.82}, {"text": "יהיה", "probability": 0.8}],
        ],
        real_word=real,
    )
    assert [word["text"] for word in replaced] == ["זה", "יהיה"]


def test_ziyetz_is_not_a_whole_hebrew_word():
    from server.asr_enhance import is_whole_hebrew_word

    assert is_whole_hebrew_word("זייץ") is False
    assert is_whole_hebrew_word("יהיה") is True
    assert is_whole_hebrew_word("איפה") is True


def test_context_neighbor_only_confusable_weak_fit():
    assert confusable_substitution("אלו", "הלו")
    assert not confusable_substitution("אלו", "אוו")
    assert not confusable_substitution("אלו", "אושר")
    assert not confusable_substitution("אז", "אל")
    # Greeting: הלו is the confusable neighbor. אוו scores higher but ל/ו is
    # not an ASR confusion, so it cannot replace the recognized word.
    greeting = {"אלו": 2.5, "הלו": 6.1, "אוו": 7.9, "עלו": 3.0}
    assert choose_contextual_neighbor("אלו", greeting) == "הלו"
    # The recognized word already fits, even if another word scores higher.
    assert choose_contextual_neighbor("אז", {"אז": 9.8, "אל": 14.6}) == "אז"
    assert choose_contextual_neighbor("אלו", {"אלו": 5.0, "הלו": 8.0}) == "אלו"
    # A small edge is not enough to rewrite a weak word.
    assert choose_contextual_neighbor("אלו", {"אלו": 1.0, "הלו": 2.0}) == "אלו"


def test_filter_drops_leading_non_hebrew():
    kept = filter_whisper_segments(
        [
            {"text": "Unterschied", "no_speech_prob": 0.1, "avg_logprob": -0.2},
            {"text": "הלו", "no_speech_prob": 0.1, "avg_logprob": -0.2},
        ]
    )
    assert [s["text"] for s in kept] == ["הלו"]


def test_strip_leading_background_before_hello():
    raw = "בברק מעבר בין... הלו. בוקר טוב. משה?"
    assert strip_leading_background(raw).startswith("הלו")
    fixed = enhance_transcript(raw, use_bert=False)
    assert "בברק" not in fixed
    assert "הלו" in fixed


def test_elizabeth_and_enginirike_repair():
    fixed = enhance_transcript(
        "אני בחברת אינג. כן. איפה אליזבד הזה?",
        use_bert=False,
        lexicon=["אליזבת", "Enginirike", "אינג'ינירייק"],
    )
    assert "אליזבת" in fixed
    assert "אליזבד" not in fixed
    assert "אינג'ינירייק" in fixed or "Enginirike" in fixed


def test_maybe_swap_leg_labels_detects_reversed_files():
    agent_file = "יש לי תקלה במחשב, המייל שלי לא עובד, אני בחברת אינג"
    caller_file = "אוקיי, שלום בעיה ואנו פותחת לך קריאה. בשמחה. יאללה ביי"
    assert maybe_swap_leg_labels(agent_file, caller_file) is True
    assert maybe_swap_leg_labels(caller_file, agent_file) is False


def test_ivr_garble_memuchshav_and_natkhem():
    raw = (
        "הינכם מועברים לשירות ממוכשב. נא להשאיר שם, שם חברה ומספר טלפון, "
        "ואנו נחזור אליכם. נתכם בהקדם."
    )
    fixed = enhance_transcript(raw, use_bert=False)
    assert "ממוחשב" in fixed
    assert "ממוכשב" not in fixed
    assert "נתכם" not in fixed
    assert "נחזור אליכם בהקדם" in fixed


def test_enhance_saved_bad_call_string():
    raw = "הינכם מועברים לשירות ממוכשב. נא להשאיר שם, שם חברה ומספר טלפון, ואנו נחזור אליכם. נתכם בהקדם."
    fixed = enhance_transcript(raw, use_bert=False)
    assert fixed.count("ממוחשב") >= 1
    assert "בהקדם" in fixed


def test_voice_catalog_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("server.voice_catalog.CATALOG_ROOT", tmp_path / "catalog")
    call_id = "call-1"
    # 0.1s of silence @16k
    pcm = b"\x00\x00" * 1600
    base = catalog_dir(call_id)
    (base / "mixed.pcm").write_bytes(pcm)
    (base / "caller.pcm").write_bytes(pcm)
    audio = finalize_call_audio(call_id)
    assert "mixed" in audio
    assert (tmp_path / "catalog" / call_id / "mixed.wav").exists()
    save_segments(call_id, [{"speaker": "caller", "text": "שלום", "t0": 0, "t1": 1}])
    write_wav_pcm16(base / "agent.wav", pcm)


def test_loose_marks_skip_lexicon_and_keep_text():
    segments = [
        {
            "speaker": "agent",
            "text": "יש בעיה בחשבונית של החודש.",
            "t0": 0.0,
            "t1": 2.0,
        },
        {
            "speaker": "caller",
            "text": "החור פתוח לגמרי. (צחוק) היי אופק. זה אצל סרגי. תגיד לסרגיי.",
            "t0": 2.0,
            "t1": 4.0,
        },
    ]

    def quotes(_transcript: str):
        return ["החור", "חשבונית", "(צחוק)", "202", "אופק", "של", "סרגי", "לסרגיי"]

    marked = mark_loose_context(
        segments, lexicon=["חשבונית"], quote_fn=quotes
    )
    assert marked[0]["text"] == segments[0]["text"]
    assert marked[1]["text"] == segments[1]["text"]
    assert "loose" not in marked[0]
    assert marked[1]["loose"] == [{"text": "החור", "level": "call"}]


def test_loose_bert_fallback_marks_weak_word_not_lexicon():
    segments = [
        {
            "speaker": "caller",
            "text": "החור בתמיכה היום",
            "t0": 0.0,
            "t1": 1.5,
        }
    ]

    def score(word: str, _context: str) -> dict:
        if word == "החור":
            return {"heard": -2.0, "best_other": 6.0}
        return {"heard": 5.0, "best_other": 5.2}

    marked = mark_loose_context(
        segments,
        lexicon=["תמיכה"],
        quote_fn=lambda _transcript: None,
        score_fn=score,
    )
    assert marked[0]["text"] == "החור בתמיכה היום"
    assert marked[0]["loose"] == [{"text": "החור", "level": "word"}]


def test_context_marks_word_and_call_with_alternatives():
    segments = [
        {
            "speaker": "caller",
            "text": "החור פתוח לגמרי.",
            "t0": 0.0,
            "t1": 1.5,
        }
    ]

    def score(word: str, _context: str) -> dict:
        if word == "החור":
            return {"heard": -2.0, "best_other": 6.0, "alt": "הכל"}
        return {"heard": 6.0, "best_other": 6.0}

    def quotes(_transcript: str):
        return [{"text": "החור פתוח", "alt": "הכל פתוח"}]

    marked = mark_loose_context(
        segments, lexicon=["תמיכה"], quote_fn=quotes, score_fn=score
    )
    assert marked[0]["text"] == "החור פתוח לגמרי."
    found = {item["text"]: item for item in marked[0]["loose"]}
    assert found["החור"]["alt"] == "הכל"
    assert found["החור"]["level"] == "word"
    assert found["החור פתוח"]["alt"] == "הכל פתוח"
    assert found["החור פתוח"]["level"] == "call"


def test_context_suggestion_keeps_heard_consonants():
    assert suggestion_keeps_heard("החור", "הכל")
    assert suggestion_keeps_heard("הרכב שלום", "הרכב שלו")
    assert not suggestion_keeps_heard("תקדושים", "פקקים")
    assert not suggestion_keeps_heard("כמו תקדושים", "פקקים")
    ranked = rank_context_suggestions(
        "כמו תקדושים",
        ["פקקים", "כמו תקדישים", "תדירות", "בשעות", "תקדושים."],
        sentence="כי התדירות שלהם בשעות האלה לא רלוונטית. כמו תקדושים.",
        turn="כן, אני על האוטובוס, אבל זה לא הקווים המהירים של שפיים.",
        call="אוטובוס שפיים תדירות",
    )
    assert "פקקים" not in ranked
    assert "תדירות" not in ranked
    assert "בשעות" not in ranked
    assert "תקדושים" not in ranked
    assert ranked[0] == "כמו תקדישים"


def test_loose_long_word_and_particle_phrase_are_marked():
    segments = [
        {
            "speaker": "caller",
            "text": "כי התדירות שלהם בשעות האלה לא רלוונטית. כמו תקדושים.",
            "t0": 44.8,
            "t1": 49.2,
        }
    ]

    def score(word: str, _context: str) -> dict:
        if word == "תקדושים":
            return {"heard": -2.0, "best_other": 6.0}
        return {"heard": 5.0, "best_other": 5.2}

    marked = mark_loose_context(
        segments,
        lexicon=["תדירות"],
        quote_fn=lambda _transcript: [],
        score_fn=score,
    )
    assert marked[0]["text"] == segments[0]["text"]
    texts = [item["text"] for item in marked[0]["loose"]]
    assert "תקדושים" in texts
    assert "כמו תקדושים" in texts
    phrase = next(item for item in marked[0]["loose"] if item["text"] == "כמו תקדושים")
    assert "פקקים" not in (phrase.get("alts") or [])
    assert phrase.get("alt") != "פקקים"


def test_call_topic_guess_is_not_a_suggestion():
    segments = [
        {
            "speaker": "agent",
            "text": "אה, למה?",
            "t0": 42.1,
            "t1": 42.7,
        },
        {
            "speaker": "caller",
            "text": "כי התדירות שלהם בשעות האלה לא רלוונטית. כמו תקדושים.",
            "t0": 44.8,
            "t1": 49.2,
        },
        {
            "speaker": "agent",
            "text": "זה רק בבוקר בהרבה כאילו?",
            "t0": 48.2,
            "t1": 51.0,
        },
    ]

    def quotes(_transcript: str):
        return [{"text": "כמו תקדושים", "alt": "פקקים"}]

    def score(word: str, _context: str) -> dict:
        if word in {"תקדושים", "כמו"}:
            return {"heard": -2.0, "best_other": 6.0}
        return {"heard": 6.0, "best_other": 6.0}

    marked = mark_loose_context(
        segments,
        lexicon=["אוטובוס"],
        quote_fn=quotes,
        score_fn=score,
    )
    assert marked[1]["text"] == segments[1]["text"]
    found = {item["text"]: item for item in marked[1]["loose"]}
    assert "כמו תקדושים" in found
    assert found["כמו תקדושים"].get("alt") in {"", None}
    assert "פקקים" not in (found["כמו תקדושים"].get("alts") or [])


def test_relisten_candidate_can_be_suggested_when_it_keeps_the_heard_span():
    segments = [
        {
            "speaker": "caller",
            "text": "כמו תקדושים.",
            "t0": 47.0,
            "t1": 49.0,
        }
    ]

    marked = mark_loose_context(
        segments,
        lexicon=[],
        quote_fn=lambda _transcript: [{"text": "כמו תקדושים", "alt": ""}],
        score_fn=lambda word, _context: (
            {"heard": -2.0, "best_other": 6.0}
            if word in {"תקדושים", "כמו"}
            else {"heard": 6.0, "best_other": 6.0}
        ),
        relisten_fn=lambda _seg, _quote: ["כמו תקדישים"],
    )
    found = next(item for item in marked[0]["loose"] if item["text"] == "כמו תקדושים")
    assert marked[0]["text"] == "כמו תקדושים."
    assert found["alt"] == "כמו תקדישים"
    assert found["alts"][0] == "כמו תקדישים"


def test_is_repetition_hallucination_golden_loop():
    loop = (
        "האחרונה, חברה גולדן, הכנסת הנדבר בוועדה, חברה הכנסת גולדן, "
        "הנדבר בוועדה, חברה גולדן, הכנסת הנדבר בוועדה, חברה גולדן, הכנסת "
        "הנדבר בוועדה, חברה גולדן, הכנסת הנדבר בוועדה, חברה גולדן, הכנסת "
        "הנדבר בוועדה, חברה גולדן, הכנסת הנדבר בוועדה, חברה גולדי הכנסת"
    )
    assert is_repetition_hallucination(loop) is True
    bleed = "בוועדה, גולדן, הכנסת הנדבר בוועדה, גולדן, הכנסת חברה"
    assert is_repetition_hallucination(bleed) is True
    normal = "שלום, אני מחוברת לAnyDesk אבל החיבור לא יציב, אפשר לעזור?"
    assert is_repetition_hallucination(normal) is False
    assert enhance_transcript(loop) == ""
    assert "AnyDesk" in enhance_transcript(normal) or "יציב" in enhance_transcript(normal)
    thanks = "תודה הרבה."
    assert is_repetition_hallucination(thanks) is False


def test_drop_noise_hallucinations_removes_loop_keeps_dialogue():
    loop = (
        "חברה גולדן, הכנסת הנדבר בוועדה, חברה גולדן, הכנסת הנדבר בוועדה, "
        "חברה גולדן, הכנסת הנדבר בוועדה, חברה גולדן, הכנסת הנדבר בוועדה"
    )
    segments = [
        {
            "speaker": "agent",
            "text": "שלום וברכה, במה אפשר לעזור?",
            "t0": 0.2,
            "t1": 1.5,
        },
        {
            "speaker": "agent",
            "text": loop,
            "t0": 521.4,
            "t1": 538.9,
        },
        {
            "speaker": "caller",
            "text": "כן, החיבור לא יציב כבר כמה ימים.",
            "t0": 540.0,
            "t1": 543.0,
        },
    ]
    kept = drop_noise_hallucinations(segments)
    assert len(kept) == 2
    assert all("גולדן" not in (s.get("text") or "") for s in kept)
    assert kept[0]["text"].startswith("שלום")
    assert "יציב" in kept[1]["text"]


def test_retroactive_name_repair_microsofts_to_complot():
    segments = [
        {
            "speaker": "caller",
            "text": "מה היה מיקרוסופס?",
            "t0": 1.6,
            "t1": 2.4,
        },
        {
            "speaker": "agent",
            "text": "מאיה, אולי, מאיה מקומפלוט. להגיע הזמן.",
            "t0": 3.4,
            "t1": 5.7,
        },
        {
            "speaker": "caller",
            "text": "שלום.",
            "t0": 8.0,
            "t1": 8.5,
        },
    ]
    assert "מאיה מקומפלוט" in harvest_call_name_phrases(segments)
    fixed = retroactive_name_repair(segments)
    assert fixed[0]["text"] == "מאיה מקומפלוט?"
    assert fixed[1]["text"] == segments[1]["text"]
    assert fixed[2]["text"] == "שלום."


def test_retroactive_name_repair_keeps_unrelated_price_question():
    segments = [
        {
            "speaker": "caller",
            "text": "מה היה המחיר?",
            "t0": 1.0,
            "t1": 2.0,
        },
        {
            "speaker": "agent",
            "text": "מאיה, אולי, מאיה מקומפלוט.",
            "t0": 3.0,
            "t1": 4.0,
        },
    ]
    fixed = retroactive_name_repair(segments)
    assert fixed[0]["text"] == "מה היה המחיר?"


def test_person_name_near_miss_tzvil_to_tzvi():
    from server.asr_enhance import (
        harvest_person_full_names,
        mark_loose_context,
        person_name_consistency_marks,
        retroactive_name_repair,
    )

    segments = [
        {
            "speaker": "caller",
            "text": "אמרו לי שיש לכם בעיה, צביל רענן לא זוכרת את השם.",
            "t0": 0.0,
            "t1": 8.0,
        },
        {
            "speaker": "agent",
            "text": "השם המשתמש זה צבי רענן או רענן צבי, או רק צבי, או רק רענן.",
            "t0": 9.0,
            "t1": 16.0,
        },
        {
            "speaker": "agent",
            "text": "צבי בעברית לרשום צבי. צבי רענן כאילו.",
            "t0": 168.0,
            "t1": 175.0,
        },
    ]
    assert "צבי רענן" in harvest_person_full_names(segments)
    marks = person_name_consistency_marks(segments)
    assert any(m["text"] == "צביל רענן" and m["alt"] == "צבי רענן" for m in marks)
    fixed = retroactive_name_repair(segments)
    assert "צביל רענן" not in fixed[0]["text"]
    assert "צבי רענן" in fixed[0]["text"]
    marked = mark_loose_context(
        segments,
        language="he",
        lexicon=[],
        quote_fn=lambda _transcript: [],
        score_fn=lambda _core, _ctx: {},
    )
    loose0 = marked[0].get("loose") or []
    assert any(
        item.get("text") == "צביל רענן" and item.get("alt") == "צבי רענן"
        for item in loose0
    )


def test_drop_noise_hallucinations_low_energy(tmp_path: Path):
    import array
    import math
    import wave

    rate = 16000
    # Loud speech-like noise for "real" turns, near-silence for hallucination window.
    speech = array.array("h", [int(8000 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(rate * 3)])
    quiet = array.array("h", [40] * (rate * 3))
    wav = tmp_path / "agent.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(speech.tobytes() + quiet.tobytes())

    segments = [
        {
            "speaker": "agent",
            "text": "בוקר טוב מה נשמע אצלך היום בעבודה",
            "t0": 0.0,
            "t1": 2.5,
        },
        {
            "speaker": "agent",
            # Not a text loop — should still drop on low energy.
            "text": "רק רגע אני בודקת משהו במערכת התמיכה עכשיו",
            "t0": 3.2,
            "t1": 5.5,
        },
    ]
    kept = drop_noise_hallucinations(
        segments, audio_by_speaker={"agent": wav}, sample_rate=rate
    )
    assert len(kept) == 1
    assert kept[0]["t0"] == 0.0


def test_drop_noise_keeps_speech_heard_on_the_other_leg(tmp_path: Path):
    import array
    import math
    import wave

    rate = 16000
    speech = array.array(
        "h",
        [int(8000 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(rate * 3)],
    )
    quiet = array.array("h", [40] * (rate * 3))
    agent = tmp_path / "agent.wav"
    caller = tmp_path / "caller.wav"
    mixed = tmp_path / "mixed.wav"
    for path, frames in (
        (agent, quiet.tobytes()),
        (caller, speech.tobytes()),
        (mixed, speech.tobytes()),
    ):
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(frames)

    segments = [
        {
            "speaker": "agent",
            "text": "ועכשיו את הכל הוא פותח לי ככה גם תמונות",
            "t0": 0.2,
            "t1": 2.6,
        }
    ]
    kept = drop_noise_hallucinations(
        segments,
        audio_by_speaker={"agent": agent, "caller": caller, "mixed": mixed},
        sample_rate=rate,
    )
    assert len(kept) == 1
    assert kept[0]["speaker"] == "caller"
    assert "פותח" in kept[0]["text"]


def test_anydesk_hebrew_alias_when_in_lexicon():
    heard = (
        "כן, העניין שהחיבור בין הידך קורס, אני יכולה להתחיל את ההורדות"
    )
    # Gate: aliases only fire when the Latin brand is among the terms.
    assert "בין הידך" in _apply_latin_brand_aliases(heard, ["תמיכה"])
    assert "AnyDesk" in _apply_latin_brand_aliases(heard, ["AnyDesk"])

    fixed = lexicon_correct(heard, lexicon=["AnyDesk", "תמיכה"])
    assert "AnyDesk" in fixed
    assert "בין הידך" not in fixed
    assert "קורס" in fixed  # keep the following word ("crashes")

    assert "AnyDesk" in enhance_transcript(
        "אנידסק לא עובד", lexicon=["AnyDesk"]
    )

    cousins = "פעם האחרונה חיברו אותי בני דוד, הבעיה שהחיבור לא יציב"
    fixed_cousins = lexicon_correct(cousins, lexicon=["AnyDesk"])
    assert "בAnyDesk" in fixed_cousins or "AnyDesk" in fixed_cousins
    assert "בני דוד" not in fixed_cousins


def test_confirm_request_marks_near_miss_reply():
    segments = [
        {"speaker": "agent", "text": "תאשרי אותי בבקשה.", "t0": 18.2, "t1": 19.3},
        {"speaker": "caller", "text": "נשארתי.", "t0": 20.4, "t1": 20.9},
    ]
    hint = dialogue_reply_hint(segments, 1)
    assert hint == {"heard": "נשארתי", "expected": "אישרתי", "matched": False}
    marked = attach_dialogue_marks(segments)
    assert marked[1]["text"] == "נשארתי."
    assert marked[1]["loose"][0]["alt"] == "אישרתי"
    weak = sentence_consistency(
        "נשארתי.",
        context_segments=segments,
        segment_index=1,
        score_fn=lambda _word, _context: {"heard": 4.0, "best_other": 4.1},
        use_model=False,
    )
    fixed = sentence_consistency(
        "אישרתי.",
        context_segments=[{**segments[0]}, {**segments[1], "text": "אישרתי."}],
        segment_index=1,
        score_fn=lambda _word, _context: {"heard": 4.0, "best_other": 4.1},
        use_model=False,
    )
    assert weak < 0.5
    assert fixed > weak
    assert fixed >= 0.9


def test_stayed_without_confirm_request_is_not_a_dialogue_mark():
    segments = [
        {"speaker": "caller", "text": "נשארתי במשרד עד מאוחר.", "t0": 4.0, "t1": 6.0},
        {"speaker": "agent", "text": "נשארתי.", "t0": 6.4, "t1": 6.8},
    ]
    assert dialogue_reply_hint(segments, 1) is None
    marked = attach_dialogue_marks(segments)
    assert "loose" not in marked[1]
