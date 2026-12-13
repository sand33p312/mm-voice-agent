from saccade.endpoint import PhraseChunker, commit_delay_ms, completeness, is_filler, speakable


def test_completeness():
    assert completeness("What colour is my shirt?") == "complete"
    assert completeness("Read the note for me.") == "complete"
    assert completeness("Can you see my phone, and") == "incomplete"
    assert completeness("Can you see my phone,") == "incomplete"
    assert completeness("so um") == "incomplete"
    assert completeness("Can you see my phone and.") == "incomplete"     # Whisper's full stop is not trusted here
    assert completeness("what is the") == "incomplete"
    assert completeness("hello there") == "neutral"
    assert commit_delay_ms("What is this?") < commit_delay_ms("hello there") < commit_delay_ms("and the")


def test_filler():
    assert is_filler("Um.") and is_filler("hmm, uh") and is_filler("")
    assert not is_filler("Okay.") and not is_filler("What is that?")


def stream(chunker, text, step=3):
    out = []
    for i in range(0, len(text), step):
        out += chunker.feed(text[i:i + step])
    return out + chunker.flush()


def test_chunker_first_phrase_is_short_then_sentences():
    text = "It's a green mug, sitting next to a red ball. The note on the wall says call mom. Anything else?"
    phrases = stream(PhraseChunker(), text)
    assert phrases[0] == "It's a green mug,"
    assert phrases[1] == "sitting next to a red ball."
    assert phrases[-1] == "Anything else?"
    assert " ".join(phrases) == text


def test_chunker_no_punctuation_cuts_at_six_words():
    phrases = stream(PhraseChunker(), "you are holding up three fingers on your right hand")
    assert phrases[0] == "you are holding up three fingers"


def test_chunker_strips_markdown():
    assert speakable("**Green** mug 😀") == "Green mug "
    assert stream(PhraseChunker(), "**Yes**, it is.") == ["Yes, it is."]


def test_whisper_repetition_hallucination_is_dropped():
    from saccade.asr import clean_transcript
    assert clean_transcript("He" + "he" * 200) == ""
    assert clean_transcript("no no no no no no no no no no no no") == ""
    assert clean_transcript("What does the yellow sticky note say?") == "What does the yellow sticky note say?"
    assert clean_transcript("Is there a red ball on the desk, and is it next to the mug?") != ""
