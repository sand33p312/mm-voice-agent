"""Turn-taking and phrase streaming helpers (pure functions, unit-tested).

commit_delay_ms(transcript)
    How much silence after the TRUE end of speech before the agent's answer may
    start playing. The pipeline starts speculatively after only 64 ms of silence
    (VAD "SpeechPaused"), but its audio is held until this commit point:
      * a finished-looking sentence ("what colour is my shirt?") commits early,
        so the commit never delays the answer (the pipeline needs ~350 ms anyway);
      * an unfinished one ("can you see my phone, and", "so um") waits longer,
        because the user is probably still talking. If they resume, the
        speculative turn is cancelled before anything was played.

PhraseChunker
    Turns the LLM token stream into speakable phrases. The FIRST phrase is cut
    as early as it is natural (3+ words at a comma, or 6 words) so TTS can start
    while the model is still writing; later phrases follow sentence boundaries
    for natural prosody.
"""
from __future__ import annotations

import re

COMPLETE_MS = 250
NEUTRAL_MS = 400
INCOMPLETE_MS = 1000

_TRAILING_INCOMPLETE = {
    "and", "or", "but", "so", "because", "cause", "if", "then", "than", "that", "which", "who", "when", "where",
    "the", "a", "an", "of", "to", "with", "for", "in", "on", "at", "from", "by", "about", "into", "like",
    "is", "are", "was", "were", "am", "be", "my", "your", "his", "her", "their", "our", "this", "these", "those",
    "um", "uh", "erm", "hmm", "mm", "er", "ah", "well", "also", "maybe", "just", "very", "really", "can", "could",
    "would", "should", "will", "do", "does", "did", "what's", "it's", "i'm", "let", "me",
}
# These stay "unfinished" even before a full stop (Whisper adds "." liberally).
_STRONG_INCOMPLETE = {"and", "or", "but", "so", "because", "cause", "if", "the", "a", "an", "of", "to", "with",
                      "for", "from", "um", "uh", "erm", "er", "than", "which", "that"}
_FILLER_ONLY = {"um", "uh", "erm", "hmm", "mm", "er", "ah", "oh", "okay", "ok"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def is_filler(text: str) -> bool:
    """Utterances that are only hesitation sounds do not deserve an answer."""
    w = _words(text)
    return not w or all(x in _FILLER_ONLY for x in w) and "okay" not in w and "ok" not in w


def completeness(text: str) -> str:
    """'complete' | 'incomplete' | 'neutral' from the transcript's ending."""
    t = text.strip()
    if not t:
        return "incomplete"
    if t.endswith(("...", "…", ",", "-", ";")):
        return "incomplete"
    w = _words(t)
    if t.endswith("?") or t.endswith("!"):
        return "complete"
    if w and w[-1] in (_STRONG_INCOMPLETE if t.endswith(".") else _TRAILING_INCOMPLETE):
        return "incomplete"
    if t.endswith("?") or t.endswith("!"):
        return "complete"
    if t.endswith("."):
        return "complete" if len(w) >= 2 else "neutral"
    return "neutral"


def commit_delay_ms(text: str) -> int:
    return {"complete": COMPLETE_MS, "neutral": NEUTRAL_MS, "incomplete": INCOMPLETE_MS}[completeness(text)]


_MD = re.compile(r"[*_#`>\[\]]|\(http\S+\)")


def speakable(text: str) -> str:
    """Strip markdown/emoji that TTS would read out or choke on."""
    text = _MD.sub("", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)
    return re.sub(r"\s+", " ", text)


class PhraseChunker:
    def __init__(self, first_min_words: int = 3, first_max_words: int = 6, max_words: int = 16) -> None:
        self.buf = ""
        self.first = True
        self.first_min, self.first_max, self.max_words = first_min_words, first_max_words, max_words

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while True:
            p = self._cut()
            if p is None:
                break
            out.append(p)
        return out

    def flush(self) -> list[str]:
        rest = speakable(self.buf).strip()
        self.buf = ""
        return [rest] if re.search(r"[A-Za-z0-9]", rest) else []

    def _cut(self) -> str | None:
        text = self.buf
        if self.first:
            # earliest natural break: punctuation after >= first_min words, else first_max words
            for m in re.finditer(r"[,.!?;:](\s|$)", text):
                if len(text[:m.end()].split()) >= self.first_min and m.end() < len(text):
                    return self._take(m.end())
            words = list(re.finditer(r"\S+\s", text))
            if len(words) >= self.first_max:
                return self._take(words[self.first_max - 1].end())
            return None
        m = re.search(r"[.!?](\s)", text)
        if m:
            return self._take(m.end())
        words = list(re.finditer(r"\S+\s", text))
        if len(words) >= self.max_words:
            commas = [c.end() for c in re.finditer(r",\s", text)]
            return self._take(commas[-1] if commas else words[self.max_words - 1].end())
        return None

    def _take(self, end: int) -> str | None:
        phrase, self.buf = speakable(self.buf[:end]).strip(), self.buf[end:]
        self.first = False
        return phrase if re.search(r"[A-Za-z0-9]", phrase) else None
