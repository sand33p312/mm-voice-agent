"""Unit tests: protocol framing, event bus, VAD segmenter state machine."""
import asyncio

import numpy as np
import pytest

from saccade.bus import Bus
from saccade.events import AudioFrame, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted, VADLevel
from saccade.protocol import (KIND_AUDIO_IN, KIND_VIDEO_IN, ProtocolError, decode_in, decode_out, encode_in,
                              encode_out)
from saccade.vad import WINDOW, WINDOW_MS, Segmenter, SegmenterParams


# ---------------------------------------------------------------- protocol
def test_protocol_roundtrip_audio():
    pcm = (np.arange(320) - 160).astype(np.int16).tobytes()
    fr = decode_in(encode_in(KIND_AUDIO_IN, 7, 1234.5, pcm))
    assert (fr.kind, fr.seq, fr.client_ts, fr.payload) == (KIND_AUDIO_IN, 7, 1234.5, pcm)


def test_protocol_rejects_bad_frames():
    with pytest.raises(ProtocolError):
        decode_in(b"\x01\x00")
    with pytest.raises(ProtocolError):
        decode_in(encode_in(9, 0, 0.0, b""))
    with pytest.raises(ProtocolError):
        decode_in(encode_in(KIND_AUDIO_IN, 0, 0.0, b"\x00\x01\x02"))   # odd byte count
    assert decode_in(encode_in(KIND_VIDEO_IN, 1, 0.0, b"\xff\xd8")).kind == KIND_VIDEO_IN


def test_protocol_out():
    flags, seq, turn, sr, pcm = decode_out(encode_out(42, 3, 22050, b"\x01\x02", last=True))
    assert (flags & 1, seq, turn, sr, pcm) == (1, 3, 42, 22050, b"\x01\x02")


# ---------------------------------------------------------------- bus
def test_bus_type_routing_and_drop_policies():
    async def run():
        bus = Bus()
        audio = bus.subscribe(AudioFrame, maxsize=2, policy="drop_newest", name="a")
        levels = bus.subscribe(VADLevel, maxsize=2, policy="drop_oldest", name="l")
        everything = bus.subscribe(maxsize=100, name="all")
        for i in range(3):
            bus.publish(AudioFrame(seq=i, pcm=np.zeros(1, np.int16), audio_ms_end=0, client_ts=0))
            bus.publish(VADLevel(prob=i / 10, rms_db=0, state="x"))
        assert [audio.get_nowait().seq for _ in range(2)] == [0, 1]          # newest dropped
        assert [levels.get_nowait().prob for _ in range(2)] == [0.1, 0.2]    # oldest dropped
        assert audio.dropped == 1 and levels.dropped == 1
        assert everything.queue.qsize() == 6
        audio.close()
        bus.publish(AudioFrame(seq=9, pcm=np.zeros(1, np.int16), audio_ms_end=0, client_ts=0))
        assert audio.get_nowait() is None
    asyncio.run(run())


# ---------------------------------------------------------------- segmenter
CANDIDATE = ("SpeechCandidate", "SpeechCandidateRejected")


def feed(seg, probs, start_ms=0.0, candidates=False):
    """Feed a probability sequence (one per 32 ms window); return [(window_end_ms, event)].
    Barge-in candidate events are left out unless `candidates`."""
    out = []
    t = start_ms
    win = np.zeros(WINDOW, np.int16)
    for p in probs:
        t += WINDOW_MS
        for ev in seg.process(p, win, t):
            if candidates or type(ev).__name__ not in CANDIDATE:
                out.append((t, ev))
    return out


def test_segmenter_basic_utterance():
    seg = Segmenter(SegmenterParams(min_speech_ms=96, pause_ms=96, end_ms=640))
    probs = [0.0] * 5 + [0.9] * 20 + [0.0] * 25
    evs = feed(seg, probs)
    kinds = [type(e).__name__ for _, e in evs]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechEnded"]
    started, paused, ended = (e for _, e in evs)
    assert started.onset_audio_ms == pytest.approx(5 * WINDOW_MS)              # first voiced window, not confirm time
    assert paused.end_audio_ms == pytest.approx(25 * WINDOW_MS)               # TRUE end of speech
    assert paused.silence_ms >= 96 and ended.end_audio_ms == paused.end_audio_ms
    assert len(paused.audio) >= 20 * WINDOW                                    # preroll + speech
    assert seg.state == Segmenter.SILENCE


def test_segmenter_rejects_short_click():
    seg = Segmenter(SegmenterParams(min_speech_ms=96))
    evs = feed(seg, [0.0] * 5 + [0.95, 0.95] + [0.0] * 30)    # 64 ms burst < 96 ms
    assert evs == [] and seg.false_starts == 1


def test_segmenter_hysteresis_keeps_speech_through_dips():
    seg = Segmenter(SegmenterParams(threshold_on=0.5, threshold_off=0.35, pause_ms=96))
    probs = [0.9] * 5 + [0.4, 0.38, 0.6, 0.4] * 5 + [0.9] * 3     # dips stay above threshold_off
    kinds = [type(e).__name__ for _, e in feed(seg, probs)]
    assert kinds == ["SpeechStarted"]


def test_segmenter_pause_then_resume():
    seg = Segmenter(SegmenterParams(pause_ms=96, end_ms=640))
    probs = [0.9] * 10 + [0.0] * 6 + [0.9] * 10 + [0.0] * 30
    kinds = [type(e).__name__ for _, e in feed(seg, probs)]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechResumed", "SpeechPaused", "SpeechEnded"]


def test_segmenter_barge_in_confirms_faster_while_agent_talks():
    """Echo is handled by the echo gate, so barge-in confirmation is quicker (64 ms at p >= 0.7),
    while borderline sounds (beeps score 0.3 to 0.6) still never confirm."""
    seg = Segmenter(SegmenterParams())
    seg.agent_speaking = True
    evs = feed(seg, [0.75] * 4)
    assert [type(e).__name__ for _, e in evs] == ["SpeechStarted"] and evs[0][0] == 64.0
    seg2 = Segmenter(SegmenterParams())
    seg2.agent_speaking = True
    assert feed(seg2, [0.0] * 3 + [0.62, 0.6, 0.65, 0.6] + [0.0] * 10) == []
    seg3 = Segmenter(SegmenterParams())                 # not talking: the stricter 96 ms at 0.8 applies
    assert feed(seg3, [0.75] * 6) == []


def test_segmenter_borderline_sound_never_confirms():
    """Beeps / clicks score 0.3 to 0.6 on Silero; speech scores 0.9+."""
    seg = Segmenter(SegmenterParams())
    assert feed(seg, [0.0] * 3 + [0.55, 0.6, 0.58, 0.57, 0.52, 0.6] + [0.0] * 10) == []


def test_regression_beep_after_question_real_audio():
    """Real clip from the M1 run: a 250 ms beep 600 ms after a question scored
    0.55 to 0.58 and used to be taken as the user resuming (two turns glued)."""
    from pathlib import Path

    import soundfile as sf

    from saccade.vad import SileroVAD, StreamingVAD

    clip, _ = sf.read(Path(__file__).parent / "data" / "question_then_beep_m1.wav", dtype="int16")
    vad = StreamingVAD(SileroVAD(), SegmenterParams())
    kinds = []
    for i in range(0, len(clip) - 319, 320):
        kinds += [type(e).__name__ for e in vad.push(clip[i:i + 320], 0.0) if type(e).__name__ not in CANDIDATE]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechEnded"]
    assert vad.seg.false_resumes == 1


def test_segmenter_blip_during_pause_does_not_resume():
    """A beep/cough just after a question must not glue the next question onto it."""
    seg = Segmenter(SegmenterParams(min_speech_ms=96, pause_ms=64, end_ms=640))
    probs = [0.9] * 10 + [0.0] * 5 + [0.52, 0.4] + [0.0] * 25        # 64 ms blip in the pause
    kinds = [type(e).__name__ for _, e in feed(seg, probs)]
    assert kinds == ["SpeechStarted", "SpeechPaused", "SpeechEnded"]
    assert seg.false_resumes == 1


def test_segmenter_resume_onset_is_first_voiced_window():
    seg = Segmenter(SegmenterParams(min_speech_ms=96, pause_ms=64, end_ms=640))
    evs = feed(seg, [0.9] * 10 + [0.0] * 6 + [0.9] * 6 + [0.0] * 25)
    resumed = [e for _, e in evs if type(e).__name__ == "SpeechResumed"][0]
    assert resumed.resume_audio_ms == 16 * WINDOW_MS


def test_barge_in_candidate_comes_first_and_is_withdrawn_on_a_click():
    seg = Segmenter(SegmenterParams())
    # a click: one voiced window, then silence -> candidate, then rejected
    kinds = [type(e).__name__ for _, e in feed(seg, [0.9, 0.1, 0.1], candidates=True)]
    assert kinds == ["SpeechCandidate", "SpeechCandidateRejected"]
    # real speech: the candidate arrives one window after onset, the confirmation ~96 ms later
    evs = feed(Segmenter(SegmenterParams()), [0.6, 0.9, 0.9, 0.9, 0.9], candidates=True)
    assert [type(e).__name__ for _, e in evs] == ["SpeechCandidate", "SpeechStarted"]
    assert evs[0][0] == 32.0 and evs[1][0] > evs[0][0]


def test_speech_long_after_the_pause_is_a_new_utterance_while_the_agent_talks():
    """An interruption ~1 s after the question must not be glued onto the question."""
    seg = Segmenter(SegmenterParams())
    q = feed(seg, [0.9] * 10 + [0.0] * 3)                 # question, then the tentative end
    assert [type(e).__name__ for _, e in q][-1] == "SpeechPaused"
    seg.agent_speaking = True                              # the answer is playing
    evs = feed(seg, [0.0] * 25 + [0.9] * 4, start_ms=13 * 32.0)
    kinds = [type(e).__name__ for _, e in evs]
    assert kinds == ["SpeechEnded", "SpeechStarted"] and evs[1][1].utterance_id == 2
    # ...but a short pause (the user just went on) is still a continuation
    seg2 = Segmenter(SegmenterParams())
    feed(seg2, [0.9] * 10 + [0.0] * 3)
    seg2.agent_speaking = True
    assert [type(e).__name__ for _, e in feed(seg2, [0.0] * 5 + [0.9] * 4, start_ms=13 * 32.0)] == ["SpeechResumed"]
