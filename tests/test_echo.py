"""Echo gate: the agent's own voice coming back is recognised at any level; the user is not."""
from pathlib import Path

import numpy as np
import soundfile as sf

from saccade.echo import EchoGate

CLIP, _ = sf.read(Path(__file__).parent / "data" / "question_then_beep_m1.wav", dtype="int16")
SPEECH = CLIP[: 16000 * 2]                    # agent voice (reference)
OTHER = SPEECH[::-1].copy()                   # same spectrum, different waveform: "the user"


def scores(mic: np.ndarray, delay_ms: float = 60.0, user_active: bool = False) -> np.ndarray:
    """Echo score per 20 ms frame (frames with no decision dropped). user_active: keep only the
    frames where the user's voice is clearly present (double talk)."""
    g = EchoGate()
    g.add_reference(1, SPEECH, 16000)
    g.playback(1, "start", 0.0)
    out, keep = [], []
    for k in range(0, len(mic) - 320, 320):
        out.append(g.score(mic[k:k + 320], (k + 320) / 16))
        u = OTHER[max(0, k - 704):k + 320].astype(np.float32)      # the 64 ms the gate looks at
        keep.append(len(u) > 0 and np.sqrt(np.mean(u ** 2)) > 1500)
    s, keep = np.array(out), np.array(keep)
    if user_active:
        s = s[keep]
    return s[s > 0]


def mix(echo_db=None, user_db=None, delay_ms=60.0):
    d = int(delay_ms * 16)
    m = np.zeros(len(SPEECH) + d, np.float32)
    if echo_db is not None:
        m[d:] += SPEECH * 10 ** (echo_db / 20)
    if user_db is not None:
        m[: len(OTHER)] += OTHER * 10 ** (user_db / 20)
    m += np.random.default_rng(0).normal(0, 3, len(m))
    return np.clip(m, -32768, 32767).astype(np.int16)


def test_own_voice_is_recognised_at_any_level():
    for db in (-6, -20, -30):
        s = scores(mix(echo_db=db))
        assert np.median(s) > 0.8, db


def test_user_voice_is_not_echo():
    s = scores(mix(user_db=0))
    assert np.mean(s >= 0.6) < 0.1


def test_user_over_quieter_echo_is_not_gated():
    s = scores(mix(echo_db=-20, user_db=0), user_active=True)
    assert len(s) > 10 and np.mean(s >= 0.6) < 0.25


def test_no_reference_means_no_echo():
    g = EchoGate()
    assert g.score(SPEECH[:320], 20.0) == 0.0
