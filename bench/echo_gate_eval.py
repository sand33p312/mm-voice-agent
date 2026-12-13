#!/usr/bin/env python3
"""Offline check of the echo gate (saccade/echo.py) with the real VAD, no server needed.

The agent's answer (Kokoro speech) leaks into the microphone at -30, -20 and -14 dB with 0 to
40 ms of delay. With the agent talking, the VAD runs in barge-in mode (fast confirmation), so
without the gate its own voice would interrupt it at once. Two questions:

  1. own voice only: does the VAD ever confirm speech (a false barge-in)?
  2. the user says "Wait, stop. What colour is the mug?" over the echo: how long after the
     first voiced sample is the barge-in confirmed?

Each case runs with and without the gate.

    python bench/echo_gate_eval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from bargein_bench import INTERRUPT, voiced_start  # noqa: E402
from ttfab_bench import synth_question  # noqa: E402

from saccade.echo import EchoGate  # noqa: E402
from saccade.vad import SegmenterParams, SileroVAD, StreamingVAD  # noqa: E402

ANSWERS = [("Once upon a time, a little grey cat named Misty sat by the window, watching the rain.", "af_heart"),
           ("Rainbows form when sunlight enters raindrops and bends, splitting into its colours.", "am_michael")]
USERS = ["am_michael", "af_nicole", "bm_george", "hf_alpha"]
LEVELS = [-30, -20, -14]


def run(ref: np.ndarray, echo_db: float | None, delay_ms: float, user: np.ndarray | None, user_at: int,
        gate: bool, model: SileroVAD) -> float | None:
    """Returns the time (ms, mic timeline) of the first confirmed speech, or None."""
    g = EchoGate()
    g.add_reference(1, ref, 16000)
    g.playback(1, "start", 0.0)
    model.reset()
    vad = StreamingVAD(model, SegmenterParams())
    vad.seg.agent_speaking = True
    mic = np.zeros(len(ref) + 8000, np.float32)
    d = int(delay_ms * 16)
    if echo_db is not None:
        mic[d:d + len(ref)] += ref[: len(mic) - d] * 10 ** (echo_db / 20)
    if user is not None:
        mic[user_at:user_at + len(user)] += user[: len(mic) - user_at]
    mic += np.random.default_rng(0).normal(0, 5, len(mic))
    mic = np.clip(mic, -32768, 32767).astype(np.int16)
    for k in range(0, len(mic) - 320, 320):
        e = g.is_echo(mic[k:k + 320], (k + 320) / 16) if gate else False
        for ev in vad.push(mic[k:k + 320], 0.0, echo=e):
            if type(ev).__name__ == "SpeechStarted":
                return (k + 320) / 16
    return None


def main() -> int:
    model = SileroVAD()
    refs = [synth_question(t, v) for t, v in ANSWERS]
    print("1) the agent's own voice only (false barge-ins out of trials)")
    for gate in (False, True):
        for db in LEVELS:
            n = fs = 0
            for ref in refs:
                for delay in (0, 10, 40):
                    n += 1
                    fs += run(ref, db, delay, None, 0, gate, model) is not None
            print(f"   gate {'on ' if gate else 'off'}  echo {db:+d} dB: false barge-ins {fs}/{n}")
    print("2) the user interrupts over the echo: confirmation time after the first voiced sample")
    for gate in (False, True):
        for db in [None] + LEVELS:
            times, early = [], 0
            for v in USERS:
                u = synth_question(INTERRUPT, v)
                at = 24000
                t = run(refs[0], db, 10, u, at, gate, model)
                onset = (at + voiced_start(u)) / 16
                if t is None or t < onset:
                    early += t is not None
                    continue
                times.append(t - onset)
            label = "no echo" if db is None else f"echo {db:+d} dB"
            med = f"median {np.median(times):.0f} ms, max {max(times):.0f} ms" if times else "never confirmed"
            extra = f"  ({early} stopped by the echo before the user spoke)" if early else ""
            print(f"   gate {'on ' if gate else 'off'}  {label:12s}: {med}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
