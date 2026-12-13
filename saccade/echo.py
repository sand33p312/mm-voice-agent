"""Echo gate: tell the agent's own voice in the microphone apart from the user.

The browser's echo canceller removes most of the agent's voice from the microphone, but not all
of it (laptop speakers, loud volume, a canceller still adapting). Residual echo is real speech, so
the VAD hears "speech" and the agent interrupts itself: in bench/bargein_bench.py, echo at -20 dB
made it stop in 4 of 4 trials.

The server knows exactly what it played and when: every answer chunk it sent (the reference), the
client time playback started, and each microphone frame's client capture time (the same browser
clock). So for each microphone frame it can check whether the frame is a delayed copy of the
reference: normalised cross-correlation of the last 64 ms of microphone audio against the
reference over 0 to 300 ms of delay (output + acoustic + input latency). A copy scores near 1 at
any volume; the user's voice scores low, and so does the user talking over the echo (double
talk), which is exactly when the agent should stop. VAD windows that are mostly echo get a
speech probability of 0, so echo can neither start a barge-in nor keep one going.

This gates the VAD only; it does not subtract the echo (that would be a full adaptive canceller).
"""
from __future__ import annotations

import numpy as np

SR = 16000


class EchoGate:
    def __init__(self, max_delay_ms: float = 300.0, analysis_ms: float = 64.0, threshold: float = 0.6,
                 lookahead_ms: float = 80.0) -> None:
        self.max_delay = int(max_delay_ms * SR / 1000)
        # the client stamps "playback start" when its main thread hears about it, a little after the
        # first sample actually left, so the echo can lead our reference clock slightly
        self.lookahead = int(lookahead_ms * SR / 1000)
        self.n = int(analysis_ms * SR / 1000)
        self.threshold = threshold
        self.turn: int | None = None
        self.ref = np.zeros(0, np.float32)          # this turn's played audio, 16 kHz
        self.start_ms: float | None = None          # client clock: first sample audible
        self.end_ms: float | None = None            # client clock: playback ended or flushed
        self.mic = np.zeros(0, np.float32)          # last `n` microphone samples
        self.last_score = 0.0
        # echo path model, learned from confident frames: delay (samples) and level (amplitude ratio)
        self.delay: int | None = None
        self.gain: float | None = None
        self._e_mic = 0.0
        self._e_pred: float | None = None
        self._cand_lag: int | None = None
        self._confirmations = 0
        self.out_gain = 1.0                         # playback volume (ducking lowers the echo too)
        self._active = self._quiet = False
        self.stats = {"frames": 0, "scored": 0, "echo_frames": 0, "energy_gated": 0}

    # -- reference (what the agent played)
    def add_reference(self, turn_id: int, pcm: np.ndarray, sr: int) -> None:
        if turn_id != self.turn:
            self.turn, self.ref, self.start_ms, self.end_ms = turn_id, np.zeros(0, np.float32), None, None
            self.delay, self.gain, self._cand_lag, self._confirmations = None, None, None, 0   # relearn per turn
            self.out_gain = 1.0
        x = pcm.astype(np.float32) / 32768.0
        if len(x) and sr != SR:
            n = int(round(len(x) * SR / sr))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
        self.ref = np.concatenate([self.ref, x])

    def playback(self, turn_id: int, event: str, client_ms: float | None) -> None:
        if turn_id != self.turn or client_ms is None:
            return
        if event == "start":
            self.start_ms, self.end_ms = float(client_ms), None
        elif event in ("end", "flushed"):
            self.end_ms = float(client_ms)

    # -- microphone
    def score(self, frame: np.ndarray, client_ms: float | None) -> float:
        """Echo likelihood of the frame that ENDS at client time `client_ms` (0 = not echo)."""
        self.stats["frames"] += 1
        x = frame.astype(np.float32) / 32768.0
        self.mic = np.concatenate([self.mic, x])[-self.n:]
        self.last_score = 0.0
        self._active = self._quiet = False
        self._e_pred = None
        if self.start_ms is None or client_ms is None or not np.isfinite(client_ms) or len(self.mic) < self.n:
            return 0.0
        if self.end_ms is not None and client_ms - self.end_ms > self.max_delay * 1000 / SR + 50:
            return 0.0                              # the echo tail is over
        self._active = True
        e_mic = float(np.dot(self.mic, self.mic))
        if e_mic < self.n * 1e-7:                    # (near) silence
            self._quiet = True
            return 0.0
        hi = int(round((client_ms - self.start_ms) * SR / 1000)) + self.lookahead  # reference "now" (+ lead)
        lo = hi - self.n - self.max_delay - self.lookahead
        if hi <= 0 or lo >= len(self.ref):
            return 0.0
        seg = self.ref[max(0, lo):min(hi, len(self.ref))]
        if lo < 0:
            seg = np.concatenate([np.zeros(-lo, np.float32), seg])
        if len(seg) < self.n:
            return 0.0
        # cross-correlation over every delay (FFT), normalised by the sliding reference energy
        m = len(seg) + self.n
        nfft = 1 << (m - 1).bit_length()
        corr = np.fft.irfft(np.fft.rfft(seg, nfft) * np.conj(np.fft.rfft(self.mic, nfft)), nfft)[: len(seg) - self.n + 1]
        c2 = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        e_ref = c2[self.n:] - c2[:-self.n]
        ncc = corr / np.sqrt(np.maximum(e_ref, 1e-12) * e_mic)
        ncc[e_ref < self.n * 1e-7] = 0.0
        self.stats["scored"] += 1
        self._e_mic = e_mic
        if not len(ncc):
            return 0.0
        lags = len(ncc) - 1 - np.arange(len(ncc))        # 0 = no delay
        k = int(np.argmax(ncc))
        best, lag = float(ncc[k]), int(lags[k])
        tol = 32                                          # 2 ms
        if self.delay is not None and self._confirmations >= 3:
            # echo path known: only the correlation AT that delay counts (voiced speech is
            # quasi-periodic, so an unrelated voice can correlate well at some random lag)
            near = np.abs(lags - self.delay) <= tol
            sc = float(np.max(ncc[near])) if near.any() else 0.0
        else:
            # not learned yet: a peak counts only if the previous frame peaked at the same lag
            sc = best if (self._cand_lag is not None and abs(lag - self._cand_lag) <= tol) else min(best, 0.5)
        if best >= max(self.threshold, 0.8):              # confident: learn delay and echo level
            if self._cand_lag is not None and abs(lag - self._cand_lag) <= tol:
                self._confirmations += 1
                g = float(np.sqrt(e_mic / max(e_ref[k], 1e-12))) / max(self.out_gain, 1e-3)
                self.delay = lag
                self.gain = g if self.gain is None else 0.8 * self.gain + 0.2 * g
        self._cand_lag = lag
        self.last_score = sc
        self._e_pred = None
        if self.delay is not None and self.gain is not None and self._confirmations >= 3:
            j = len(ncc) - 1 - self.delay
            if 0 <= j < len(e_ref):
                self._e_pred = float(e_ref[j]) * (self.gain * self.out_gain) ** 2
        if sc >= self.threshold:
            self.stats["echo_frames"] += 1
        return sc

    def is_echo(self, frame: np.ndarray, client_ms: float | None) -> bool:
        """Echo if the frame correlates with what we played, or (quiet passages, where correlation
        is noisy) its energy is no more than ~2 dB above the echo the learned path predicts.
        The user talking over the echo adds energy, so double talk is not gated."""
        sc = self.score(frame, client_ms)
        if sc >= self.threshold:
            return True
        locked = self.delay is not None and self._confirmations >= 3
        if locked and self._active and self._quiet:
            return True                     # a quiet moment inside our own speech: not the user
        if sc > 0 and self._e_pred is not None and self._e_mic <= 1.6 * self._e_pred:
            self.stats["energy_gated"] += 1
            return True
        return False
