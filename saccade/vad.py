"""Voice activity detection: Silero VAD v5 (ONNX) + a hysteresis segmenter.

SileroVAD     per-window speech probability (512 samples = 32 ms at 16 kHz),
              ~0.1 to 0.3 ms per window on CPU, so it runs inline on the event
              loop with no thread hop.
Segmenter     pure state machine over (probability, audio) windows. It knows
              nothing about models or sockets, so it is unit-tested with
              synthetic probabilities.

States:  SILENCE -> PENDING -> SPEECH -> PAUSED -> (SPEECH | SILENCE)

  PENDING   probability crossed `threshold_on`; waiting for `min_speech_ms`
            of CLEARLY voiced audio (p >= `confirm_threshold`) before confirming.
            Real speech scores 0.9 to 1.0 within a window or two; beeps, clicks
            and knocks hover around 0.3 to 0.6, so they never confirm.
  SPEECH    confirmed; emits SpeechStarted with the onset of the FIRST voiced
            window (not the confirmation time).
  PAUSED    `pause_ms` of silence: emits SpeechPaused with the TRUE end of
            speech (end of the last voiced window). Downstream starts the
            pipeline here, speculatively.
  -> SPEECH if the user resumes before `end_ms` (emits SpeechResumed; resuming
            needs `min_speech_ms` of voiced audio, exactly like starting)
  -> SILENCE after `end_ms` of silence (emits SpeechEnded)

Hysteresis: entering speech needs p >= threshold_on, staying needs
p >= threshold_off. While the agent is speaking, both thresholds are raised by
`speaking_boost` so residual echo is less likely to look like the user.
"""
from __future__ import annotations

import importlib.util
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .events import (Event, SpeechCandidate, SpeechCandidateRejected, SpeechEnded, SpeechPaused, SpeechResumed,
                     SpeechStarted)

WINDOW = 512          # samples per Silero window at 16 kHz
CONTEXT = 64          # Silero v5 expects the last 64 samples of the previous window prepended
SR = 16000
WINDOW_MS = WINDOW * 1000 / SR   # 32.0


def silero_model_path() -> Path:
    spec = importlib.util.find_spec("silero_vad")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("silero-vad package not installed (pip install --no-deps silero-vad)")
    path = Path(list(spec.submodule_search_locations)[0]) / "data" / "silero_vad.onnx"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


class SileroVAD:
    """Streaming Silero VAD v5. Call with consecutive 512-sample float32 windows."""

    def __init__(self, path: str | Path | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path or silero_model_path()), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self._sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, window: np.ndarray) -> float:
        if window.shape[-1] != WINDOW:
            raise ValueError(f"expected {WINDOW} samples, got {window.shape[-1]}")
        x = np.concatenate([self._context, window.reshape(1, WINDOW).astype(np.float32)], axis=1)
        out, self._state = self.session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -CONTEXT:]
        return float(out[0, 0])


@dataclass
class SegmenterParams:
    threshold_on: float = 0.5
    threshold_off: float = 0.35
    confirm_threshold: float = 0.8   # windows must be this sure to count toward confirmation
    min_speech_ms: float = 96
    pause_ms: float = 64
    end_ms: float = 1200
    preroll_ms: float = 320
    max_utterance_s: float = 30.0
    speaking_boost: float = 0.15
    # While the agent is talking (barge-in), confirm faster: echo is removed by the echo gate and a
    # false barge-in (cough, "okay") resumes the answer, so speed matters more than certainty here.
    # Measured on Kokoro voices: "Wait, stop." confirmed 46 to 164 ms after onset (was 100 to 270).
    barge_confirm_threshold: float = 0.7
    barge_min_speech_ms: float = 64
    # Speech after a pause longer than this, while the agent is talking, is a NEW utterance (an
    # interruption), not the continuation of the question it is answering. Without this the
    # M1 benchmark glued "Wait, stop. What colour is the mug?" onto the question before it.
    merge_max_pause_ms: float = 700


class AudioClock:
    """Maps audio-timeline ms to server-clock ms.

    Audio arrives in real time, so the instant that audio position `a` was
    captured is approximately  t_latest - (a_latest - a). Error is bounded by
    one network frame (20 ms) and is the same for every turn, so it does not
    bias comparisons; it is documented in the report.
    """

    def __init__(self) -> None:
        self.latest_audio_ms = 0.0
        self.latest_t = 0.0

    def update(self, audio_ms_end: float, t: float) -> None:
        self.latest_audio_ms, self.latest_t = audio_ms_end, t

    def to_server_ms(self, audio_ms: float) -> float:
        return self.latest_t - (self.latest_audio_ms - audio_ms)


class Segmenter:
    SILENCE, PENDING, SPEECH, PAUSED = "silence", "pending", "speech", "paused"

    def __init__(self, params: SegmenterParams | None = None, clock: AudioClock | None = None) -> None:
        self.p = params or SegmenterParams()
        self.clock = clock or AudioClock()
        self.state = self.SILENCE
        self.agent_speaking = False
        self.utterance_id = 0
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(self.p.preroll_ms / WINDOW_MS)))
        self._utt: list[np.ndarray] = []
        self._onset_ms = 0.0
        self._voiced_ms = 0.0
        self._last_voiced_end_ms = 0.0
        self._silence_ms = 0.0
        self._pause_start_ms = 0.0
        self._resume_voiced_ms = 0.0
        self._resume_pending = False
        self._resume_start_ms = 0.0
        # stats
        self.false_resumes = 0
        self.false_starts = 0
        self.windows = 0

    # thresholds with echo-safety boost while the agent talks
    @property
    def on(self) -> float:
        return min(0.95, self.p.threshold_on + (self.p.speaking_boost if self.agent_speaking else 0.0))

    @property
    def confirm(self) -> float:
        if self.agent_speaking:
            return max(self.on, self.p.barge_confirm_threshold)
        return max(self.on, self.p.confirm_threshold)

    @property
    def min_speech(self) -> float:
        return self.p.barge_min_speech_ms if self.agent_speaking else self.p.min_speech_ms

    @property
    def off(self) -> float:
        return min(0.9, self.p.threshold_off + (self.p.speaking_boost if self.agent_speaking else 0.0))

    def _audio(self) -> np.ndarray:
        return np.concatenate(self._utt) if self._utt else np.zeros(0, dtype=np.int16)

    def process(self, prob: float, window: np.ndarray, window_end_ms: float) -> list[Event]:
        """Feed one 32 ms window. Returns the events it produced (usually none)."""
        self.windows += 1
        start_ms = window_end_ms - WINDOW_MS
        evs: list[Event] = []
        s = self.state

        if s == self.SILENCE:
            self._preroll.append(window)
            if prob >= self.on:
                self.state = self.PENDING
                self._onset_ms = start_ms
                self._voiced_ms = WINDOW_MS if prob >= self.confirm else 0.0
                self._last_voiced_end_ms = window_end_ms
                self._utt = list(self._preroll)
                if self._voiced_ms >= self.min_speech:
                    evs += self._confirm()
                else:
                    evs.append(SpeechCandidate(onset_audio_ms=start_ms, onset_t=self.clock.to_server_ms(start_ms)))
            return evs

        self._utt.append(window)

        if s == self.PENDING:
            # Confirmation is strict: only clearly voiced windows (>= confirm) count;
            # in-between windows neither count nor abort.
            if prob >= self.confirm:
                self._voiced_ms += WINDOW_MS
                self._last_voiced_end_ms = window_end_ms
                if self._voiced_ms >= self.min_speech:
                    evs += self._confirm()
            elif prob < self.off:
                self.false_starts += 1
                evs.append(SpeechCandidateRejected(onset_audio_ms=self._onset_ms))
                self._reset_to_silence(keep_tail=True)
            return evs

        if s == self.SPEECH:
            if prob >= self.off:
                self._last_voiced_end_ms = window_end_ms
                self._silence_ms = 0.0
            else:
                self._silence_ms += WINDOW_MS
                if self._silence_ms >= self.p.pause_ms:
                    self.state = self.PAUSED
                    self._pause_start_ms = self._last_voiced_end_ms
                    evs.append(SpeechPaused(
                        utterance_id=self.utterance_id, end_audio_ms=self._last_voiced_end_ms,
                        end_t=self.clock.to_server_ms(self._last_voiced_end_ms),
                        silence_ms=self._silence_ms, audio=self._audio()))
            if (window_end_ms - self._onset_ms) / 1000 > self.p.max_utterance_s and self.state == self.SPEECH:
                evs += self._end()
            return evs

        if s == self.PAUSED:
            # Resuming needs the same strict confirmation as starting: `min_speech_ms`
            # of clearly voiced windows. Without it, a beep or cough right after a
            # question glues the next question onto it (found by bench/vad_eval.py).
            if prob >= self.on:
                if not self._resume_pending:
                    self._resume_pending = True
                    self._resume_start_ms = start_ms
                    evs.append(SpeechCandidate(onset_audio_ms=start_ms, onset_t=self.clock.to_server_ms(start_ms)))
                if prob >= self.confirm:
                    self._resume_voiced_ms += WINDOW_MS
                if self._resume_voiced_ms >= self.min_speech:
                    if self.agent_speaking and self._resume_start_ms - self._pause_start_ms > self.p.merge_max_pause_ms:
                        return evs + self._split_at_resume(window_end_ms)
                    self.state = self.SPEECH
                    self._silence_ms = 0.0
                    self._resume_voiced_ms = 0.0
                    self._resume_pending = False
                    self._last_voiced_end_ms = window_end_ms
                    evs.append(SpeechResumed(utterance_id=self.utterance_id, resume_audio_ms=self._resume_start_ms,
                                             paused_for_ms=self._resume_start_ms - self._pause_start_ms,
                                             resume_t=self.clock.to_server_ms(self._resume_start_ms)))
                    return evs
            elif prob < self.off and self._resume_pending:
                self.false_resumes += 1
                evs.append(SpeechCandidateRejected(onset_audio_ms=self._resume_start_ms))
                self._resume_voiced_ms = 0.0
                self._resume_pending = False
            self._silence_ms += WINDOW_MS     # unconfirmed windows still count as silence
            if self._silence_ms >= self.p.end_ms:
                evs += self._end()
            return evs
        return evs

    def _split_at_resume(self, window_end_ms: float) -> list[Event]:
        """Close the paused utterance and start a new one at the resume onset."""
        n_new = int(round((window_end_ms - self._resume_start_ms) / WINDOW_MS))
        keep = self._utt[-(n_new + self._preroll.maxlen):]     # resume windows + pre-roll before them
        onset = self._resume_start_ms
        evs = self._end()                                     # SpeechEnded for the question
        self.state = self.SPEECH
        self._utt = list(keep)
        self._onset_ms = onset
        self._last_voiced_end_ms = window_end_ms
        self.utterance_id += 1
        self._silence_ms = 0.0
        return evs + [SpeechStarted(utterance_id=self.utterance_id, onset_audio_ms=onset,
                                    onset_t=self.clock.to_server_ms(onset))]

    def _confirm(self) -> list[Event]:
        self.state = self.SPEECH
        self.utterance_id += 1
        self._silence_ms = 0.0
        return [SpeechStarted(utterance_id=self.utterance_id, onset_audio_ms=self._onset_ms,
                              onset_t=self.clock.to_server_ms(self._onset_ms))]

    def _end(self) -> list[Event]:
        ev = SpeechEnded(utterance_id=self.utterance_id, end_audio_ms=self._last_voiced_end_ms,
                         end_t=self.clock.to_server_ms(self._last_voiced_end_ms),
                         duration_ms=self._last_voiced_end_ms - self._onset_ms, audio=self._audio())
        self._reset_to_silence()
        return [ev]

    def _reset_to_silence(self, keep_tail: bool = False) -> None:
        """After a false start the recent audio stays as pre-roll, so a real
        onset right after a click still gets its leading context."""
        tail = self._utt[-self._preroll.maxlen:] if keep_tail else []
        self.state = self.SILENCE
        self._utt = []
        self._silence_ms = 0.0
        self._voiced_ms = 0.0
        self._resume_voiced_ms = 0.0
        self._resume_pending = False
        self._preroll.clear()
        self._preroll.extend(tail)


class StreamingVAD:
    """Glue: int16 frames of any size in -> 512-sample windows -> Silero -> Segmenter."""

    def __init__(self, model: SileroVAD, params: SegmenterParams | None = None) -> None:
        self.model = model
        self.clock = AudioClock()
        self.seg = Segmenter(params, self.clock)
        self._buf = np.zeros(0, dtype=np.int16)
        self._echo = np.zeros(0, dtype=bool)
        self._audio_ms = 0.0
        self.last_prob = 0.0
        self.echo_windows = 0

    def push(self, pcm: np.ndarray, t_arrival: float, echo: bool = False) -> list[Event]:
        """pcm: int16 samples (any length). t_arrival: server ms when they arrived.
        echo: the frame is the agent's own voice (saccade/echo.py); windows that are mostly
        echo count as non-speech, so the agent cannot interrupt itself."""
        self._buf = np.concatenate([self._buf, pcm])
        self._echo = np.concatenate([self._echo, np.full(len(pcm), echo, dtype=bool)])
        self.clock.update(self._audio_ms + len(self._buf) * 1000 / SR, t_arrival)
        evs: list[Event] = []
        while len(self._buf) >= WINDOW:
            win, self._buf = self._buf[:WINDOW], self._buf[WINDOW:]
            is_echo, self._echo = bool(self._echo[:WINDOW].mean() >= 0.5), self._echo[WINDOW:]
            self._audio_ms += WINDOW_MS
            prob = self.model(win.astype(np.float32) / 32768.0)   # always run: keeps the RNN state continuous
            if is_echo:
                self.echo_windows += 1
                prob = 0.0
            self.last_prob = prob
            evs += self.seg.process(prob, win, self._audio_ms)
        return evs

    def reset(self) -> None:
        self.model.reset()
        self._buf = np.zeros(0, dtype=np.int16)
        self._echo = np.zeros(0, dtype=bool)
