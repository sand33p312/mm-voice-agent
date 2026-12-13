"""Typed events that flow over the bus.

Timestamps:
  t          server monotonic ms when the event was created (clock.now_ms)
  audio_ms   position on the *audio timeline*: ms of audio received so far
             in this session. VAD boundaries are exact on this timeline;
             AudioClock converts them back to server time.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .clock import now_ms


@dataclass(slots=True)
class Event:
    t: float = field(default_factory=now_ms, kw_only=True)


# ---------------- ingestion ----------------
@dataclass(slots=True)
class AudioFrame(Event):
    seq: int
    pcm: np.ndarray          # int16 mono 16 kHz
    audio_ms_end: float      # audio-timeline position at the end of this frame
    client_ts: float         # browser performance.now() at capture


@dataclass(slots=True)
class VideoFrame(Event):
    seq: int
    jpeg: bytes
    client_ts: float


# ---------------- VAD ----------------
@dataclass(slots=True)
class SpeechStarted(Event):
    utterance_id: int
    onset_audio_ms: float     # first voiced window
    onset_t: float            # same instant, on the server clock


@dataclass(slots=True)
class SpeechCandidate(Event):
    """First voiced window: maybe speech, not confirmed yet (barge-in stage 1: duck playback)."""
    onset_audio_ms: float
    onset_t: float


@dataclass(slots=True)
class SpeechCandidateRejected(Event):
    """The candidate did not confirm (click, cough, echo): undo the duck."""
    onset_audio_ms: float


@dataclass(slots=True)
class SpeechPaused(Event):
    """Tentative end: enough silence to start the pipeline speculatively."""
    utterance_id: int
    end_audio_ms: float       # TRUE end of speech (end of last voiced window)
    end_t: float              # same instant, on the server clock: TTFAB starts here
    silence_ms: float
    audio: np.ndarray         # int16, pre-roll + speech up to now


@dataclass(slots=True)
class SpeechResumed(Event):
    utterance_id: int
    resume_audio_ms: float
    paused_for_ms: float
    resume_t: float = 0.0     # resume onset on the server clock


@dataclass(slots=True)
class SpeechEnded(Event):
    """Hard end: long silence, utterance is closed."""
    utterance_id: int
    end_audio_ms: float
    end_t: float
    duration_ms: float
    audio: np.ndarray


@dataclass(slots=True)
class VADLevel(Event):
    """Decimated speech probability for the HUD (~10 Hz)."""
    prob: float
    rms_db: float
    state: str


# ---------------- vision (Phase 2) ----------------
@dataclass(slots=True)
class KeyframeSelected(Event):
    keyframe: object          # saccade.vision.Keyframe
    frames_seen: int


@dataclass(slots=True)
class SceneRestored(Event):
    """Motion ended and the scene matches an earlier keyframe again."""
    keyframe_id: int


@dataclass(slots=True)
class SceneDescribed(Event):
    keyframe_id: int
    text: str
    latency_ms: float
    backend: str


# ---------------- connection ----------------
@dataclass(slots=True)
class ClientConnected(Event):
    session_id: str
    resumed: bool


@dataclass(slots=True)
class ClientDisconnected(Event):
    session_id: str
    reason: str
