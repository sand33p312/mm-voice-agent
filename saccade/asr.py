"""Speech recognition backends.

whisper   Whisper base.en on Apple Silicon (MLX). Step 0 measured 143 ms for a
          3.4 s question on the M1, with an exact transcript; chosen default.
parakeet  Parakeet TDT 0.6B (MLX): 236 ms there; kept as an option.
mock      returns a fixed transcript (SACCADE_MOCK_TRANSCRIPT) for tests on
          machines without MLX.

All backends are synchronous and run in a dedicated single-thread executor
(one model, one thread; MLX is happiest that way), so the event loop never
blocks on recognition.
"""
from __future__ import annotations

import os
import re
import time

import numpy as np

# Whisper is known to "hear" these in silence or noise.
_HALLUCINATIONS = {"", "you", "thank you", "thanks for watching", "thank you for watching", "bye", "so",
                   "the end", "subtitles by the amara.org community"}


def looks_degenerate(text: str) -> bool:
    """Whisper's repetition failure ("Hehehehe..." x200, seen on the M1 with laughter):
    very compressible text, or one short unit repeated many times."""
    import zlib

    t = text.strip()
    if len(t) < 24:
        return False
    if len(zlib.compress(t.encode())) / len(t.encode()) < 1 / 2.4:     # Whisper's own compression-ratio rule
        return True
    return re.search(r"(.{1,6})\1{7,}", t) is not None


def clean_transcript(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    core = re.sub(r"[^a-z ]", "", t.lower()).strip()
    if core in _HALLUCINATIONS or looks_degenerate(t):
        return ""
    return t


class ASR:
    name = "base"

    def warm(self) -> float:
        t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        self.transcribe((rng.normal(0, 300, 16000)).astype(np.int16))
        return (time.perf_counter() - t0) * 1000

    def transcribe(self, pcm: np.ndarray) -> str:
        raise NotImplementedError

    def keepwarm(self) -> float:
        """A short real inference so the GPU/CPU are at full clocks when the user stops
        speaking (an idle M1 runs the first inference 2 to 10x slower)."""
        t0 = time.perf_counter()
        self.transcribe((np.random.default_rng().normal(0, 30, 8000)).astype(np.int16))
        return (time.perf_counter() - t0) * 1000


def _patch_short_context() -> None:
    """Let Whisper's encoder run on less than 30 s of audio.

    Whisper always pads input to 30 s, so its encoder costs the same for a 2 s question as for
    30 s of speech. The encoder is a stack of transformer blocks with sinusoidal position
    embeddings; slicing the embedding to the actual length runs it on 1/10th of the frames for a
    3 s clip (the same idea as whisper.cpp's audio_ctx option). bench/asr_ctx_check.py measures
    the speed-up and the word error rate against the full 30 s window on the VAD test clips.
    """
    from mlx_whisper import whisper as W

    if getattr(W.AudioEncoder, "_saccade_short_ctx", False):
        return

    def __call__(self, x):
        import mlx.nn as nn

        x = nn.gelu(self.conv1(x))
        x = nn.gelu(self.conv2(x))
        x = x + self._positional_embedding[: x.shape[1]]
        for block in self.blocks:
            x, _, _ = block(x)
        return self.ln_post(x)

    W.AudioEncoder.__call__ = __call__
    W.AudioEncoder._saccade_short_ctx = True


class WhisperMLX(ASR):
    """Whisper base.en on Apple's MLX.

    `audio_ctx` sets the encoder window: "full" (Whisper's normal 30 s), a number of seconds
    (e.g. "10": the real audio padded with silence to at least 10 s), or "short" (only the real
    audio + 0.5 s). Measured on the M1 (bench/asr_ctx_check.py, 64 questions in 4 noise
    conditions): "short" runs 3x faster but the decoder often stops early (33% word errors,
    mostly empty transcripts); Whisper was trained on 30 s windows. The check sweeps windows and
    the run script picks the smallest one that keeps the full window's accuracy."""

    name = "whisper"

    def __init__(self, repo: str = "mlx-community/whisper-base.en-mlx", audio_ctx: str | None = None,
                 tail_s: float = 0.5) -> None:
        import mlx.core as mx
        from mlx_whisper.load_models import load_model

        self.repo = repo
        self.audio_ctx = str(audio_ctx or os.environ.get("SACCADE_ASR_AUDIO_CTX", "full")).lower()
        self.tail_s = tail_s
        self.model = load_model(repo, dtype=mx.float16)
        if self.audio_ctx != "full":
            _patch_short_context()

    def _frames(self, content: int) -> int:
        from mlx_whisper.audio import N_FRAMES

        if self.audio_ctx == "full":
            return N_FRAMES
        floor_s = 0.0 if self.audio_ctx == "short" else float(self.audio_ctx)
        # The window must keep several seconds of silence after the speech, not just reach the
        # floor: the sweep found 8 s exact for ~3 s questions (5 s of tail), and a 10 s utterance
        # in a 10.5 s window came back empty on the M1. So: at least `floor`, and speech + 5 s.
        tail = self.tail_s if self.audio_ctx == "short" else max(self.tail_s, floor_s - 3.0)
        n = max(content + tail * 100, floor_s * 100)
        return int(min(N_FRAMES, max(100, np.ceil(n / 100.0) * 100)))      # whole seconds

    def transcribe_detail(self, pcm: np.ndarray) -> tuple[str, float, float]:
        """(raw text, no_speech_prob, avg_logprob) before any filtering."""
        from mlx_whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode

        audio = pcm.astype(np.float32) / 32768.0
        audio = audio[-N_SAMPLES:]                       # questions are short; keep the last 30 s
        # Same normalisation as mlx_whisper.transcribe: append 30 s of zeros, then cut a window.
        mel = log_mel_spectrogram(audio, padding=N_SAMPLES)
        n = self._frames(audio.shape[0] // 160)
        mel = pad_or_trim(mel[:n], n, axis=-2)
        r = decode(self.model, mel, DecodingOptions(language="en", without_timestamps=True, fp16=True,
                                                    temperature=0.0))
        return r.text, float(r.no_speech_prob), float(r.avg_logprob)

    def transcribe(self, pcm: np.ndarray) -> str:
        text, no_speech, logprob = self.transcribe_detail(pcm)
        if no_speech > 0.6 and logprob < -1.0:           # Whisper's own silence rule
            return ""
        return clean_transcript(text)


class ParakeetMLX(ASR):
    name = "parakeet"

    def __init__(self, repo: str = "mlx-community/parakeet-tdt-0.6b-v2") -> None:
        from parakeet_mlx import from_pretrained

        self.model = from_pretrained(repo)

    def transcribe(self, pcm: np.ndarray) -> str:
        import mlx.core as mx
        from parakeet_mlx.audio import get_logmel

        mel = get_logmel(mx.array(pcm.astype(np.float32) / 32768.0), self.model.preprocessor_config)
        return clean_transcript(self.model.generate(mel)[0].text)


class MockASR(ASR):
    name = "mock"

    def keepwarm(self) -> float:
        return 0.0

    def __init__(self, text: str | None = None, delay_ms: float = 0.0) -> None:
        self.text = text or os.environ.get("SACCADE_MOCK_TRANSCRIPT", "What colour is the mug?")
        self.delay = delay_ms / 1000

    def transcribe(self, pcm: np.ndarray) -> str:
        if self.delay:
            time.sleep(self.delay)
        return self.text


def make_asr(name: str) -> ASR:
    if name == "whisper":
        return WhisperMLX()
    if name == "parakeet":
        return ParakeetMLX()
    if name == "mock":
        return MockASR(delay_ms=float(os.environ.get("SACCADE_MOCK_ASR_MS", "0")))
    raise ValueError(f"unknown ASR backend {name!r}")
