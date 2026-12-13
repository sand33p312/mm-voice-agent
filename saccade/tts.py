"""Text-to-speech backends (synchronous; run in a dedicated TTS thread).

piper   Piper VITS voice, ONNX on CPU. Step 0 measured 67 to 89 ms for 1.9 s of
        speech on the M1 (Kokoro took ~1 s), so it is the default.
kokoro  higher quality, too slow on an M1 for the first phrase; kept as an option.
mock    a quiet tone of plausible length, for tests without voice models.

Output: int16 mono numpy array at `sample_rate`.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .config import ROOT


class TTS:
    name = "base"
    sample_rate = 22050

    def warm(self) -> float:
        t0 = time.perf_counter()
        self.synth("Hello there.")
        return (time.perf_counter() - t0) * 1000

    def synth(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def keepwarm(self) -> float:
        t0 = time.perf_counter()
        self.synth("Okay.")
        return (time.perf_counter() - t0) * 1000


class PiperTTS(TTS):
    name = "piper"

    def __init__(self, voice: str = "en_US-lessac-medium", length_scale: float = 0.95) -> None:
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            from piper import PiperVoice, SynthesisConfig
        path = ROOT / "models" / "piper" / f"{voice}.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/setup_mac.sh")
        self.voice = PiperVoice.load(str(path))
        self.sample_rate = int(self.voice.config.sample_rate)
        self.cfg = SynthesisConfig(length_scale=length_scale)

    def synth(self, text: str) -> np.ndarray:
        chunks = [c.audio_float_array for c in self.voice.synthesize(text, syn_config=self.cfg)]
        if not chunks:
            return np.zeros(0, np.int16)
        audio = np.concatenate(chunks)
        return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


class KokoroTTS(TTS):
    name = "kokoro"
    sample_rate = 24000

    def __init__(self, voice: str = "af_heart") -> None:
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(str(ROOT / "models" / "kokoro-v1.0.fp16.onnx"), sess_options=so,
                                    providers=["CPUExecutionProvider"])
        self.k = Kokoro.from_session(sess, str(ROOT / "models" / "voices-v1.0.bin"))
        self.voice = voice

    def synth(self, text: str) -> np.ndarray:
        audio, sr = self.k.create(text, voice=self.voice, lang="en-us")
        return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


class MockTTS(TTS):
    """~70 ms of 'synthesis', then a soft 220 Hz tone, 75 ms per character (roughly speech rate)."""
    name = "mock"
    sample_rate = 22050

    def keepwarm(self) -> float:
        return 0.0

    def __init__(self, delay_ms: float = 60.0) -> None:
        self.delay = delay_ms / 1000

    def synth(self, text: str) -> np.ndarray:
        time.sleep(self.delay)
        n = int(self.sample_rate * max(0.3, 0.06 * len(text)))
        t = np.arange(n) / self.sample_rate
        return (1500 * np.sin(2 * np.pi * 220 * t) * np.minimum(1, np.minimum(t, t[::-1]) * 20)).astype(np.int16)


def make_tts(name: str) -> TTS:
    if name == "piper":
        return PiperTTS(os.environ.get("SACCADE_PIPER_VOICE", "en_US-lessac-medium"))
    if name == "kokoro":
        return KokoroTTS()
    if name == "mock":
        return MockTTS(float(os.environ.get("SACCADE_MOCK_TTS_MS", "60")))
    raise ValueError(f"unknown TTS backend {name!r}")
