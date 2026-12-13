"""Optional session recorder (SACCADE_RECORD=1): saves exactly what the server
received, so real sessions can be replayed offline for tuning and for
reproducible demos. Recordings stay on this machine (recordings/ is gitignored).

    recordings/<session>-<time>/
        frames/00000.jpg ...   camera frames as received
        frames.csv             idx, seq, server_ms, client_ms
        audio.wav              16 kHz mono int16, gaps already filled
        meta.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


class Recorder:
    def __init__(self, root: Path, session_id: str) -> None:
        self.dir = root / f"{session_id}-{time.strftime('%Y%m%d-%H%M%S')}"
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self._csv = open(self.dir / "frames.csv", "w", buffering=1)
        self._csv.write("idx,seq,server_ms,client_ms\n")
        self._audio = open(self.dir / "audio.raw", "wb")
        self.n_frames = 0
        self.n_samples = 0
        self.started = time.time()

    def video(self, seq: int, jpeg: bytes, server_ms: float, client_ms: float) -> None:
        (self.dir / "frames" / f"{self.n_frames:05d}.jpg").write_bytes(jpeg)
        self._csv.write(f"{self.n_frames},{seq},{server_ms:.1f},{client_ms:.1f}\n")
        self.n_frames += 1

    def audio(self, pcm: np.ndarray) -> None:
        self._audio.write(pcm.astype(np.int16).tobytes())
        self.n_samples += len(pcm)

    def close(self) -> Path:
        import soundfile as sf

        self._csv.close()
        self._audio.close()
        raw = np.fromfile(self.dir / "audio.raw", dtype=np.int16)
        sf.write(self.dir / "audio.wav", raw, 16000, subtype="PCM_16")
        (self.dir / "audio.raw").unlink(missing_ok=True)
        (self.dir / "meta.json").write_text(json.dumps({
            "frames": self.n_frames, "audio_s": round(self.n_samples / 16000, 2),
            "wall_s": round(time.time() - self.started, 2)}, indent=1))
        return self.dir
