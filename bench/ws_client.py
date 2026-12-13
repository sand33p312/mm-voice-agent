#!/usr/bin/env python3
"""Headless client: streams a wav (and optional images) to the server in real
time over the same WebSocket protocol as the browser, and records every event.

Used for transport tests and, in Phase 3, as the TTFAB benchmark driver.

    python bench/ws_client.py bench/data/vad/clean.wav
    python bench/ws_client.py clip.wav --image bench/assets/probe_image.jpg
    python bench/ws_client.py clip.wav --drop-rate 0.05 --reconnect-at 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.protocol import KIND_AUDIO_IN, KIND_VIDEO_IN, encode_in  # noqa: E402

FRAME = 320   # 20 ms at 16 kHz


class Client:
    def __init__(self, url: str, verbose: bool = True) -> None:
        self.url = url
        self.verbose = verbose
        self.session_id: str | None = None
        self.events: list[dict] = []
        self.ws = None
        self.http = None
        self.t0 = time.perf_counter()
        self.audio_seq = 0
        self.video_seq = 0
        self._reader = None
        self.welcome = asyncio.Event()

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def connect(self) -> None:
        self.http = self.http or aiohttp.ClientSession()
        self.welcome.clear()
        self.ws = await self.http.ws_connect(self.url, max_msg_size=8 * 1024 * 1024)
        await self.ws.send_str(json.dumps({"type": "hello", "session": self.session_id, "client": "bench"}))
        self._reader = asyncio.create_task(self._read(self.ws))
        await asyncio.wait_for(self.welcome.wait(), 5)

    async def _read(self, ws) -> None:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                m["_rx"] = self.now()
                if m["type"] == "welcome":
                    self.session_id = m["session"]
                    self.welcome.set()
                if m["type"] not in ("VADLevel", "stats", "pong"):
                    self.events.append(m)
                    m.pop("thumb", None)
                    if self.verbose:
                        extra = {k: v for k, v in m.items() if k not in ("type", "_rx", "t")}
                        print(f"  {m['_rx'] / 1000:7.2f}s  {m['type']:15s} {extra}", flush=True)
                elif m["type"] == "stats":
                    self.last_stats = m
            elif msg.type == aiohttp.WSMsgType.BINARY:
                self.events.append({"type": "audio_out", "_rx": self.now(), "bytes": len(msg.data)})

    async def stream(self, pcm: np.ndarray, image: bytes | list[bytes] | None = None, drop_rate: float = 0.0,
                     reconnect_at: float | None = None, tail_s: float = 1.5) -> None:
        """Send pcm (int16, 16 kHz) paced in real time; video at 5 fps alongside
        (`image` = one still image, or a list of frames played in order)."""
        frames = image if isinstance(image, list) else None
        n_frames = len(pcm) // FRAME
        start = time.perf_counter()
        next_video = 0.0
        reconnected = False
        for i in range(n_frames):
            target = start + i * 0.020
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if reconnect_at is not None and not reconnected and i * 0.02 >= reconnect_at:
                reconnected = True
                print(f"  -- closing socket at {i * 0.02:.1f}s to test resume --", flush=True)
                await self.ws.close()
                await self.connect()
            seq = self.audio_seq
            self.audio_seq += 1
            if drop_rate and random.random() < drop_rate:
                continue   # simulate a lost frame: the server must fill the gap
            await self.ws.send_bytes(encode_in(KIND_AUDIO_IN, seq, self.now(), pcm[i * FRAME:(i + 1) * FRAME].tobytes()))
            if image is not None and i * 0.02 >= next_video:
                next_video += 0.2
                frame = frames[self.video_seq % len(frames)] if frames else image
                await self.ws.send_bytes(encode_in(KIND_VIDEO_IN, self.video_seq, self.now(), frame))
                self.video_seq += 1
        # keep sending silence so the server sees the end of speech in real time
        silence = np.zeros(FRAME, np.int16).tobytes()
        for _ in range(int(tail_s / 0.02)):
            await asyncio.sleep(0.02)
            await self.ws.send_bytes(encode_in(KIND_AUDIO_IN, self.audio_seq, self.now(), silence))
            self.audio_seq += 1

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
        if self._reader:
            await asyncio.wait([self._reader], timeout=1)
        if self.http:
            await self.http.close()


def load_pcm(path: str) -> np.ndarray:
    pcm, sr = sf.read(path, dtype="int16")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != 16000:
        x = pcm.astype(np.float32)
        n = int(len(x) * 16000 / sr)
        pcm = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16)
    return pcm


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--image")
    ap.add_argument("--frames-dir", help="stream these JPEGs (sorted) as 5 fps video")
    ap.add_argument("--seconds", type=float, help="only stream the first N seconds")
    ap.add_argument("--drop-rate", type=float, default=0.0)
    ap.add_argument("--reconnect-at", type=float)
    args = ap.parse_args()
    pcm = load_pcm(args.wav)
    if args.seconds:
        pcm = pcm[: int(args.seconds * 16000)]
    image = Path(args.image).read_bytes() if args.image else None
    if args.frames_dir:
        image = [p.read_bytes() for p in sorted(Path(args.frames_dir).glob("*.jpg"))]
    c = Client(args.url)
    await c.connect()
    print(f"connected, session {c.session_id}; streaming {len(pcm) / 16000:.1f} s in real time")
    await c.stream(pcm, image, args.drop_rate, args.reconnect_at)
    await asyncio.sleep(1.2)
    s = getattr(c, "last_stats", {})
    print(f"\nserver stats: audio_frames={s.get('audio_frames')} gaps_filled={s.get('audio_gap_frames')} "
          f"video_frames={s.get('video_frames')} vad_ms/window={s.get('vad_ms_per_window')} "
          f"connections={s.get('connections')} out_dropped={s.get('out_dropped')}")
    if s.get("vision"):
        print(f"vision: {s['vision']}\ndescriber: {s.get('describer')}")
    await c.close()


if __name__ == "__main__":
    asyncio.run(main())
