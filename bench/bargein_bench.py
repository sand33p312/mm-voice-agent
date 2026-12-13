#!/usr/bin/env python3
"""Phase 4 benchmark: barge-in latency, echo safety and false-interruption recovery.

A headless client talks to the real server over the same WebSocket protocol as the browser and
emulates the browser's playback: it reports "playback start" when an answer's first audio arrives,
plays the audio out in real time (so it can also leak back into the microphone as echo), and
flushes on "stop". The microphone is a continuous 20 ms stream mixed from silence, injected
speech and (optionally) the agent's own playback.

Scenarios (each run asks a question whose answer takes a few seconds to say):

  interrupt    0.4 to 1.4 s into the answer, the user says "Wait, stop. What colour is the mug?"
               measured from the first voiced sample of the interruption (client clock):
                 duck_ms   the client receives "duck"  (stage 1: volume dipped to -16 dB)
                 stop_ms   the client receives "stop"  (stage 2: playback flushed, LLM + TTS cancelled)
                 late      audio chunks of the interrupted answer that arrive after "stop" (must be 0)
  backchannel  the user says "Okay." mid-answer. Correct: the answer is cut, the transcript is a
               backchannel, and the unheard rest is resumed; resume_gap_ms = stop to resumed audio
  echo         no user speech; the agent's own voice leaks back into the mic at -30 or -20 dB
               (residual echo after the browser's echo canceller). Correct: no stop
               (a duck that is withdrawn is harmless: it lasts ~100 ms at -16 dB)

The client-side stop time excludes the browser's own output latency (AudioContext.outputLatency,
typically 10 to 40 ms on a Mac), which the live HUD reports separately.

    python bench/bargein_bench.py                       # 16 interrupt, 6 backchannel, 8 echo
    python bench/bargein_bench.py --interrupt 5 --backchannel 2 --echo 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.protocol import KIND_AUDIO_IN, decode_out, encode_in  # noqa: E402

sys.path.insert(0, str(ROOT / "bench"))
from ttfab_bench import synth_question  # noqa: E402  (Kokoro, cached)

FRAME = 320
QUESTIONS = [
    "Tell me a short story about a cat who loves the rain, in four sentences.",
    "Explain how a rainbow forms, in four sentences.",
    "Describe a perfect morning at the beach, in four sentences.",
    "Tell me four fun facts about octopuses.",
]
INTERRUPT = "Wait, stop. What colour is the mug?"
BACKCHANNEL = "Okay."
VOICES = ["am_michael", "af_nicole", "bm_george", "hf_alpha"]


def voiced_start(x: np.ndarray, below_peak_db: float = 40.0) -> int:
    """First sample of the first 10 ms frame within 40 dB of the clip's peak (true onset)."""
    f = 160
    n = len(x) // f
    rms = np.sqrt(np.mean((x[: n * f].astype(np.float32) / 32768).reshape(n, f) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    return int(np.where(db > db.max() - below_peak_db)[0][0] * f)


class Client:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.ws = None
        self.seq = 0
        # microphone mix
        self.inject: list[list] = []            # [pcm, pos, onset_sample, record_key]
        self.onsets: dict[str, float] = {}      # key -> client ms when the first voiced sample was sent
        self.echo_db: float | None = None
        # playback emulation
        self.play_turn: int | None = None
        self.play_buf = np.zeros(0, np.float32)  # 16 kHz samples not yet "played"
        self.gain = 1.0
        self.stopped: set[int] = set()
        self.last_flag: dict[int, bool] = {}
        # observations
        self.first_audio: dict[int, float] = {}
        self.chunks: dict[int, list[float]] = {}
        self.duck_rx: dict[int, float] = {}
        self.ducks: dict[int, list[float]] = {}
        self.stop_rx: dict[int, tuple[float, str]] = {}
        self.msgs: list[dict] = []

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def send_json(self, obj: dict) -> None:
        await self.ws.send_str(json.dumps(obj))

    # ------------------------------------------------------------------ server -> client
    async def reader(self) -> None:
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                flags, seq, turn, sr, pcm = decode_out(msg.data)
                rx = self.now()
                self.chunks.setdefault(turn, []).append(rx)
                if turn in self.stopped:
                    continue
                x = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
                if len(x):
                    n = int(len(x) * 16000 / sr)
                    x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
                if turn != self.play_turn:
                    self.play_turn, self.play_buf, self.gain = turn, np.zeros(0, np.float32), 1.0
                    self.first_audio[turn] = rx
                    await self.send_json({"type": "playback", "turn_id": turn, "event": "start", "t": rx})
                self.play_buf = np.concatenate([self.play_buf, x])
                if flags & 1:
                    self.last_flag[turn] = True
            elif msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                m["_rx"] = self.now()
                self.msgs.append(m)
                if m["type"] == "duck":
                    if m["gain"] < 1:
                        self.duck_rx.setdefault(m["turn_id"], m["_rx"])
                        self.ducks.setdefault(m["turn_id"], []).append(m["_rx"])
                    if m["turn_id"] == self.play_turn:
                        self.gain = m["gain"]
                elif m["type"] == "stop":
                    tid = m["turn_id"]
                    self.stop_rx.setdefault(tid, (m["_rx"], m.get("reason", "")))
                    self.stopped.add(tid)
                    if tid == self.play_turn:
                        had = len(self.play_buf) > 0
                        self.play_buf = np.zeros(0, np.float32)
                        self.play_turn = None
                        await self.send_json({"type": "playback", "turn_id": tid, "event": "flushed",
                                              "had": had, "t": self.now()})

    # ------------------------------------------------------------------ microphone (20 ms frames, real time)
    async def mic(self) -> None:
        start = time.perf_counter()
        i = 0
        while True:
            d = start + i * 0.02 - time.perf_counter()
            if d > 0:
                await asyncio.sleep(d)
            i += 1
            frame = np.zeros(FRAME, np.float32)
            # playback advances in real time; part of it leaks into the mic as echo
            if self.play_turn is not None:
                out, self.play_buf = self.play_buf[:FRAME], self.play_buf[FRAME:]
                if self.echo_db is not None and len(out):
                    frame[: len(out)] += out * self.gain * 10 ** (self.echo_db / 20)
                if not len(self.play_buf) and self.last_flag.get(self.play_turn):
                    tid, self.play_turn = self.play_turn, None
                    await self.send_json({"type": "playback", "turn_id": tid, "event": "end", "t": self.now()})
            for src in list(self.inject):
                pcm, pos, onset, key = src
                seg = pcm[pos:pos + FRAME]
                frame[: len(seg)] += seg
                if key and key not in self.onsets and pos <= onset < pos + FRAME:
                    self.onsets[key] = self.now() + (onset - pos) / 16.0
                src[1] = pos + FRAME
                if src[1] >= len(pcm):
                    self.inject.remove(src)
            pcm16 = (np.clip(frame, -1, 1) * 32767).astype(np.int16)
            await self.ws.send_bytes(encode_in(KIND_AUDIO_IN, self.seq, self.now(), pcm16.tobytes()))
            self.seq += 1

    def say(self, pcm16: np.ndarray, key: str | None = None) -> None:
        x = pcm16.astype(np.float32) / 32768
        self.inject.append([x, 0, voiced_start(pcm16), key])

    async def wait_for(self, pred, timeout: float) -> bool:
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end:
            if pred():
                return True
            await asyncio.sleep(0.01)
        return False


async def run_one(c: Client, kind: str, r: int, audio: dict, echo_db: float | None) -> dict:
    q = QUESTIONS[r % len(QUESTIONS)]
    n_msgs = len(c.msgs)
    known = set(c.first_audio)
    c.echo_db = echo_db
    c.say(audio[(q, r)])
    await c.wait_for(lambda: not c.inject, 15.0)          # the whole question has been sent
    # the answer to this question is playing (a speculative answer cut by the question's own
    # pauses does not count)
    playing = lambda: (c.play_turn is not None and c.play_turn not in known  # noqa: E731
                       and c.play_turn not in c.stopped)
    if not await c.wait_for(playing, 12.0):
        c.echo_db = None
        return {"kind": kind, "ok": False, "error": "no answer started"}
    turn = c.play_turn
    res = {"kind": kind, "ok": True, "turn": turn, "q": q, "echo_db": echo_db}
    if kind == "echo":
        await c.wait_for(lambda: turn in c.stop_rx or c.play_turn != turn, 15.0)
        await asyncio.sleep(0.3)
        c.echo_db = None
        stop = c.stop_rx.get(turn)
        res.update(false_stop=stop is not None, stop_reason=stop[1] if stop else None,
                   ducked=turn in c.duck_rx,
                   resumed=any(m["type"] == "resumed" and m.get("from_turn") == turn for m in c.msgs[n_msgs:]))
        return res
    # interrupt / backchannel while the answer plays
    await asyncio.sleep(random.uniform(0.4, 1.4))
    if c.play_turn != turn:
        return {**res, "ok": False, "error": "answer finished before the interruption"}
    key = f"{kind}-{r}"
    t_inject = c.now()
    c.say(audio[(INTERRUPT if kind == "interrupt" else BACKCHANNEL, r)], key)
    await c.wait_for(lambda: turn in c.stop_rx, 3.0)
    await asyncio.sleep(2.8)                    # let the follow-up turn (answer or resume) start
    onset = c.onsets.get(key)
    stop = c.stop_rx.get(turn)
    if onset is None or stop is None:
        return {**res, "ok": False, "error": f"not stopped (onset={onset}, stop={stop})"}
    res.update(onset_ms=round(onset, 1), stop_ms=round(stop[0] - onset, 1),
               duck_ms=(round(min(d for d in c.ducks[turn] if d >= t_inject) - onset, 1)
                        if any(d >= t_inject for d in c.ducks.get(turn, [])) else None),
               late_chunks=sum(1 for t in c.chunks.get(turn, []) if t > stop[0] + 5),
               stop_reason=stop[1])
    if kind == "backchannel":
        res_m = [m for m in c.msgs[n_msgs:] if m["type"] == "resumed" and m["_rx"] >= stop[0]]
        res["resumed"] = bool(res_m)
        if res_m and res_m[0]["turn_id"] in c.first_audio:
            res["resume_gap_ms"] = round(c.first_audio[res_m[0]["turn_id"]] - stop[0], 1)
    else:
        nxt = [t for t in c.first_audio if t > turn]
        res["answered_after"] = bool(nxt)
        heard = [m.get("text") for m in c.msgs[n_msgs:] if m["type"] == "transcript"]
        res["heard"] = heard[-1] if heard else None
    return res


def summary(xs: list[float]) -> str:
    if not xs:
        return "n=0"
    s = sorted(xs)
    pick = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return (f"n={len(s)}  p50 {statistics.median(s):5.0f}  p90 {pick(0.9):5.0f}  max {s[-1]:5.0f}  "
            f"mean {statistics.mean(s):5.0f} ms")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--interrupt", type=int, default=16)
    ap.add_argument("--backchannel", type=int, default=6)
    ap.add_argument("--echo", type=int, default=8)
    ap.add_argument("--gap", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "bargein_bench.json"))
    args = ap.parse_args()
    random.seed(args.seed)
    plan = (["interrupt"] * args.interrupt + ["backchannel"] * args.backchannel
            + [f"echo{db}" for db in ([-30, -20] * ((args.echo + 1) // 2))[: args.echo]])
    random.shuffle(plan)
    print(f"synthesising speech ({len(plan)} runs, cached after the first time)...", flush=True)
    audio = {}
    for r, kind in enumerate(plan):
        v = VOICES[r % len(VOICES)]
        audio[(QUESTIONS[r % len(QUESTIONS)], r)] = synth_question(QUESTIONS[r % len(QUESTIONS)], v)
        audio[(INTERRUPT, r)] = synth_question(INTERRUPT, v)
        audio[(BACKCHANNEL, r)] = synth_question(BACKCHANNEL, v)

    c = Client()
    async with aiohttp.ClientSession() as http:
        c.ws = await http.ws_connect(args.url, max_msg_size=8 * 1024 * 1024)
        await c.send_json({"type": "hello", "client": "bargein_bench"})
        tasks = [asyncio.create_task(c.reader()), asyncio.create_task(c.mic())]
        await asyncio.sleep(1.5)
        results = []
        for r, kind in enumerate(plan):
            echo_db = float(kind[4:]) if kind.startswith("echo") else None
            res = await run_one(c, "echo" if echo_db is not None else kind, r, audio, echo_db)
            results.append(res)
            if not res["ok"]:
                line = f"SKIP  {res.get('error')}"
            elif res["kind"] == "echo":
                line = (f"echo {echo_db:+.0f} dB  {'FALSE STOP (' + str(res['stop_reason']) + ')' if res['false_stop'] else 'no stop'}"
                        f"{'  (ducked, restored)' if res['ducked'] and not res['false_stop'] else ''}"
                        f"{'  resumed' if res['resumed'] else ''}")
            else:
                line = (f"{res['kind']:11s} duck {res['duck_ms']!s:>6s} ms  stop {res['stop_ms']:6.1f} ms  "
                        f"late chunks {res['late_chunks']}")
                if res["kind"] == "backchannel":
                    line += f"  resumed={res.get('resumed')} gap {res.get('resume_gap_ms')} ms"
                else:
                    line += f"  next answer={res.get('answered_after')} heard={res.get('heard')!r}"
            print(f"[{r + 1:2d}/{len(plan)}] {line}", flush=True)
            await asyncio.sleep(args.gap)
        for t in tasks:
            t.cancel()
        await c.ws.close()

    ok = [x for x in results if x["ok"]]
    cut = [x for x in ok if x["kind"] in ("interrupt", "backchannel")]
    echo = [x for x in ok if x["kind"] == "echo"]
    bc = [x for x in ok if x["kind"] == "backchannel"]
    print("\n================ barge-in (client-measured from the first voiced sample) ================")
    print(f"stage 1  duck received  {summary([x['duck_ms'] for x in cut if x['duck_ms'] is not None])}")
    print(f"stage 2  stop received  {summary([x['stop_ms'] for x in cut])}")
    print(f"         stop under 150 ms: {sum(x['stop_ms'] < 150 for x in cut)}/{len(cut)}   "
          f"audio after stop: {sum(x['late_chunks'] for x in cut)} chunks")
    if bc:
        print(f"backchannel resumed: {sum(bool(x.get('resumed')) for x in bc)}/{len(bc)}   "
              f"resume gap {summary([x['resume_gap_ms'] for x in bc if x.get('resume_gap_ms') is not None])}")
    for db in sorted({x["echo_db"] for x in echo}):
        e = [x for x in echo if x["echo_db"] == db]
        print(f"echo at {db:+.0f} dB: false stops {sum(x['false_stop'] for x in e)}/{len(e)}   "
              f"withdrawn ducks {sum(x['ducked'] and not x['false_stop'] for x in e)}")
    print(f"skipped runs: {len(results) - len(ok)}")
    Path(args.out).write_text(json.dumps({"results": results}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
