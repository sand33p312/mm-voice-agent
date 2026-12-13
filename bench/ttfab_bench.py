#!/usr/bin/env python3
"""Phase 3 benchmark: Time-To-First-Audio-Byte over many runs + visual-verbal accuracy.

Measured from the CLIENT, independently of the server's own trace:

  t_end    the instant the client sent the last voiced sample of the question
           (known exactly: the question audio is synthesised, its speech end is
           found at -45 dBFS, and every 20 ms frame's send time is recorded)
  t_audio  arrival of the first agent audio byte for that turn
  TTFAB  = t_audio - t_end     (includes VAD endpointing, ASR, LLM, TTS, both
                                localhost hops: nothing is excluded)

The server's per-stage trace (VAD endpoint, ASR, LLM first token, first phrase,
TTS, commit gate) is recorded alongside for the breakdown.

Each case shows a scene from the scripted clip (bench/vision_testset.py) as live
5 fps video, waits until that scene has been described (so the TEXT path is used),
then asks a question about it out loud. Case kind "image" changes the scene just
before the question ends, so the description is stale and the IMAGE path is used.

    python bench/ttfab_bench.py                 # 30 runs (default), mixed cases
    python bench/ttfab_bench.py --runs 10 --gap 4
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
from saccade.protocol import KIND_AUDIO_IN, KIND_VIDEO_IN, decode_out, encode_in  # noqa: E402

VISION = ROOT / "bench" / "data" / "vision"
QDIR = ROOT / "bench" / "data" / "questions"
FRAME = 320
VOICES = ["am_michael", "hf_alpha", "af_nicole", "bm_george"]


def speech_end_sample(x: np.ndarray, below_peak_db: float = 40.0) -> int:
    """TRUE end of speech: end of the last 10 ms frame whose energy is within
    `below_peak_db` of the utterance's loudest frame. Relative to the speaker's own
    level, so a quiet speaker's soft ending is not cut off (an absolute dBFS
    threshold did that, by up to 160 ms); 40 dB below peak is inaudible in a room."""
    f = 160
    n = len(x) // f
    rms = np.sqrt(np.mean((x[: n * f].astype(np.float32) / 32768).reshape(n, f) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    active = np.where(db > db.max() - below_peak_db)[0]
    return int((active[-1] + 1) * f)


def synth_question(text: str, voice: str) -> np.ndarray:
    """Spoken question as 16 kHz int16 (cached). Kokoro voices, different from the agent's Piper voice."""
    import hashlib

    QDIR.mkdir(parents=True, exist_ok=True)
    path = QDIR / f"{hashlib.md5((voice + text).encode()).hexdigest()[:10]}.npy"
    if path.exists():
        return np.load(path)
    from kokoro_onnx import Kokoro

    model = ROOT / "models" / "kokoro-v1.0.fp16.onnx"
    k = Kokoro(str(model if model.exists() else ROOT / "models" / "kokoro-v1.0.onnx"), str(ROOT / "models" / "voices-v1.0.bin"))
    audio, sr = k.create(text, voice=voice, lang="en-us")
    n = int(len(audio) * 16000 / sr)
    pcm = (np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio) * 0.6 * 32767).astype(np.int16)
    np.save(path, pcm)
    return pcm


def build_cases(truth: dict) -> list[dict]:
    """(scene frames, question, expected answers, kind) from the scripted clip's ground truth."""
    frames = truth["frames"]
    cases = []
    for v in truth["versions"]:
        clean = [f["i"] for f in frames if f["version"] == v["version"] and not f["moving"]]
        if len(clean) < 6:
            continue
        for qa in v["qa"]:
            cases.append({"kind": "text", "frames": clean[:15], "q": qa["q"], "a": qa["a"], "version": v["version"]})
    # image-path cases: scene changes while the question is being asked
    image_cases = []
    for k in range(len(truth["versions"]) - 1):
        v0, v1 = truth["versions"][k], truth["versions"][k + 1]
        f0 = [f["i"] for f in frames if f["version"] == v0["version"] and not f["moving"]][:15]
        f1 = [f["i"] for f in frames if f["version"] == v1["version"] and not f["moving"]][:15]
        if len(f0) >= 6 and len(f1) >= 6:
            qa = next((q for q in v1["qa"] if q not in v0["qa"]), v1["qa"][0])
            image_cases.append({"kind": "image", "frames": f0, "switch_to": f1, "q": qa["q"], "a": qa["a"],
                                "version": v1["version"]})
    return cases, image_cases


def correct(answer: str, expected: list[str]) -> bool:
    """Keyword grading. Yes/no: judged from the FIRST sentence's polarity, so natural
    answers like "I don't see a book on the desk." count as "no"."""
    import re
    a = answer.lower()
    if expected[0] in ("yes", "no"):
        first = re.split(r"[.,!?;]| but ", a.strip(), maxsplit=1)[0]     # first clause
        negative = re.search(r"\b(no|not|don't|dont|doesn't|isn't|aren't|can't|cannot|nothing|none|neither)\b", first)
        return bool(negative) == (expected[0] == "no")
    return any(e in a for e in expected)


class Bench:
    def __init__(self, url: str) -> None:
        self.url = url
        self.t0 = time.perf_counter()
        self.msgs: list[dict] = []
        self.audio_first: dict[int, float] = {}
        self.described: set[int] = set()
        self.keyframes: list[int] = []

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000

    async def reader(self, ws) -> None:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                flags, seq, turn, sr, pcm = decode_out(msg.data)
                self.audio_first.setdefault(turn, self.now())
            elif msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                m["_rx"] = self.now()
                if m["type"] == "SceneDescribed":
                    self.described.add(m["keyframe_id"])
                elif m["type"] == "KeyframeSelected":
                    self.keyframes.append(m["id"])
                if m["type"] in ("TurnTrace", "transcript", "stop", "welcome", "error"):
                    self.msgs.append(m)

    async def run_case(self, ws, case: dict, jpegs: dict, q_pcm: np.ndarray, wait_desc_s: float) -> dict:
        frames = [jpegs[i] for i in case["frames"]]
        vseq = [0]

        async def send_video(frame_list, seconds, stop_evt=None):
            n = int(seconds * 5)
            for k in range(n):
                if stop_evt and stop_evt.is_set():
                    return
                await ws.send_bytes(encode_in(KIND_VIDEO_IN, vseq[0], self.now(), frame_list[k % len(frame_list)]))
                vseq[0] += 1
                await asyncio.sleep(0.2)

        silence = np.zeros(FRAME, np.int16).tobytes()

        async def send_audio(pcm: np.ndarray):
            """Real-time paced; returns send time (ms) of every frame."""
            times = []
            start = time.perf_counter()
            for i in range(len(pcm) // FRAME):
                d = start + i * 0.02 - time.perf_counter()
                if d > 0:
                    await asyncio.sleep(d)
                times.append(self.now())
                await ws.send_bytes(encode_in(KIND_AUDIO_IN, self.audio_seq, self.now(), pcm[i * FRAME:(i + 1) * FRAME].tobytes()))
                self.audio_seq += 1
            return times

        # 1) show the scene (with silence) until its keyframe is described -> text path
        stop = asyncio.Event()
        video = asyncio.create_task(send_video(frames, 60, stop))
        t_wait = time.perf_counter()
        while time.perf_counter() - t_wait < wait_desc_s:
            await send_audio(np.zeros(FRAME * 10, np.int16))          # 200 ms of silence
            waited = time.perf_counter() - t_wait
            if case["kind"] == "image" and waited > 2.0:
                break
            if waited > 1.6 and self.keyframes and self.keyframes[-1] in self.described:
                break
        # 2) ask: question audio (+ scene switch near its end for image cases), then silence
        pre = np.zeros(int(0.3 * 16000), np.int16)
        pcm = np.concatenate([pre, q_pcm, np.zeros(int(2.6 * 16000), np.int16)])
        end_sample = len(pre) + speech_end_sample(q_pcm)
        if case["kind"] == "image":
            async def switch():
                await asyncio.sleep(max(0.0, (end_sample / 16000) - 0.9))
                stop.set()
                await send_video(case["switch_to"], 4)
            switcher = asyncio.create_task(switch())
        n_msgs = len(self.msgs)
        times = await send_audio(pcm)
        k, off = divmod(end_sample, FRAME)
        t_end = times[min(k, len(times) - 1)] + off / 16.0       # client time the last voiced sample left
        stop.set()
        video.cancel()
        if case["kind"] == "image":
            switcher.cancel()
        # 3) find this question's answered turn (slow answers get up to 3 more seconds)
        traces = []
        for _ in range(30):
            await asyncio.sleep(0.1)
            traces = [m for m in self.msgs[n_msgs:] if m["type"] == "TurnTrace" and not m.get("cancelled")
                      and m.get("ttfab_ms") is not None]
            if traces:
                break
        if not traces:
            stops = [m.get("reason") for m in self.msgs[n_msgs:] if m["type"] == "stop"]
            heard = [m.get("text") for m in self.msgs[n_msgs:] if m["type"] == "transcript"]
            return {"ok": False, "case": case["q"], "kind": case["kind"],
                    "error": f"no answer (heard: {heard}, stops: {stops})"}
        tr = traces[-1]
        await asyncio.sleep(0.3)
        final = [m for m in self.msgs[n_msgs:] if m["type"] == "TurnTrace" and m["turn_id"] == tr["turn_id"]][-1]
        t_audio = self.audio_first.get(tr["turn_id"])
        return {"ok": True, "kind": case["kind"], "path": final["path"], "path_reason": final["path_reason"],
                "llm_backend": final.get("llm_backend"), "detail": final.get("detail"),
                "q": case["q"], "expected": case["a"], "transcript": final["transcript"],
                "answer": final["response"], "correct": correct(final["response"], case["a"]),
                "ttfab_client_ms": round(t_audio - t_end, 1) if t_audio else None,
                "ttfab_server_ms": final["ttfab_ms"], "stages_ms": final["stages_ms"],
                "speculative_restarts": sum(1 for m in self.msgs[n_msgs:] if m["type"] == "stop"
                                            and "speculative" in (m.get("reason") or ""))}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--image-share", type=float, default=0.12, help="share of scene changes made mid-question (image path)")
    ap.add_argument("--per-scene", type=int, default=3, help="questions asked about one view before it changes")
    ap.add_argument("--gap", type=float, default=3.0, help="seconds between runs (Groq free-tier pacing)")
    ap.add_argument("--wait-desc", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "ttfab_bench.json"))
    args = ap.parse_args()
    random.seed(args.seed)
    truth = json.loads((VISION / "truth.json").read_text())
    jpegs = {f["i"]: (VISION / "frames" / f"{f['i']:04d}.jpg").read_bytes() for f in truth["frames"]}
    text_cases, image_cases = build_cases(truth)
    # Realistic conversation: ~3 questions about the same view before the scene changes
    # (also keeps Groq's free-tier image budget for answers rather than re-describing).
    by_version: dict[int, list] = {}
    for c in text_cases:
        by_version.setdefault(c["version"], []).append(c)
    plan = []
    while len(plan) < args.runs:
        if random.random() < args.image_share:
            plan.append((random.choice(image_cases), VOICES[len(plan) % len(VOICES)]))
            continue
        group = by_version[random.choice(list(by_version))]
        for c in random.sample(group, min(args.per_scene, len(group))):
            if len(plan) < args.runs:
                plan.append((c, VOICES[len(plan) % len(VOICES)]))
    print(f"synthesising {len({(c['q'], v) for c, v in plan})} spoken questions (cached after the first time)...", flush=True)
    qaudio = {(c["q"], v): synth_question(c["q"], v) for c, v in plan}

    b = Bench(args.url)
    b.audio_seq = 0
    async with aiohttp.ClientSession() as http:
        ws = await http.ws_connect(args.url, max_msg_size=8 * 1024 * 1024)
        await ws.send_str(json.dumps({"type": "hello", "client": "ttfab_bench"}))
        reader = asyncio.create_task(b.reader(ws))
        results = []
        for r, (case, voice) in enumerate(plan):
            await ws.send_str(json.dumps({"type": "reset_history"}))
            res = await b.run_case(ws, case, jpegs, qaudio[(case["q"], voice)], args.wait_desc)
            results.append(res)
            if res["ok"]:
                print(f"[{r + 1:2d}/{args.runs}] {case['kind'][:3]}>{res['path']:5s} TTFAB {res['ttfab_client_ms']:6.0f} ms "
                      f"(server {res['ttfab_server_ms']:5.0f})  {'OK ' if res['correct'] else 'BAD'} "
                      f"Q: {res['q'][:42]!r} -> {res['answer'][:70]!r}", flush=True)
            else:
                print(f"[{r + 1:2d}/{args.runs}] FAILED {res['error']}", flush=True)
            await asyncio.sleep(args.gap)
        reader.cancel()
        await ws.close()

    ok = [r for r in results if r["ok"] and r["ttfab_client_ms"] is not None]
    summary = {}
    for name, rows in [("all", ok), ("text path", [r for r in ok if r["path"] == "text"]),
                       ("image path", [r for r in ok if r["path"] == "image"])]:
        if not rows:
            continue
        xs = [r["ttfab_client_ms"] for r in rows]
        st = {}
        for k in ["vad_endpoint", "asr", "llm_ttft", "first_phrase", "tts_first", "wait_commit_or_send"]:
            vals = [r["stages_ms"].get(k) for r in rows if r["stages_ms"].get(k) is not None]
            if vals:
                st[k] = round(statistics.median(vals), 1)
        summary[name] = {"n": len(rows), "mean": round(statistics.fmean(xs), 1), "p50": pct(xs, 50),
                         "p90": pct(xs, 90), "p95": pct(xs, 95), "min": min(xs), "max": max(xs),
                         "under_500": f"{sum(x < 500 for x in xs)}/{len(xs)}",
                         "accuracy": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
                         "median_stages_ms": st}
    out = {"runs": args.runs, "failed": len(results) - len(ok), "summary": summary, "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("\n================ TTFAB (client-measured, from the true end of speech) ================")
    for name, s in summary.items():
        print(f"{name:11s} n={s['n']:3d}  p50 {s['p50']:6.0f}  p90 {s['p90']:6.0f}  p95 {s['p95']:6.0f}  "
              f"mean {s['mean']:6.0f}  min {s['min']:5.0f}  max {s['max']:6.0f}  <500ms {s['under_500']:>6s}  "
              f"accuracy {s['accuracy']}")
        print(f"{'':11s} median stages: {s['median_stages_ms']}")
    from collections import Counter
    backends = Counter(str(r.get("llm_backend")) for r in out["results"] if r.get("ok"))
    print(f"answered by: {dict(backends)}")
    if any(b.startswith("gemini") for b in backends):
        print("  note: Gemini answers mean Groq was rate limited (see scripts/groq_check.py); those runs\n"
              "        measure the fallback, not the main path.")
    # where did slow first tokens come from? (network/provider vs. our own event loop)
    rows = []
    for r in out["results"]:
        st, det = r.get("stages_ms") or {}, r.get("detail") or {}
        if r.get("ok") and (st.get("llm_ttft") or 0) > 300:
            llm = det.get("llm") or {}
            rows.append((round(st["llm_ttft"]), det.get("hedged"), bool(det.get("hedge_won")), llm.get("lane"),
                         llm.get("headers_ms"), llm.get("groq_queue_ms"), det.get("loop_lag_max_ms")))
    if rows:
        print(f"slow first tokens (>300 ms): {len(rows)}  hedged {sum(1 for x in rows if x[1])}  "
              f"hedge won {sum(1 for x in rows if x[2])}")
        for x in rows:
            print(f"   llm_ttft {x[0]:5d}  hedged={x[1]!s:20.20s} won={x[2]!s:5s} lane={x[3]!s:6s} "
                  f"headers {x[4]!s:>7s} ms  groq queue {x[5]!s:>6s} ms  loop lag {x[6]!s:>6s} ms")


if __name__ == "__main__":
    asyncio.run(main())
