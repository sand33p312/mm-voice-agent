#!/usr/bin/env python3
"""Score Phase 2 frame selection on the scripted clip (bench/vision_testset.py).

Runs the production code path (saccade.vision.analyse_jpeg + KeyframeSelector)
on every frame and compares it with two baselines that send frames on a clock:
  uniform@K   the SAME number of frames as Saccade picked, evenly spaced
  1 fps       a common "just sample it" default

Metrics
  frames sent         frames that would go to the VLM (each ~2,048 image tokens on Groq)
  scene recall        real scene changes for which a clean (not mid-motion) frame of the new
                      state was sent before the next change
  gesture caught      the waving gesture appears in at least one sent frame
  latency             time from a change finishing to its keyframe being chosen
  decoy frames        frames sent although nothing new happened (shake, lighting, hand pass, noise)
  blurred picks       sent frames caught mid-motion (useless to a VLM)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.vision import KeyframeSelector, SelectorParams, analyse_jpeg  # noqa: E402

DATA = ROOT / "bench" / "data" / "vision"
TOKENS_PER_IMAGE = 2048


def load():
    truth = json.loads((DATA / "truth.json").read_text())
    frames = [(DATA / "frames" / f"{f['i']:04d}.jpg").read_bytes() for f in truth["frames"]]
    return truth, frames


def score(picks: list[int], truth: dict, decided: dict[int, float] | None = None) -> dict:
    """picks: frame indices sent to the VLM."""
    fr = truth["frames"]
    versions = truth["versions"]
    wave = next(e for e in truth["events"] if e[0] == "waving")
    captured, latency = 0, []
    for k, v in enumerate(versions):
        end = versions[k + 1]["start_s"] if k + 1 < len(versions) else truth["duration_s"]
        clean = [i for i in picks if fr[i]["version"] == v["version"] and not fr[i]["moving"]]
        if clean:
            captured += 1
            first = min(clean)
            t_dec = decided.get(first, fr[first]["t"]) if decided else fr[first]["t"]
            if k > 0:
                latency.append(max(0.0, t_dec - v["start_s"]))
    gesture = any(wave[1] <= fr[i]["t"] < wave[1] + wave[2] for i in picks)
    blurred = sum(1 for i in picks if fr[i]["moving"] and fr[i]["event"] != "waving")
    # decoy picks: a frame whose scene version was already covered by an earlier pick, outside the gesture
    seen, decoy = set(), 0
    for i in sorted(picks):
        v = fr[i]["version"]
        in_wave = wave[1] <= fr[i]["t"] < wave[1] + wave[2] + 1.0
        if v in seen and not in_wave and not fr[i]["moving"]:
            decoy += 1
        seen.add(v)
    return {"frames_sent": len(picks), "scene_recall": round(captured / len(versions), 3),
            "captured": f"{captured}/{len(versions)}", "gesture_caught": gesture, "decoy_frames": decoy,
            "blurred_picks": blurred, "latency_s_median": round(float(np.median(latency)), 2) if latency else None,
            "latency_s_max": round(float(np.max(latency)), 2) if latency else None,
            "image_tokens": len(picks) * TOKENS_PER_IMAGE}


def run_saccade(truth, frames, params: SelectorParams, verbose=False):
    sel = KeyframeSelector(params)
    picks, decided, log = [], {}, []
    cost = []
    for f, jpeg in zip(truth["frames"], frames):
        t0 = time.perf_counter()
        feats, _ = analyse_jpeg(jpeg)
        dec, payload = sel.push(f["t"], feats, f["i"])
        cost.append((time.perf_counter() - t0) * 1000)
        if dec.keyframe:
            picks.append(payload)
            decided[payload] = dec.t
            log.append((f["t"], dec.reason, payload, truth["frames"][payload]["version"], dec.d_key))
        elif dec.reason in ("transient", "restored"):
            log.append((f["t"], dec.reason + " (no frame sent)", dec.restored_to, None, dec.d_key))
    if verbose:
        for t, reason, i, v, dk in log:
            print(f"    t={t:5.1f}s  {reason:18s} frame={i}  version={v}  d_key={dk}")
    return picks, decided, sel, float(np.mean(cost))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--data", help="clip directory (default bench/data/vision)")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "vision_eval.json"))
    args = ap.parse_args()
    global DATA
    if args.data:
        DATA = Path(args.data)
    if not (DATA / "truth.json").exists():
        sys.exit("no test clip: run  python bench/vision_testset.py  first")
    truth, frames = load()
    n = len(frames)
    picks, decided, sel, cost_ms = run_saccade(truth, frames, SelectorParams(), args.verbose)
    k = len(picks)
    uniform = [round(x) for x in np.linspace(0, n - 1, k)]
    one_fps = list(range(0, n, truth["fps"]))
    rows = {"saccade": score(picks, truth, decided), f"uniform@{k}": score(uniform, truth),
            "1 fps": score(one_fps, truth), "every frame (5 fps)": score(list(range(n)), truth)}
    out = {"frames_total": n, "analysis_ms_per_frame": round(cost_ms, 2), "selector_stats": sel.stats,
           "results": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"\n{n} frames ({truth['duration_s']:.0f} s at {truth['fps']} fps), "
          f"{len(truth['versions'])} scene states, analysis {cost_ms:.2f} ms/frame\n")
    hdr = (f"{'method':20s} {'sent':>5s} {'saved':>6s} {'recall':>7s} {'gesture':>8s} {'decoys':>7s} "
           f"{'blurred':>8s} {'lat.med':>8s} {'lat.max':>8s} {'img tokens':>11s}")
    print(hdr)
    print("-" * len(hdr))
    for name, r in rows.items():
        print(f"{name:20s} {r['frames_sent']:5d} {100 * (1 - r['frames_sent'] / n):5.1f}% {r['scene_recall']:7.2f} "
              f"{'yes' if r['gesture_caught'] else 'no':>8s} {r['decoy_frames']:7d} {r['blurred_picks']:8d} "
              f"{str(r['latency_s_median']):>8s} {str(r['latency_s_max']):>8s} {r['image_tokens']:11,d}")
    print(f"\nselector: {sel.stats}   -> {args.out}")


if __name__ == "__main__":
    main()
