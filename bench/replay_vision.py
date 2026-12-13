#!/usr/bin/env python3
"""Replay a recorded session's camera frames through the keyframe selector
(real timestamps), summarise the decisions and save a contact sheet of the
chosen keyframes for visual review. Use it to tune on REAL webcam footage.

    python bench/replay_vision.py recordings/<dir>
    python bench/replay_vision.py recordings/<dir> --settle-floor-mult 3 --max-changing-s 3
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.vision import KeyframeSelector, SelectorParams, analyse_jpeg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    for name, default in vars(SelectorParams()).items():
        ap.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    ap.add_argument("--sheet", help="contact sheet path (default <rec>/keyframes.jpg)")
    args = ap.parse_args()
    rec = Path(args.rec)
    params = SelectorParams(**{k: getattr(args, k) for k in vars(SelectorParams())})
    rows = list(csv.DictReader(open(rec / "frames.csv")))
    sel = KeyframeSelector(params)
    picks, reasons, states, floors = [], Counter(), Counter(), []
    t0 = float(rows[0]["server_ms"])
    for r in rows:
        jpeg = (rec / "frames" / f"{int(r['idx']):05d}.jpg").read_bytes()
        t = (float(r["server_ms"]) - t0) / 1000
        dec, chosen = sel.push(t, analyse_jpeg(jpeg)[0], (t, jpeg))
        states[sel.state] += 1
        floors.append(sel.noise)
        if dec.keyframe:
            picks.append((chosen[0], dec.reason, dec.d_key, chosen[1]))
            reasons[dec.reason] += 1
        elif dec.reason in ("transient", "restored"):
            reasons[dec.reason] += 1
    n = len(rows)
    print(f"{n} frames over {(float(rows[-1]['server_ms']) - t0) / 1000:.1f} s -> {len(picks)} keyframes "
          f"({100 * (1 - len(picks) / n):.1f}% saved)")
    print(f"decisions: {dict(reasons)}   time in state: "
          f"{ {k: f'{100 * v / n:.0f}%' for k, v in states.items()} }   motion floor median {np.median(floors):.2f}")
    for t, reason, dk, _ in picks:
        print(f"   {t:6.1f}s  {reason:10s} change {dk}")
    # contact sheet
    cols, w, h = 6, 214, 160
    sheet = Image.new("RGB", (cols * w, max(1, -(-len(picks) // cols)) * (h + 18)), (20, 20, 24))
    d = ImageDraw.Draw(sheet)
    for k, (t, reason, dk, jpeg) in enumerate(picks):
        im = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((w - 4, h - 4))
        x, y = (k % cols) * w, (k // cols) * (h + 18)
        sheet.paste(im, (x + 2, y + 2))
        d.text((x + 4, y + h), f"{t:5.1f}s {reason} {dk:.0f}", fill=(230, 230, 230))
    out = Path(args.sheet) if args.sheet else rec / "keyframes.jpg"
    sheet.save(out, quality=85)
    print("contact sheet ->", out)


if __name__ == "__main__":
    main()
