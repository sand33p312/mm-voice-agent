#!/usr/bin/env python3
"""Scripted webcam clip with exact ground truth, for Phase 2.

82 s at 5 fps, 640x480 JPEG (quality 0.7, like the browser). A desk scene where
a "hand" changes things. Some changes are real information, some are decoys:

  real events (new information)            decoys (must NOT cost a VLM call)
  - red ball brought in                    - camera shake
  - sticky note text changed               - lighting / auto-exposure change
  - mug swapped blue -> green              - a hand passing through, nothing changed
  - book taken away                        - low-light sensor noise
  - phone held up, then put away
  - user waves (continuous motion)
  - small card "42" appears
  - three fingers held up, then lowered

Ground truth per frame: scene `version` (increments when a real change has
finished), `moving` (hand or camera in motion), and the facts true for that
version, with question/answer pairs reused by the Phase 3 accuracy eval.

Output: bench/data/vision/frames/NNNN.jpg + truth.json
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "data" / "vision"
W, H, FPS, DUR = 640, 480, 5, 82.0
RNG = np.random.default_rng(11)


def font(size: int):
    for cand in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if Path(cand).exists():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


F_NOTE, F_BOOK, F_SMALL = font(26), font(20), font(30)

# ---------------------------------------------------------------- timeline
# (name, start_s, duration_s, kind)  kind: real | decoy
EVENTS = [
    ("ball_in", 6.0, 1.6, "real"),
    ("shake", 12.0, 0.8, "decoy"),
    ("lighting", 16.0, 2.0, "decoy"),
    ("note_text", 22.0, 1.8, "real"),
    ("hand_pass", 28.0, 1.0, "decoy"),
    ("mug_green", 33.0, 1.4, "real"),
    ("book_out", 39.0, 1.6, "real"),
    ("phone_up", 45.0, 0.8, "real"),
    ("phone_down", 50.0, 0.8, "real"),
    ("waving", 55.0, 4.0, "real"),
    ("card_42", 62.0, 1.2, "real"),
    ("fingers_up", 68.0, 0.8, "real"),
    ("fingers_down", 71.5, 0.8, "real"),
    ("low_light_noise", 76.0, 3.0, "decoy"),
]


def scene_at(t: float) -> dict:
    """Semantic state: which changes have COMPLETED by time t."""
    done = {name for name, s, d, _ in EVENTS if t >= s + d}
    return {
        "ball": "ball_in" in done,
        "note": "CALL MOM" if "note_text" in done else "BUY MILK",
        "mug": "green" if "mug_green" in done else "blue",
        "book": "book_out" not in done,
        "phone": "phone_up" in done and "phone_down" not in done,
        "card": "card_42" in done,
        "fingers": 3 if ("fingers_up" in done and "fingers_down" not in done) else 0,
    }


def facts(s: dict) -> list[dict]:
    qa = [{"q": "What colour is the mug?", "a": [s["mug"]]},
          {"q": "What does the yellow sticky note say?", "a": [s["note"].lower()]},
          {"q": "Is there a red ball on the desk?", "a": ["yes" if s["ball"] else "no"]},
          {"q": "Is there a book on the desk?", "a": ["yes" if s["book"] else "no"]}]
    if s["phone"]:
        qa.append({"q": "What am I holding up?", "a": ["phone"]})
    if s["card"]:
        qa.append({"q": "What number is on the small white card?", "a": ["42", "forty-two", "forty two"]})
    if s["fingers"]:
        qa.append({"q": "How many fingers am I holding up?", "a": ["3", "three"]})
    return qa


# ---------------------------------------------------------------- drawing
def background() -> Image.Image:
    yy = np.linspace(0, 1, H)[:, None]
    wall = np.stack([180 - 30 * yy, 170 - 25 * yy, 160 - 20 * yy], -1) * np.ones((1, W, 1))
    desk_top = int(H * 0.55)
    wall[desk_top:] = np.array([120, 88, 60])
    tex = RNG.normal(0, 6, (H, W, 1))
    img = Image.fromarray(np.clip(wall + tex, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.rectangle((40, 40, 220, 200), fill=(90, 110, 140), outline=(60, 60, 60), width=4)   # picture on wall
    d.rectangle((470, 60, 600, 230), fill=(200, 200, 190), outline=(120, 120, 110), width=3)  # window
    d.line((535, 60, 535, 230), fill=(120, 120, 110), width=3)
    return img


BG = background()


def hand(d: ImageDraw.ImageDraw, x: float, y: float, fingers: int = 0) -> None:
    skin = (214, 170, 140)
    d.ellipse((x - 45, y - 55, x + 45, y + 55), fill=skin)
    d.rectangle((x - 30, y + 40, x + 30, y + 160), fill=(60, 70, 120))     # sleeve
    for i in range(fingers):
        fx = x - 30 + i * 22
        d.rounded_rectangle((fx, y - 120, fx + 16, y - 45), radius=8, fill=skin)


def draw_scene(s: dict, t: float) -> Image.Image:
    img = BG.copy()
    d = ImageDraw.Draw(img)
    if s["book"]:                                                         # a closed book lying flat: cover + page block
        d.rectangle((62, 336, 232, 348), fill=(238, 232, 214))               # pages
        for yy in range(338, 348, 3):
            d.line((66, yy, 228, yy), fill=(200, 192, 170))
        d.rectangle((60, 298, 230, 338), fill=(150, 30, 40))                 # cover
        d.rectangle((60, 298, 72, 348), fill=(120, 20, 30))                  # spine
        d.text((82, 306), "PHYSICS", fill=(240, 220, 180), font=F_BOOK)
    mug = (40, 90, 200) if s["mug"] == "blue" else (40, 160, 70)
    d.rectangle((300, 250, 370, 340), fill=mug)
    d.ellipse((360, 270, 400, 320), outline=mug, width=9)
    d.rectangle((250, 120, 420, 200), fill=(250, 225, 80))                  # sticky note on wall
    d.text((265, 145), s["note"], fill=(30, 30, 30), font=F_NOTE)
    if s["ball"]:                                                         # shaded sphere with highlight and shadow
        d.ellipse((462, 342, 532, 356), fill=(80, 58, 40))                   # contact shadow on the desk
        for k in range(18):
            r = 35 - k * 1.6
            c = (int(150 + k * 5), int(25 + k * 2), int(25 + k * 2))
            cx, cy = 495 - k * 0.6, 315 - k * 0.6
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
        d.ellipse((478, 296, 492, 308), fill=(250, 200, 200))                 # specular highlight
    if s["card"]:
        d.rectangle((40, 400, 120, 450), fill=(245, 245, 245))
        d.text((60, 405), "42", fill=(10, 10, 10), font=F_SMALL)
    if s["phone"]:
        hand(d, 320, 330)
        d.rounded_rectangle((285, 190, 355, 320), radius=10, fill=(25, 25, 30))
    if s["fingers"]:
        hand(d, 330, 330, fingers=s["fingers"])
    return img


def frame_at(t: float) -> tuple[Image.Image, bool, str]:
    s = scene_at(t)
    active = [(n, st, du) for n, st, du, _ in EVENTS if st <= t < st + du]
    name = active[0][0] if active else ""
    img = draw_scene(s, t)
    moving = False
    if name in ("ball_in", "note_text", "hand_pass", "mug_green", "book_out", "card_42"):
        st, du = active[0][1], active[0][2]
        u = (t - st) / du                                           # 0..1 in, then out
        target = {"ball_in": (495, 315), "note_text": (335, 160), "hand_pass": (320, 260),
                  "mug_green": (335, 295), "book_out": (145, 320), "card_42": (80, 425)}[name]
        x = W + 60 + (target[0] - W - 60) * (1 - abs(1 - 2 * u))   # slide in from the right and back out
        y = target[1] + 30
        blur_frames = []
        for k in range(4):                                         # motion blur: 4 sub-frames
            sub = img.copy()
            dx = (k - 1.5) * 18
            hand(ImageDraw.Draw(sub), x + dx, y)
            blur_frames.append(np.asarray(sub, np.float32))
        img = Image.fromarray(np.mean(blur_frames, 0).astype(np.uint8))
        moving = True
    elif name in ("phone_up", "phone_down", "fingers_up", "fingers_down"):
        img = img.filter(ImageFilter.GaussianBlur(3))               # hand moving into / out of pose
        moving = True
    elif name == "waving":
        x = 330 + 110 * math.sin((t - 55.0) * 2 * math.pi * 1.2)
        sub = [np.asarray(img, np.float32)]
        for k in range(3):
            c = img.copy()
            hand(ImageDraw.Draw(c), x + (k - 1) * 25, 260)
            sub.append(np.asarray(c, np.float32))
        img = Image.fromarray(np.mean(sub[1:], 0).astype(np.uint8))
        moving = True
    elif name == "shake":
        dx, dy = RNG.integers(-14, 15, 2)
        img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.BILINEAR)
        moving = True
    # global effects
    a = np.asarray(img, np.float32)
    if t >= 16.0:                                                  # lighting drop, then stays
        a *= 1.0 - 0.25 * min(1.0, (t - 16.0) / 2.0)
    noise_sigma = 3.0 + (9.0 if 76.0 <= t < 79.0 else 0.0)
    a += RNG.normal(0, noise_sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), moving, name


def jitter_events(seed: int) -> None:
    """Variant clips: same story, different timing (+-1 s) and different noise."""
    global EVENTS, RNG
    if seed == 0:
        return
    r = np.random.default_rng(seed)
    RNG = np.random.default_rng(1000 + seed)
    EVENTS = [(n, round(st + float(r.uniform(-1.0, 1.0)), 2), du, k) for n, st, du, k in EVENTS]


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="0 = the reference clip; others jitter timing and noise")
    args = ap.parse_args()
    global OUT
    if args.seed:
        OUT = OUT.parent / f"vision_seed{args.seed}"
    jitter_events(args.seed)
    frames_dir = OUT / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    truth = []
    versions, last_key = [], None
    n = int(DUR * FPS)
    for i in range(n):
        t = i / FPS
        img, moving, name = frame_at(t)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        (frames_dir / f"{i:04d}.jpg").write_bytes(buf.getvalue())
        s = scene_at(t)
        key = json.dumps(s, sort_keys=True)
        if key != last_key:
            versions.append({"version": len(versions), "start_s": t, "state": s, "qa": facts(s)})
            last_key = key
        truth.append({"i": i, "t": t, "version": len(versions) - 1, "moving": moving, "event": name})
    # "waving" is real information (the user is gesturing) though the desk does not change
    meta = {"fps": FPS, "width": W, "height": H, "duration_s": DUR, "events": EVENTS,
            "versions": versions, "frames": truth}
    (OUT / "truth.json").write_text(json.dumps(meta, indent=1))
    print(f"  {n} frames, {len(versions)} scene versions, {sum(e[3] == 'decoy' for e in EVENTS)} decoy events -> {OUT}")


if __name__ == "__main__":
    main()
