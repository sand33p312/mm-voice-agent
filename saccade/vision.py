"""Phase 2: dynamic visual buffering ("saccades").

The camera sends ~5 fps. Almost all of those frames repeat what the model has
already seen. This module decides which frames carry new information and keeps
those, pre-encoded and ready, in a small ring buffer.

Per frame (~2 ms on CPU, JPEG decoded straight to a small size in YCbCr):
  * a 64x48 thumbnail: luminance normalised for mean and contrast, chroma
    divided by mean luminance, so auto-exposure and lighting changes cancel
  * differences are scored on a grid of 48 blocks (8x8) and summarised by the
    2 MOST-changed blocks: a small local change (a card, a colour swap)
    concentrates in a few blocks, while noise and exposure spread thinly
  * `d_prev`  block score vs the previous frame             -> is anything moving?
  * `d_key`   block score vs the last keyframe, after removing the best
              +-2 px global shift (camera shake)             -> is this NEW content?
  * `sharp`   variance of the Laplacian at 160x120           -> motion-blur detector

Policy (a small state machine, "saccade then fixate"):
  STABLE    nothing new. If d_key rises above an adaptive threshold -> CHANGING.
  CHANGING  something is moving. Wait until motion settles (d_prev low for
            `settle_frames`), then take the SHARPEST frame of the settled
            window as the keyframe, but only if it still differs from the last
            keyframe (a hand passing through and leaving is a transient and is
            rejected). If motion never settles (continuous waving) a keyframe is
            forced every `max_changing_s` so the scene description cannot go stale.
  Thresholds adapt to the feed's own motion floor (a low percentile of recent
  frame-to-frame change), so a person who is talking and shifting slightly is
  "still", while picking something up is "moving".

Everything here is synchronous and pure (no I/O), so it is unit-tested and
benchmarked offline (bench/vision_eval.py) on exactly the production code.
"""
from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

THUMB_W, THUMB_H = 64, 48
SHARP_W, SHARP_H = 160, 120
BLOCK = 8                      # 64x48 thumbnail -> 8x6 = 48 blocks


@dataclass
class FrameFeatures:
    y: np.ndarray           # float32 (48, 64): luminance, mean/contrast normalised (exposure invariant)
    c: np.ndarray           # float32 (48, 64, 2): chroma divided by mean luminance (exposure invariant)
    sharp: float            # Laplacian variance at 160x120 (motion-blur detector)
    brightness: float


def _blur3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2), mode="edge")
    h, w = a.shape[:2]
    return sum(p[i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9.0


def analyse_jpeg(jpeg: bytes) -> tuple[FrameFeatures, None]:
    """Decode a JPEG at reduced size (libjpeg DCT scaling, YCbCr: no colour
    conversion) and compute features. ~1 to 2 ms per 640x480 frame."""
    img = Image.open(io.BytesIO(jpeg))
    img.draft("YCbCr", (SHARP_W * 2, SHARP_H * 2))
    ycc = img.convert("YCbCr")
    small = np.asarray(ycc.resize((SHARP_W, SHARP_H), Image.BILINEAR), dtype=np.float32)
    lum = small[..., 0]
    lap = lum[1:-1, 1:-1] * 4 - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:]
    sharp = float(lap.var())
    t = _blur3(np.asarray(ycc.resize((THUMB_W, THUMB_H), Image.BILINEAR), dtype=np.float32))
    y = t[..., 0]
    mean = float(y.mean())
    # Exposure/lighting scales Y and (C-128) by the same factor, so dividing by the
    # frame's own contrast and brightness cancels it exactly. The floors only stop
    # near-black or textureless frames from amplifying sensor noise.
    y = (y - mean) / max(float(y.std()), 6.0) * 32.0
    c = (t[..., 1:] - 128.0) / max(mean, 24.0) * 128.0
    return FrameFeatures(y=y, c=c, sharp=sharp, brightness=mean), None


def block_diff(a: FrameFeatures, b: FrameFeatures, max_shift: int = 0) -> tuple[float, float]:
    """(score, median) where score = mean of the 2 most-changed 8x8 blocks.

    Local changes (a small card, a colour swap) concentrate in a few blocks;
    global effects (noise, exposure) spread thinly over all of them. With
    max_shift > 0 the best global translation is removed first (camera shake).
    """
    h, w = a.y.shape
    m = max_shift
    dy = dx = 0
    if m:
        best = 1e18
        core = b.y[m:h - m, m:w - m]
        for sy in range(-m, m + 1):
            for sx in range(-m, m + 1):
                d = float(np.mean(np.abs(a.y[m + sy:h - m + sy, m + sx:w - m + sx] - core)))
                if d < best:
                    best, dy, dx = d, sy, sx
    ay = a.y[m + dy:h - m + dy, m + dx:w - m + dx]
    ac = a.c[m + dy:h - m + dy, m + dx:w - m + dx]
    d = np.abs(ay - b.y[m:h - m, m:w - m]) + 0.5 * np.abs(ac - b.c[m:h - m, m:w - m]).sum(-1)
    hh, ww = (d.shape[0] // BLOCK) * BLOCK, (d.shape[1] // BLOCK) * BLOCK
    blocks = d[:hh, :ww].reshape(hh // BLOCK, BLOCK, ww // BLOCK, BLOCK).mean(axis=(1, 3)).ravel()
    top = np.sort(blocks)[-2:]
    return float(top.mean()), float(np.median(blocks))


@dataclass
class SelectorParams:
    change_base: float = 3.0          # min d_key (top-2 block score) to call it a change
    change_noise_mult: float = 5.0    # ... or this many times the camera noise floor
    settle_base: float = 1.5          # d_prev below this (or 2.5x noise) = not moving
    shake_tolerance_px: int = 2       # thumbnail px (= +-20 px at 640x480) ignored as camera shake
    settle_frames: int = 2            # consecutive settled frames needed
    max_changing_s: float = 3.0       # force a keyframe during continuous motion (tuned on real M1 footage)
    min_interval_s: float = 0.6       # never two keyframes closer than this
    heartbeat_s: float = 30.0         # refresh a static scene this often (lighting drift etc.)
    settle_floor_mult: float = 2.5    # "not moving" = d_prev below this many times the motion floor
    floor_percentile: float = 25.0    # motion floor = this percentile of the last `floor_window` d_prev values
    floor_window: int = 50            # 10 s at 5 fps
    warmup_min_frames: int = 5        # webcams auto-adjust exposure/white balance for ~1 s after opening
    warmup_max_s: float = 3.0         # take the first keyframe by then regardless


@dataclass
class Decision:
    """Returned for every frame: why it was or was not chosen (for the HUD and the eval)."""
    t: float
    state: str
    d_prev: float
    d_key: float
    sharp: float
    keyframe: bool = False
    reason: str = ""
    chosen_t: float | None = None     # timestamp of the frame chosen (may be an earlier, sharper one)
    restored_to: object | None = None # "restored": scene went back to this earlier stable keyframe


class KeyframeSelector:
    STABLE, CHANGING = "stable", "changing"

    def __init__(self, params: SelectorParams | None = None) -> None:
        self.p = params or SelectorParams()
        self.state = self.STABLE
        self.key: FrameFeatures | None = None
        self.key_t = -1e9
        self.stable_key: FrameFeatures | None = None     # last keyframe taken while NOT in motion
        self.stable_payload = None
        self.prev: FrameFeatures | None = None
        self.noise = 0.4                 # camera motion floor (see _update_motion_floor)
        self._first_t: float | None = None
        self._warm: deque = deque(maxlen=10)
        self._dprev_hist: deque = deque(maxlen=self.p.floor_window)
        self._settled = 0
        self._change_start = 0.0
        self._window: deque = deque(maxlen=12)   # (t, features, payload) during CHANGING
        self.stats = {"frames": 0, "keyframes": 0, "transients_rejected": 0, "forced": 0}

    @property
    def change_thresh(self) -> float:
        return max(self.p.change_base, self.p.change_noise_mult * self.noise)

    @property
    def settle_thresh(self) -> float:
        return max(self.p.settle_base, self.p.settle_floor_mult * self.noise)

    def _update_motion_floor(self, d_prev: float) -> None:
        """The 'noise' level is the camera's usual frame-to-frame motion: a low
        percentile of recent d_prev, measured in EVERY state. A person sitting in
        front of a webcam is never perfectly still, so a fixed "not moving"
        threshold would see motion all the time (found on a real M1 session)."""
        self._dprev_hist.append(d_prev)
        if len(self._dprev_hist) >= 5:
            self.noise = float(np.clip(np.percentile(self._dprev_hist, self.p.floor_percentile), 0.2, 8.0))

    def push(self, t_s: float, f: FrameFeatures, payload=None) -> tuple[Decision, object | None]:
        """Feed one frame (t in seconds). Returns (decision, payload of the chosen keyframe or None)."""
        self.stats["frames"] += 1
        d_prev = block_diff(f, self.prev)[0] if self.prev is not None else 0.0
        self.prev = f
        if self.key is not None:
            self._update_motion_floor(d_prev)
        if self.key is None:
            # Warm-up: wait until the camera has settled (exposure, white balance) so
            # the first keyframe is not stale a second later (found on real M1 footage).
            if self._first_t is None:
                self._first_t = t_s
            self._warm.append(d_prev)
            self._update_motion_floor(d_prev) if len(self._warm) > 1 else None
            calm = len(self._warm) >= 3 and max(list(self._warm)[-2:]) < 2 * self.p.settle_base
            if (self.stats["frames"] >= self.p.warmup_min_frames and calm) or t_s - self._first_t >= self.p.warmup_max_s:
                return self._take(t_s, f, payload, "initial", d_prev, 0.0)
            return Decision(t=t_s, state="warmup", d_prev=round(d_prev, 2), d_key=0.0, sharp=round(f.sharp, 1)), None
        d_key = block_diff(f, self.key, self.p.shake_tolerance_px)[0]
        dec = Decision(t=t_s, state=self.state, d_prev=round(d_prev, 2), d_key=round(d_key, 2), sharp=round(f.sharp, 1))

        if self.state == self.STABLE:
            # A change must come WITH motion (something was moved / appeared). Slow drift
            # (posture, light) creeps up d_key with no motion: absorbed, and the heartbeat
            # refreshes it eventually. A very large jump counts even without seen motion.
            moving_now = d_prev >= self.settle_thresh
            if d_key >= self.change_thresh and (moving_now or d_key >= 2 * self.change_thresh):
                self.state = self.CHANGING
                self._change_start = t_s
                self._settled = 0
                self._window.clear()
                self._window.append((t_s, f, payload))
                dec.state = self.CHANGING
                return dec, None
            if t_s - self.key_t >= self.p.heartbeat_s:
                return self._take(t_s, f, payload, "heartbeat", d_prev, d_key)
            return dec, None

        # CHANGING
        self._window.append((t_s, f, payload))
        moving = d_prev >= self.settle_thresh
        self._settled = 0 if moving else self._settled + 1
        if self._settled >= self.p.settle_frames:
            settled = list(self._window)[-self.p.settle_frames:]
            ct, cf, cp = max(settled, key=lambda x: x[1].sharp)
            self.state = self.STABLE
            self._window.clear()
            if (self.key is not self.stable_key and self.stable_key is not None
                    and block_diff(cf, self.stable_key, self.p.shake_tolerance_px)[0] < self.change_thresh):
                # motion ended and the scene is back to the last stable keyframe
                # (e.g. the user waved, then lowered the hand): reuse it, no VLM call
                self.key = self.stable_key
                self.stats["restored"] = self.stats.get("restored", 0) + 1
                dec.reason, dec.restored_to = "restored", self.stable_payload
                return dec, None
            if block_diff(cf, self.key, self.p.shake_tolerance_px)[0] < self.change_thresh:
                self.stats["transients_rejected"] += 1         # e.g. a hand passed and left
                dec.reason = "transient"
                return dec, None
            if t_s - self.key_t < self.p.min_interval_s:
                return dec, None
            return self._take(ct, cf, cp, "settled", d_prev, d_key, decision_t=t_s)
        if t_s - self._change_start >= self.p.max_changing_s and t_s - self.key_t >= self.p.max_changing_s:
            ct, cf, cp = max(self._window, key=lambda x: x[1].sharp)
            self.stats["forced"] += 1
            self._change_start = t_s
            return self._take(ct, cf, cp, "in_motion", d_prev, d_key, decision_t=t_s, keep_state=True)
        return dec, None

    def _take(self, t_s, f, payload, reason, d_prev, d_key, decision_t=None, keep_state=False):
        self.key, self.key_t = f, (decision_t if decision_t is not None else t_s)
        if reason != "in_motion":
            self.stable_key, self.stable_payload = f, payload
        if not keep_state:
            self.state = self.STABLE
        self.stats["keyframes"] += 1
        dec = Decision(t=decision_t if decision_t is not None else t_s, state=self.state, d_prev=round(d_prev, 2),
                       d_key=round(d_key, 2), sharp=round(f.sharp, 1), keyframe=True, reason=reason, chosen_t=t_s)
        return dec, payload


@dataclass
class Keyframe:
    id: int
    t: float                 # server ms when the chosen frame arrived
    decided_t: float         # server ms when it was chosen (>= t)
    reason: str
    jpeg: bytes              # pre-encoded for the VLM (long side `vlm_size`)
    thumb_jpeg: bytes        # small, for the HUD
    width: int
    height: int
    sharp: float
    d_key: float
    description: str | None = None
    described_t: float | None = None
    meta: dict = field(default_factory=dict)


def encode_for_vlm(jpeg: bytes, long_side: int, quality: int = 82) -> tuple[bytes, int, int]:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    s = long_side / max(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), img.size[0], img.size[1]


def thumbnail_jpeg(jpeg: bytes, width: int = 160) -> bytes:
    img = Image.open(io.BytesIO(jpeg))
    img.draft("RGB", (width * 2, width * 2))
    img = img.convert("RGB")
    img.thumbnail((width, width), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    return buf.getvalue()
