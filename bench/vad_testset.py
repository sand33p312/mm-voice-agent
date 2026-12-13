#!/usr/bin/env python3
"""Build labelled audio tracks for measuring VAD precision.

Each track is a 16 kHz mono "conversation": spoken questions separated by
silences, with distractors that must NOT trigger the VAD (keyboard clicks,
a notification beep, a door knock), under three noise conditions:

  clean      no background noise
  white20    white noise, speech at 20 dB SNR
  pink10     pink noise (fan / traffic-like), speech at 10 dB SNR
  afterpause clean speech with a distractor 250 ms after EVERY utterance, i.e.
             inside the pause window, where a false "resume" would glue two
             questions together (the hardest case for turn-taking)

Speech comes from Kokoro with several voices, including Hindi-accented
voices speaking English. Labels are exact: each spoken segment's first and
last sample above -45 dBFS (10 ms frames), placed at a known offset.

Output: bench/data/vad/<condition>.wav + <condition>.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "data" / "vad"
SR = 16000
RNG = np.random.default_rng(7)

PHRASES = [
    "What colour is the cup I am holding?",
    "Can you read the text on this page?",
    "How many fingers am I holding up?",
    "What is behind me?",
    "Is this a pen or a pencil?",
    "Describe what you see, please.",
    "Hmm, wait. What brand is this bottle?",
    "Tell me about the object on the left.",
    "Okay.",
    "Which of these two books is thicker, the red one or the blue one?",
    "What time does the clock on the wall show?",
    "Is the light on in the room?",
    "Yes.",
    "What am I wearing today?",
    "Can you see my phone, and what colour is its case?",
    "Read the first line of the note.",
]
VOICES = ["af_heart", "am_michael", "hf_alpha", "hm_omega", "bf_emma", "am_adam", "af_nicole", "bm_george"]


def tts_segments() -> list[np.ndarray]:
    from kokoro_onnx import Kokoro

    cache = OUT / "speech_cache.npz"
    if cache.exists():
        data = np.load(cache)
        return [data[f"s{i}"] for i in range(len(PHRASES))]
    model = ROOT / "models" / "kokoro-v1.0.fp16.onnx"
    if not model.exists():
        model = ROOT / "models" / "kokoro-v1.0.onnx"
    k = Kokoro(str(model), str(ROOT / "models" / "voices-v1.0.bin"))
    segs = []
    for i, text in enumerate(PHRASES):
        audio, sr = k.create(text, voice=VOICES[i % len(VOICES)], lang="en-us", speed=1.0)
        n = int(len(audio) * SR / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        segs.append(audio)
        print(f"  synthesised {i + 1}/{len(PHRASES)}: {text!r}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"s{i}": s for i, s in enumerate(segs)})
    return segs


def speech_bounds(x: np.ndarray, thresh_db: float = -45.0) -> tuple[int, int]:
    frame = SR // 100
    n = len(x) // frame
    rms = np.sqrt(np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    active = np.where(20 * np.log10(rms) > thresh_db)[0]
    return int(active[0] * frame), int((active[-1] + 1) * frame)


def distractors() -> list[tuple[str, np.ndarray]]:
    out = []
    # keyboard: 6 clicks, 4 ms broadband bursts, 120 ms apart
    click = np.zeros(int(0.8 * SR), np.float32)
    for j in range(6):
        s = int(j * 0.12 * SR)
        click[s:s + 64] = RNG.normal(0, 0.25, 64) * np.hanning(64)
    out.append(("keyboard", click))
    # notification beep: 880 Hz, 250 ms
    t = np.arange(int(0.25 * SR)) / SR
    out.append(("beep", (0.2 * np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))).astype(np.float32)))
    # door knock: 3 low thumps
    knock = np.zeros(int(0.7 * SR), np.float32)
    for j in range(3):
        s = int(j * 0.2 * SR)
        tt = np.arange(int(0.05 * SR)) / SR
        knock[s:s + len(tt)] = 0.5 * np.sin(2 * np.pi * 120 * tt) * np.exp(-tt * 60)
    out.append(("knock", knock))
    return out


def pink(n: int) -> np.ndarray:
    white = RNG.normal(0, 1, n)
    f = np.fft.rfft(white)
    f /= np.sqrt(np.arange(1, len(f) + 1))
    p = np.fft.irfft(f, n)
    return (p / np.std(p)).astype(np.float32)


def build(condition: str, segs: list[np.ndarray]) -> None:
    after = condition == "afterpause"
    track: list[np.ndarray] = [np.zeros(int(1.0 * SR), np.float32)]
    labels, distr = [], []
    cursor = len(track[0])
    dlist = distractors()
    for i, seg in enumerate(segs):
        seg = seg / (np.max(np.abs(seg)) + 1e-9) * 0.5
        s, e = speech_bounds(seg)
        labels.append({"start_ms": (cursor + s) / 16, "end_ms": (cursor + e) / 16, "text": PHRASES[i]})
        track.append(seg)
        cursor += len(seg)
        gap = np.zeros(int(RNG.uniform(1.2, 2.2) * SR), np.float32)
        if after or i % 3 == 1:   # distractor: mid-gap every third gap, or right after speech
            name, d = dlist[i % len(dlist)] if after else dlist[(i // 3) % len(dlist)]
            at = (len(seg) - e) + int(0.25 * SR) if after else (len(gap) - len(d)) // 2
            gap[at:at + len(d)] += d * (2.0 if after else 1.0)   # louder in the stress test
            distr.append({"name": name, "start_ms": (cursor + at) / 16, "end_ms": (cursor + at + len(d)) / 16})
        track.append(gap)
        cursor += len(gap)
    x = np.concatenate(track)
    if condition not in ("clean", "afterpause"):
        speech_power = np.mean(np.concatenate([seg / (np.max(np.abs(seg)) + 1e-9) * 0.5 for seg in segs]) ** 2)
        snr_db = 20.0 if condition == "white20" else 10.0
        noise = RNG.normal(0, 1, len(x)).astype(np.float32) if condition == "white20" else pink(len(x))
        noise *= np.sqrt(speech_power / 10 ** (snr_db / 10)) / (np.std(noise) + 1e-9)
        x = x + noise
    x = np.clip(x, -1, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    sf.write(OUT / f"{condition}.wav", x, SR, subtype="PCM_16")
    (OUT / f"{condition}.json").write_text(json.dumps(
        {"condition": condition, "duration_ms": len(x) / 16, "speech": labels, "distractors": distr}, indent=1))
    print(f"  {condition}: {len(x) / SR:.1f} s, {len(labels)} utterances, {len(distr)} distractors")


def main() -> None:
    segs = tts_segments()
    for cond in ["clean", "white20", "pink10", "afterpause"]:
        build(cond, segs)


if __name__ == "__main__":
    main()
