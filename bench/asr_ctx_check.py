"""How short can Whisper's encoder window be on this Mac without losing accuracy?

Whisper pads every input to 30 s, so a 2 s question costs as much as 30 s of speech. This sweeps
the encoder window (30 s, 15, 10, 8, 6, 4 s, and only-the-audio) over every spoken question in
the VAD test set (clean, pink noise 10 dB, white noise 20 dB, distractor sounds), cut the way the
live segmenter cuts it (320 ms pre-roll, 64 ms after the end). Reports word error rate, empty
transcripts and median time, and writes the smallest window whose accuracy matches the full
window (WER within 0.5 points, no extra empty transcripts) to bench/results/asr_ctx.txt, which
scripts/run_phase3.sh passes to the server.

    python bench/asr_ctx_check.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from saccade.asr import WhisperMLX  # noqa: E402

WINDOWS = ["full", "15", "10", "8", "6", "4", "short"]


def norm(s: str) -> list[str]:
    s = s.lower().replace("colour", "color").replace("grey", "gray")
    return re.sub(r"[^a-z0-9 ]", " ", s).split()


def edits(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
    return d[len(hyp)]


def main() -> int:
    cases = []
    for cond in ["clean", "pink10", "white20", "afterpause"]:
        meta = ROOT / "bench" / "data" / "vad" / f"{cond}.json"
        if not meta.exists():
            continue
        d = json.loads(meta.read_text())
        wav, sr = sf.read(meta.with_suffix(".wav"), dtype="int16")
        for s in d["speech"]:
            a = wav[max(0, int((s["start_ms"] - 320) * sr / 1000)): int((s["end_ms"] + 64) * sr / 1000)]
            cases.append((cond, s["text"], a))
    if not cases:
        print("no VAD test clips: run bench/vad_testset.py first")
        return 1
    words = sum(len(norm(c[1])) for c in cases)
    m = WhisperMLX(audio_ctx="full")
    print(f"{len(cases)} questions, {words} words, 4 noise conditions")
    rows = {}
    for w in WINDOWS:
        m.audio_ctx = w
        if w != "full":
            from saccade.asr import _patch_short_context
            _patch_short_context()
        for _ in range(3):
            m.transcribe(cases[0][2])                      # warm this window size
        err, empty, ms, worst = 0, 0, [], []
        for cond, ref, a in cases:
            t0 = time.perf_counter()
            txt = m.transcribe(a)
            ms.append((time.perf_counter() - t0) * 1000)
            e = edits(norm(ref), norm(txt))
            err += e
            empty += not txt.strip()
            if e:
                worst.append((cond, ref, txt))
        rows[w] = {"wer": err / words, "empty": empty, "median_ms": statistics.median(ms),
                   "p90_ms": sorted(ms)[int(0.9 * len(ms))], "errors": worst}
        print(f"  window {w:>5s}{'' if w in ('full', 'short') else ' s'}  WER {100 * err / words:5.1f}%  "
              f"empty {empty:2d}  median {rows[w]['median_ms']:5.0f} ms  p90 {rows[w]['p90_ms']:5.0f} ms")
    base = rows["full"]
    ok = [w for w in WINDOWS if rows[w]["wer"] <= base["wer"] + 0.005 and rows[w]["empty"] <= base["empty"]]
    choice = min(ok, key=lambda w: rows[w]["median_ms"])
    print(f"  chosen: {choice} (smallest window with the full window's accuracy)")
    for cond, ref, txt in rows[choice]["errors"][:8]:
        print(f"    [{cond}] {ref!r} -> {txt!r}")
    (ROOT / "bench" / "results" / "asr_ctx.txt").write_text(choice + "\n")
    (ROOT / "bench" / "results" / "asr_ctx_check.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
