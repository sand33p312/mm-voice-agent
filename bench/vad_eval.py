#!/usr/bin/env python3
"""Score the VAD on the labelled tracks from bench/vad_testset.py.

Runs the exact production code path (StreamingVAD = Silero + Segmenter),
fed in 20 ms frames like the browser sends, and reports per condition:

  recall          spoken utterances that produced a SpeechStarted
  false triggers  SpeechStarted events not inside any spoken utterance
  false resumes   SpeechResumed events not caused by speech (would merge two turns)
  distractor FA   distractors (clicks, beep, knock) that triggered speech
  onset error     detected onset - true onset (ms; negative = early)
  end error       detected true-end - labelled end (ms)
  endpoint delay  audio time when SpeechPaused fired - labelled end (ms):
                  this is the VAD's share of TTFAB
  splits          utterances that produced more than one SpeechEnded
  frame P / R     per-32 ms window precision / recall of "in speech"

    python bench/vad_eval.py                   # default params
    python bench/vad_eval.py --pause-ms 128    # try another setting
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.config import Config  # noqa: E402
from saccade.events import SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted  # noqa: E402
from saccade.vad import WINDOW_MS, SegmenterParams, SileroVAD, StreamingVAD  # noqa: E402

DATA = ROOT / "bench" / "data" / "vad"
TOL_MS = 250   # how far outside a label an onset may be and still count as that utterance


def evaluate(condition: str, params: SegmenterParams) -> dict:
    pcm, sr = sf.read(DATA / f"{condition}.wav", dtype="int16")
    meta = json.loads((DATA / f"{condition}.json").read_text())
    labels, distr = meta["speech"], meta["distractors"]
    vad = StreamingVAD(SileroVAD(), params)

    events = []           # (audio_ms_when_emitted, event)
    in_speech = []        # per window: segmenter state is speech-like
    frame = 320
    t = 0.0
    for i in range(0, len(pcm) - frame + 1, frame):
        t += 20.0
        for ev in vad.push(pcm[i:i + frame], t):
            events.append((vad._audio_ms, ev))
        while len(in_speech) < int(vad._audio_ms / WINDOW_MS):
            in_speech.append(vad.seg.state == "speech")

    def label_of(ms: float):
        for j, lab in enumerate(labels):
            if lab["start_ms"] - TOL_MS <= ms <= lab["end_ms"] + TOL_MS:
                return j
        return None

    starts = [(at, ev) for at, ev in events if isinstance(ev, SpeechStarted)]
    hit = {}
    false_triggers, distractor_hits = [], set()
    for at, ev in starts:
        j = label_of(ev.onset_audio_ms)
        if j is None:
            false_triggers.append(round(ev.onset_audio_ms))
            for k, d in enumerate(distr):
                if d["start_ms"] - TOL_MS <= ev.onset_audio_ms <= d["end_ms"] + TOL_MS:
                    distractor_hits.add(k)
        elif j not in hit:
            hit[j] = ev

    # resumes that are not real speech (a distractor inside a pause) glue turns together
    false_resumes = [round(ev.resume_audio_ms) for _, ev in events
                     if isinstance(ev, SpeechResumed) and label_of(ev.resume_audio_ms) is None]
    onset_err = [hit[j].onset_audio_ms - labels[j]["start_ms"] for j in hit]
    end_err, endpoint_delay, splits = [], [], 0
    for j, lab in enumerate(labels):
        if j not in hit:
            continue
        # events belonging to this utterance: from its start until the next label's start
        nxt = labels[j + 1]["start_ms"] - TOL_MS if j + 1 < len(labels) else 1e12
        mine = [(at, ev) for at, ev in events if hit[j].onset_audio_ms <= at < nxt]
        ends = [ev for _, ev in mine if isinstance(ev, SpeechEnded)]
        if len(ends) > 1:
            splits += 1
        pauses = [(at, ev) for at, ev in mine if isinstance(ev, SpeechPaused)]
        final = [p for p in pauses if p[1].end_audio_ms >= lab["end_ms"] - 150]
        if final:
            at, p = final[0]
            end_err.append(p.end_audio_ms - lab["end_ms"])
            endpoint_delay.append(at - lab["end_ms"])

    # frame-level precision / recall
    truth = np.zeros(len(in_speech), bool)
    for lab in labels:
        truth[int(lab["start_ms"] / WINDOW_MS): int(np.ceil(lab["end_ms"] / WINDOW_MS))] = True
    pred = np.array(in_speech, bool)
    tp = int(np.sum(pred & truth))
    precision = tp / max(1, int(pred.sum()))
    recall_f = tp / max(1, int(truth.sum()))

    def stats(xs):
        if not xs:
            return {}
        a = np.array(xs)
        return {"mean": round(float(a.mean()), 1), "median": round(float(np.median(a)), 1),
                "p90": round(float(np.percentile(a, 90)), 1), "abs_mean": round(float(np.abs(a).mean()), 1)}

    return {
        "condition": condition, "utterances": len(labels), "detected": len(hit),
        "recall": round(len(hit) / len(labels), 3),
        "false_triggers": len(false_triggers), "false_resumes": len(false_resumes), "false_trigger_at_ms": false_triggers[:10],
        "distractors": len(distr), "distractors_triggered": len(distractor_hits),
        "onset_error_ms": stats(onset_err), "end_error_ms": stats(end_err),
        "endpoint_delay_ms": stats(endpoint_delay), "splits": splits,
        "frame_precision": round(precision, 3), "frame_recall": round(recall_f, 3),
        "false_starts_rejected": vad.seg.false_starts,
        # every SpeechPaused launches the pipeline speculatively; extra ones are wasted LLM calls
        "pauses_per_utterance": round(sum(isinstance(ev, SpeechPaused) for _, ev in events) / max(1, len(hit)), 2),
    }


def main() -> None:
    cfg = Config.from_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--on", type=float, default=cfg.vad_threshold_on)
    ap.add_argument("--off", type=float, default=cfg.vad_threshold_off)
    ap.add_argument("--confirm", type=float, default=cfg.vad_confirm_threshold)
    ap.add_argument("--min-speech-ms", type=float, default=cfg.vad_min_speech_ms)
    ap.add_argument("--pause-ms", type=float, default=cfg.vad_pause_ms)
    ap.add_argument("--end-ms", type=float, default=cfg.vad_end_ms)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "vad_eval.json"))
    args = ap.parse_args()
    if not (DATA / "clean.wav").exists():
        sys.exit("no test data: run  python bench/vad_testset.py  first")
    params = SegmenterParams(threshold_on=args.on, threshold_off=args.off, confirm_threshold=args.confirm, min_speech_ms=args.min_speech_ms,
                             pause_ms=args.pause_ms, end_ms=args.end_ms, preroll_ms=cfg.vad_preroll_ms)
    results = [evaluate(c, params) for c in ["clean", "white20", "pink10", "afterpause"]]
    out = {"params": vars(params), "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))

    print(f"\nVAD params: on={args.on} off={args.off} confirm={args.confirm} min_speech={args.min_speech_ms} ms "
          f"pause={args.pause_ms} ms end={args.end_ms} ms\n")
    hdr = (f"{'condition':10s} {'recall':>7s} {'false':>6s} {'f.res':>6s} {'distr':>6s} {'onset err':>10s} {'end err':>9s} "
           f"{'endpoint':>9s} {'splits':>6s} {'frameP':>7s} {'frameR':>7s} {'spec/utt':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(f"{r['condition']:10s} {r['recall']:7.3f} {r['false_triggers']:6d} {r['false_resumes']:6d} "
              f"{r['distractors_triggered']:>3d}/{r['distractors']:<2d} "
              f"{r['onset_error_ms'].get('median', float('nan')):10.1f} {r['end_error_ms'].get('median', float('nan')):9.1f} "
              f"{r['endpoint_delay_ms'].get('median', float('nan')):9.1f} {r['splits']:6d} "
              f"{r['frame_precision']:7.3f} {r['frame_recall']:7.3f} {r['pauses_per_utterance']:8.2f}")
    print("\n(errors in ms, medians; endpoint = VAD's share of TTFAB)  ->", Path(args.out).relative_to(ROOT))


if __name__ == "__main__":
    main()
