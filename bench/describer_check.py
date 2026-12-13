#!/usr/bin/env python3
"""Phase 2, information retention of the text path (needs API keys; run on the Mac).

For every scene state of the scripted clip, take the keyframe the selector
would send (first clean frame of that state), have the background describer
describe it, and check whether the facts a user might ask about survive in
the TEXT description (keyword match against the ground-truth answers):

  mug colour, sticky-note text, ball present, book present, phone held up,
  number on the small card, number of fingers raised

High fact recall = the fast text-only path can answer from the description
(~110 ms first token) instead of paying for an image request (0.4 to 3.9 s).

    python bench/describer_check.py                       # Gemini (default describer)
    python bench/describer_check.py --backends groq       # Groq (spaced out for the free tier)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.config import Config  # noqa: E402
from saccade.llm import LLMClient  # noqa: E402
from saccade.scene import DESCRIBE_PROMPT, DESCRIBE_SYSTEM, GROQ_IMAGE_COST  # noqa: E402
from saccade.vision import encode_for_vlm  # noqa: E402

DATA = ROOT / "bench" / "data" / "vision"
NEGATION = re.compile(r"\b(no|not|without|none)\b")


def fact_present(desc: str, q: str, answers: list[str]) -> bool:
    d = desc.lower()
    if answers[0] in ("yes", "no"):                    # presence facts: look for the object word
        obj = "ball" if "ball" in q else "book"
        present = obj in d and not re.search(rf"no {obj}|{obj}[^.]*\bnot\b", d)
        return present == (answers[0] == "yes")
    return any(a in d for a in answers)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="gemini")
    ap.add_argument("--groq-gap", type=float, default=21.0, help="seconds between Groq image calls (free tier)")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    cfg = Config.from_env()
    truth = json.loads((DATA / "truth.json").read_text())
    frames = truth["frames"]
    llm = LLMClient(groq_model=cfg.groq_model, gemini_model=cfg.gemini_model)
    await llm.warm()
    report = {}
    for backend in args.backends.split(","):
        rows, lat = [], []
        for v in truth["versions"]:
            # first clean frame at least 0.4 s into this state (what the selector would pick)
            idx = next(f["i"] for f in frames if f["version"] == v["version"] and not f["moving"]
                       and f["t"] >= v["start_s"] + 0.4)
            jpeg, _, _ = encode_for_vlm((DATA / "frames" / f"{idx:04d}.jpg").read_bytes(), cfg.vlm_image_long_side)
            t0 = time.perf_counter()
            try:
                if backend == "gemini":
                    c = await llm.gemini_complete(DESCRIBE_PROMPT, jpeg, DESCRIBE_SYSTEM, max_tokens=260, timeout_s=15)
                else:
                    msgs = [{"role": "system", "content": DESCRIBE_SYSTEM},
                            {"role": "user", "content": [{"type": "text", "text": DESCRIBE_PROMPT},
                                                         LLMClient.image_part(jpeg)]}]
                    c = await llm.groq_complete(msgs, max_tokens=260, timeout_s=20)
                desc, ms = c.text, (time.perf_counter() - t0) * 1000
            except Exception as e:  # noqa: BLE001
                desc, ms = f"ERROR {e!r}", None
            failed = desc.startswith("ERROR")
            hits = [(qa["q"], (not failed) and fact_present(desc, qa["q"], qa["a"])) for qa in v["qa"]]
            rows.append({"version": v["version"], "latency_ms": round(ms, 1) if ms else None,
                         "facts": hits, "description": desc})
            if ms:
                lat.append(ms)
            ok = sum(h for _, h in hits)
            print(f"[{backend}] state {v['version']}: {ok}/{len(hits)} facts, {ms and round(ms)} ms", flush=True)
            for q, h in hits:
                if not h:
                    print(f"      missing: {q}  (truth: {[qa['a'] for qa in v['qa'] if qa['q'] == q][0]})")
            if backend == "groq":
                await asyncio.sleep(args.groq_gap)
        total = sum(len(r["facts"]) for r in rows)
        found = sum(h for r in rows for _, h in r["facts"])
        report[backend] = {"fact_recall": round(found / total, 3), "facts": f"{found}/{total}",
                           "latency_ms_median": round(statistics.median(lat), 1) if lat else None,
                           "latency_ms_max": round(max(lat), 1) if lat else None, "rows": rows}
        print(f"\n{backend}: fact recall {found}/{total} = {found / total:.0%}, "
              f"describe latency median {report[backend]['latency_ms_median']} ms (background, off the critical path)\n")
    out = ROOT / "bench" / "results" / "describer_check.json"
    out.write_text(json.dumps(report, indent=1))
    print("->", out.relative_to(ROOT))
    await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
