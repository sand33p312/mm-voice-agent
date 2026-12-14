"""Which Groq chat models answer right now, and how fast? (run before a benchmark)

Sends a 1-word prompt to each model in SACCADE_GROQ_TEXT_MODELS (or the config default) and
prints the time to first token, or the rate-limit message when a model is over its free-tier
budget. A model over its DAILY token cap (TPD) is skipped by the agent until it recovers, so a
benchmark run while the primary model is capped measures the fallback model, not the design.

    python scripts/groq_check.py
"""
from __future__ import annotations

import asyncio
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv  # noqa: E402

from saccade.config import Config  # noqa: E402
from saccade.llm import LLMClient, LLMError  # noqa: E402


async def main() -> int:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    cfg = Config.from_env()
    llm = LLMClient(groq_model=cfg.groq_model, gemini_model=cfg.gemini_model)
    models = [m.strip() for m in cfg.groq_text_models.split(",") if m.strip()]
    ok = 0
    try:
        await llm.warm()
        for model in models:
            first, err, text = None, None, ""
            t0 = time.perf_counter()
            try:
                async for d in llm.groq_stream([{"role": "user", "content": "Say hi in three words."}],
                                               max_tokens=40, model=model):
                    first = first or (time.perf_counter() - t0) * 1000
                    text += d
            except LLMError as e:
                err = str(e)
            if err:
                m = re.search(r"on (tokens|requests) per (day|minute)[^:]*: Limit (\d+), Used (\d+)", err)
                why = f"rate limited ({m.group(1)} per {m.group(2)}: used {m.group(4)}/{m.group(3)})" if m else err[:160]
                print(f"  {model:28s} UNAVAILABLE  {why}")
            elif not text.strip():
                print(f"  {model:28s} ANSWERED WITH NO TEXT (all output tokens spent on hidden reasoning?)")
            else:
                ok += 1
                left = llm.budget(model).remaining_requests
                left = f"  requests left today: {left}" if left is not None else ""
                print(f"  {model:28s} ok  first token {first or 0:5.0f} ms  ({text.strip()[:30]!r}){left}")
    finally:
        await llm.aclose()
    if ok == 0:
        print("  No Groq model is available: answers will come from Gemini (seconds, not milliseconds).")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
