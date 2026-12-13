#!/usr/bin/env python3
"""How do image size / resolution settings change token cost and latency?

Groq's free tier allows 7,000 input tokens per minute for the vision model and
the first M1 benchmark measured ~2,350 input tokens per image request, so the
image budget is THE scarce resource. This probe sends the same keyframe at
several sizes (Groq) and media resolutions (Gemini) and records the provider's
own token count and the latency.

    python bench/image_cost_probe.py           # ~2 minutes (Groq calls are spaced for the free tier)
"""
from __future__ import annotations

import asyncio
import base64
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from saccade.config import Config  # noqa: E402
from saccade.llm import GEMINI_URL, GROQ_URL, LLMClient  # noqa: E402
from saccade.vision import encode_for_vlm  # noqa: E402

PROMPT = "What colour is the mug? One word."


async def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    cfg = Config.from_env()
    llm = LLMClient(groq_model=cfg.groq_model, gemini_model=cfg.gemini_model)
    await llm.warm()
    src = (ROOT / "bench" / "data" / "vision" / "frames" / "0200.jpg").read_bytes()
    out = {"groq": [], "gemini": []}

    print("Groq (non-streaming, max_tokens=1): input tokens and latency by image size")
    for size in [None, 640, 448, 320, 224]:
        content = [{"type": "text", "text": PROMPT}]
        if size:
            jpeg, w, h = encode_for_vlm(src, size)
            content.append(LLMClient.image_part(jpeg))
        body = {"model": cfg.groq_model, "messages": [{"role": "user", "content": content}], "max_tokens": 1,
                "reasoning_effort": "none"}
        t0 = time.perf_counter()
        r = await llm.http.post(f"{GROQ_URL}/chat/completions", headers=llm._groq_headers(), json=body)
        ms = (time.perf_counter() - t0) * 1000
        j = r.json()
        tokens = (j.get("usage") or {}).get("prompt_tokens")
        row = {"size": size or "text only", "status": r.status_code, "prompt_tokens": tokens, "latency_ms": round(ms),
               "jpeg_kb": round(len(jpeg) / 1024, 1) if size else 0}
        out["groq"].append(row)
        print(f"   {str(row['size']):>9}  HTTP {r.status_code}  input tokens {tokens}  latency {row['latency_ms']} ms"
              + ("" if r.status_code == 200 else f"  {r.text[:120]}"), flush=True)
        if size:
            await asyncio.sleep(22)                  # stay under 7K input tokens/min

    print("\nGemini (non-streaming): input tokens and latency by media resolution")
    jpeg, _, _ = encode_for_vlm(src, 640)
    for res in ["MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", None]:
        for attempt in range(2):
            gen = {"maxOutputTokens": 5, "thinkingConfig": {"thinkingLevel": "minimal"}}
            if res:
                gen["mediaResolution"] = res
            body = {"contents": [{"role": "user", "parts": [{"text": PROMPT}, {"inline_data": {
                "mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}}]}], "generationConfig": gen}
            t0 = time.perf_counter()
            try:
                r = await llm.http.post(f"{GEMINI_URL}/{cfg.gemini_model}:generateContent",
                                        headers={"x-goog-api-key": llm.gemini_key}, json=body, timeout=20)
                ms = (time.perf_counter() - t0) * 1000
                j = r.json()
                tokens = (j.get("usageMetadata") or {}).get("promptTokenCount")
                status = r.status_code
            except Exception as e:  # noqa: BLE001
                ms, tokens, status = (time.perf_counter() - t0) * 1000, None, repr(e)[:60]
            row = {"media_resolution": res or "default", "status": status, "prompt_tokens": tokens,
                   "latency_ms": round(ms)}
            out["gemini"].append(row)
            print(f"   {row['media_resolution']:>24}  {status}  input tokens {tokens}  latency {row['latency_ms']} ms",
                  flush=True)
            await asyncio.sleep(1.5)
    (ROOT / "bench" / "results" / "image_cost_probe.json").write_text(json.dumps(out, indent=1))
    await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
