"""Cloud model clients: Groq (OpenAI-compatible) and Gemini (REST), both over
persistent HTTP/2 connections that are kept warm.

Why warm connections matter here: a cold HTTPS request pays DNS + TCP + TLS
before the first byte. The step 0 probe measured ~6 ms RTT to both providers,
so warmth saves tens of ms per turn, and it removes a long cold-start tail.

Groq's free tier is tight (8K tokens/min for the vision model, 2,048 tokens per
image), so the client tracks Groq's own x-ratelimit-* response headers and
exposes `groq_budget.can_afford(tokens)`; background work (the scene
describer) asks before spending, the user's turn never waits for it.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx

log = logging.getLogger("saccade.llm")

GROQ_URL = "https://api.groq.com/openai/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(RuntimeError):
    def __init__(self, msg: str, status: int = 0, retry_after_s: float | None = None) -> None:
        super().__init__(msg)
        self.status, self.retry_after_s = status, retry_after_s


def _parse_reset(v: str | None) -> float:
    """Groq reset headers look like '7.66s', '2m59.56s' or '120ms'. Returns seconds."""
    if not v:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|s|m|h)", v):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


@dataclass
class RateBudget:
    """Mirror of Groq's limits. Headers report the total-token window, but the
    limit actually hit on the M1 benchmark was a separate INPUT-tokens-per-minute
    limit (7,000 for the vision model), so input tokens are also counted locally
    over a rolling 60 s window."""
    remaining_tokens: int | None = None
    remaining_requests: int | None = None
    reset_tokens_at: float = 0.0
    itpm_limit: int = 7000
    used_log: list = field(default_factory=list)   # (time, tokens) for our own accounting
    input_log: list = field(default_factory=list)  # (time, estimated input tokens)

    def update(self, headers: httpx.Headers) -> None:
        rt = headers.get("x-ratelimit-remaining-tokens")
        rr = headers.get("x-ratelimit-remaining-requests")
        if rt is not None:
            self.remaining_tokens = int(float(rt))
            self.reset_tokens_at = time.monotonic() + _parse_reset(headers.get("x-ratelimit-reset-tokens"))
        if rr is not None:
            self.remaining_requests = int(float(rr))

    def record(self, tokens: int) -> None:
        now = time.monotonic()
        self.used_log = [(t, n) for t, n in self.used_log if now - t < 60] + [(now, tokens)]

    def record_input(self, tokens: int) -> None:
        now = time.monotonic()
        self.input_log = [(t, n) for t, n in self.input_log if now - t < 60] + [(now, tokens)]

    def input_last_minute(self) -> int:
        now = time.monotonic()
        return sum(n for t, n in self.input_log if now - t < 60)

    def can_afford(self, tokens: int, reserve: int = 0) -> bool:
        if self.input_last_minute() + tokens + reserve > self.itpm_limit:
            return False
        if self.remaining_tokens is None or time.monotonic() >= self.reset_tokens_at:
            return True
        return self.remaining_tokens - reserve >= tokens

    def used_last_minute(self) -> int:
        now = time.monotonic()
        return sum(n for t, n in self.used_log if now - t < 60)


@dataclass
class Completion:
    text: str
    latency_ms: float
    ttft_ms: float | None
    usage: dict
    backend: str


IMAGE_TOKENS = 1815     # Groq charges this per image at any size (bench/image_cost_probe.py on the M1)


def estimate_input_tokens(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        if isinstance(m["content"], str):
            n += len(m["content"]) // 4 + 4
        else:
            for p in m["content"]:
                n += len(p.get("text", "")) // 4 + 4 if p.get("type") == "text" else IMAGE_TOKENS
    return n


class LLMClient:
    def __init__(self, groq_key: str | None = None, gemini_key: str | None = None,
                 groq_model: str = "qwen/qwen3.8-27b", gemini_model: str = "gemini-3.5-flash-lite",
                 gemini_media_resolution: str | None = "MEDIA_RESOLUTION_MEDIUM") -> None:
        # Measured on the M1 (bench/image_cost_probe.py): MEDIUM = 550 input tokens per image vs
        # 1,074 default, and the fastest, steadiest latency of the three settings.
        self.gemini_media_resolution = gemini_media_resolution
        self.groq_key = groq_key if groq_key is not None else os.environ.get("GROQ_API_KEY")
        self.gemini_key = gemini_key if gemini_key is not None else (
            os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        self.groq_model = groq_model
        self.gemini_model = gemini_model
        # Independent TCP connections ("lanes") to Groq. HTTP/2 multiplexes every request to a host over
        # ONE connection, so a lost packet (retransmit timeout ~0.2 to 1 s on Wi-Fi) stalls every stream on
        # it at once: a hedge sent on the same connection waits behind the same hole and can never win.
        # The hedge and the background describer therefore use their own connections.
        mk = lambda: httpx.AsyncClient(http2=True, timeout=httpx.Timeout(30.0, connect=5.0),  # noqa: E731
                                       limits=httpx.Limits(max_keepalive_connections=8, keepalive_expiry=120))
        self.lanes: dict[str, httpx.AsyncClient] = {"turn": mk(), "hedge": mk(), "bg": mk()}
        self.http = self.lanes["turn"]
        self.budgets: dict[str, RateBudget] = {}                 # per model: Groq limits are per model
        self.blocked_until: dict[str, float] = {}                # circuit breaker after a long 429 (daily cap)
        self.groq_budget = self.budget(groq_model)
        self._gemini_thinking: dict | None | str = "unset"
        self._warm_task: asyncio.Task | None = None
        self.stats = {"groq_calls": 0, "gemini_calls": 0, "errors": 0, "warm_pings": 0}

    def budget(self, model: str) -> RateBudget:
        if model not in self.budgets:
            self.budgets[model] = RateBudget()
        return self.budgets[model]

    def available(self, model: str) -> bool:
        return time.monotonic() >= self.blocked_until.get(model, 0.0)

    def blocked(self) -> dict[str, float]:
        now = time.monotonic()
        return {m: round(u - now) for m, u in self.blocked_until.items() if u > now}

    def block(self, model: str, seconds: float) -> None:
        self.blocked_until[model] = time.monotonic() + seconds
        log.warning("groq model %s rate-limited for %.0f s: skipping it until then", model, seconds)

    @staticmethod
    def model_params(model: str) -> dict:
        """Per-model request options: reasoning models must be told not to think out loud."""
        if model.startswith("qwen/"):
            return {"reasoning_effort": "none"}
        if model.startswith("openai/gpt-oss"):
            return {"reasoning_effort": "low", "include_reasoning": False}
        return {}

    # ------------------------------------------------------------------ warmth
    async def warm(self, check_keys: bool = True) -> None:
        """Open (or keep open) the TLS connections. The first call checks the keys with a real API
        request; keep-alive calls only touch the host root (a 404 that costs no API request), so
        holding the connections warm never eats into a requests-per-day limit."""
        jobs = []
        if self.groq_key:
            for client in self.lanes.values():
                if check_keys:
                    jobs.append(client.get(f"{GROQ_URL}/models", headers=self._groq_headers()))
                else:
                    jobs.append(client.get("https://api.groq.com/"))
        if self.gemini_key:
            if check_keys:
                jobs.append(self.http.get(f"{GEMINI_URL}/{self.gemini_model}", headers={"x-goog-api-key": self.gemini_key}))
            else:
                jobs.append(self.http.get("https://generativelanguage.googleapis.com/"))
        for r in await asyncio.gather(*jobs, return_exceptions=True):
            if isinstance(r, Exception):
                log.warning("warm-up failed: %r", r)
            elif r.status_code == 401:
                log.error("API key rejected (401) by %s", r.url.host)
        self.stats["warm_pings"] += 1

    def start_keepalive(self, every_s: float = 25.0) -> None:
        async def loop():
            first = True
            while True:
                try:
                    await self.warm(check_keys=first)
                    first = False
                except Exception as e:  # noqa: BLE001
                    log.debug("keepalive: %r", e)
                await asyncio.sleep(every_s)
        if self._warm_task is None:
            self._warm_task = asyncio.create_task(loop(), name="llm-keepalive")

    async def aclose(self) -> None:
        if self._warm_task:
            self._warm_task.cancel()
        for client in self.lanes.values():
            await client.aclose()

    # ------------------------------------------------------------------ groq
    def _groq_headers(self) -> dict:
        return {"Authorization": f"Bearer {self.groq_key}"}

    @staticmethod
    def image_part(jpeg: bytes) -> dict:
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}

    async def groq_stream(self, messages: list[dict], max_tokens: int = 120, temperature: float = 0.3,
                          model: str | None = None, lane: str = "turn",
                          info: dict | None = None) -> AsyncIterator[str]:
        """Yield text deltas as they arrive. Cancelling the consumer closes the stream.
        `info` (optional) is filled with timings: headers_ms (request to response headers) and
        Groq's own server-side queue/prompt/completion times from the final chunk."""
        t0 = time.perf_counter()
        info = info if info is not None else {}
        info.update(model=model or self.groq_model, lane=lane)
        if not self.groq_key:
            raise LLMError("GROQ_API_KEY not set")
        model = model or self.groq_model
        budget = self.budget(model)
        budget.record_input(estimate_input_tokens(messages))
        if model.startswith("openai/gpt-oss"):
            max_tokens += 256          # hidden reasoning tokens count against max_tokens (else empty answers)
        body = {"model": model, "messages": messages, "stream": True, "max_tokens": max_tokens,
                "temperature": temperature, "stream_options": {"include_usage": True}, **self.model_params(model)}
        self.stats["groq_calls"] += 1
        async with self.lanes.get(lane, self.http).stream("POST", f"{GROQ_URL}/chat/completions",
                                                          headers=self._groq_headers(), json=body) as resp:
            info["headers_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            budget.update(resp.headers)
            if resp.status_code != 200:
                self.stats["errors"] += 1
                text = (await resp.aread()).decode(errors="replace")
                ra = resp.headers.get("retry-after")
                retry = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                m = re.search(r"try again in ([0-9hms.]+)", text)
                if m:
                    retry = max(retry or 0.0, _parse_reset(m.group(1)))
                if resp.status_code == 429 and retry and retry > 60:
                    self.block(model, retry)              # e.g. tokens-per-day exhausted
                raise LLMError(f"groq HTTP {resp.status_code} ({model}): {text[:300]}", resp.status_code, retry)
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                usage = obj.get("usage") or (obj.get("x_groq") or {}).get("usage")
                if usage:
                    budget.record(int(usage.get("total_tokens", 0)))
                    for k in ("queue_time", "prompt_time", "completion_time"):
                        if isinstance(usage.get(k), (int, float)):
                            info[f"groq_{k[:-5]}_ms"] = round(usage[k] * 1000, 1)
                for ch in obj.get("choices") or []:
                    delta = (ch.get("delta") or {}).get("content")
                    if delta:
                        if "first_token_ms" not in info:
                            info["first_token_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                        yield delta

    async def groq_complete(self, messages: list[dict], max_tokens: int = 220, temperature: float = 0.0,
                            timeout_s: float = 15.0, lane: str = "turn") -> Completion:
        t0 = time.perf_counter()
        ttft = None
        parts = []

        async def run():
            nonlocal ttft
            async for d in self.groq_stream(messages, max_tokens, temperature, lane=lane):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000
                parts.append(d)
        await asyncio.wait_for(run(), timeout_s)
        return Completion("".join(parts).strip(), (time.perf_counter() - t0) * 1000, ttft, {}, "groq")

    # ------------------------------------------------------------------ gemini
    @staticmethod
    def _to_gemini(messages: list[dict]) -> tuple[str | None, list[dict]]:
        system, contents = None, []
        for m in messages:
            if m["role"] == "system":
                system = (system + "\n" if system else "") + m["content"]
                continue
            parts = []
            if isinstance(m["content"], str):
                parts.append({"text": m["content"]})
            else:
                for p in m["content"]:
                    if p.get("type") == "text":
                        parts.append({"text": p["text"]})
                    elif p.get("type") == "image_url":
                        url = p["image_url"]["url"]
                        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": url.split(",", 1)[1]}})
            contents.append({"role": "model" if m["role"] == "assistant" else "user", "parts": parts})
        return system, contents

    async def gemini_stream(self, messages: list[dict], max_tokens: int = 120) -> AsyncIterator[str]:
        """Streaming fallback with the same message format as groq_stream."""
        if not self.gemini_key:
            raise LLMError("GEMINI_API_KEY not set")
        system, contents = self._to_gemini(messages)
        # Generous output budget: on some Gemini models thinking tokens count against it and a
        # tight limit returned EMPTY answers (seen on the M1). The answer itself stays short.
        gen = {"maxOutputTokens": max(512, max_tokens), "temperature": 0.3,
               "thinkingConfig": self._gemini_thinking if self._gemini_thinking not in ("unset", None)
               else {"thinkingLevel": "minimal"}}
        body = {"contents": contents, "generationConfig": gen}
        if system:
            body["system_instruction"] = {"parts": [{"text": system}]}
        self.stats["gemini_calls"] += 1
        async with self.http.stream("POST", f"{GEMINI_URL}/{self.gemini_model}:streamGenerateContent?alt=sse",
                                    headers={"x-goog-api-key": self.gemini_key}, json=body) as resp:
            if resp.status_code != 200:
                self.stats["errors"] += 1
                raise LLMError(f"gemini HTTP {resp.status_code}: {(await resp.aread()).decode(errors='replace')[:300]}",
                               resp.status_code)
            got = False
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                obj = json.loads(line[5:].strip())
                for c in obj.get("candidates") or []:
                    for part in (c.get("content") or {}).get("parts") or []:
                        if part.get("text") and not part.get("thought"):
                            got = True
                            yield part["text"]
            if not got:
                raise LLMError("gemini returned no text", 204)

    async def gemini_complete(self, prompt: str, jpeg: bytes | None = None, system: str | None = None,
                              max_tokens: int = 220, timeout_s: float = 10.0) -> Completion:
        if not self.gemini_key:
            raise LLMError("GEMINI_API_KEY not set")
        parts: list[dict] = [{"text": prompt}]
        if jpeg is not None:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}})
        self.stats["gemini_calls"] += 1
        t0 = time.perf_counter()
        # Thinking off/minimal; which spelling a model accepts varies, so try in order and remember.
        variants = [self._gemini_thinking] if self._gemini_thinking != "unset" else \
            [{"thinkingLevel": "minimal"}, {"thinkingBudget": 0}, None]
        for variant in variants:
            gen = {"maxOutputTokens": max_tokens, "temperature": 0.0}
            if variant is not None:
                gen["thinkingConfig"] = variant
            if jpeg is not None and self.gemini_media_resolution:
                gen["mediaResolution"] = self.gemini_media_resolution
            body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen}
            if system:
                body["system_instruction"] = {"parts": [{"text": system}]}
            r = await self.http.post(f"{GEMINI_URL}/{self.gemini_model}:generateContent",
                                     headers={"x-goog-api-key": self.gemini_key}, json=body, timeout=timeout_s)
            if r.status_code == 400 and "thinking" in r.text.lower() and variant is not None:
                continue
            if r.status_code == 200:
                self._gemini_thinking = variant
            break
        if r.status_code != 200:
            self.stats["errors"] += 1
            raise LLMError(f"gemini HTTP {r.status_code}: {r.text[:300]}")
        obj = r.json()
        cands = obj.get("candidates") or []
        text = "".join(p.get("text", "") for p in ((cands[0].get("content") or {}).get("parts") or [])
                       if not p.get("thought")) if cands else ""
        return Completion(text.strip(), (time.perf_counter() - t0) * 1000, None, obj.get("usageMetadata", {}), "gemini")
