"""Scene memory + background scene describer (asynchronous visual grounding).

The step 0 probe showed the language model answers in ~110 ms from text but
0.4 to 3.9 s when an image is attached. So vision runs in the BACKGROUND:

  KeyframeSelected --> SceneDescriber --(VLM, off the critical path)--> SceneDescribed
                                   \\
  user question ----> SceneMemory.context() --> "text" path: transcript + description (~110 ms)
                                              \\-> "image" path: only when the description is
                                                  missing/stale or the scene is changing right now

The describer always works on the NEWEST undescribed keyframe (intermediate ones
are skipped), keeps a minimum interval between calls, and only spends Groq tokens
if enough budget is left for the user's own turns.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass

from .bus import Bus
from .clock import now_ms
from .events import KeyframeSelected, SceneDescribed, SceneRestored
from .llm import LLMClient, LLMError
from .vision import Keyframe

log = logging.getLogger("saccade.scene")

DESCRIBE_SYSTEM = (
    "You describe webcam frames for a voice assistant that cannot see them. "
    "Be exhaustive about what is visible and terse in wording. Never guess beyond what is visible."
)
DESCRIBE_PROMPT = """Describe this webcam frame in this exact format:
OBJECTS: every visible object with colour, rough size and position (left/centre/right, top/bottom, near/far); give counts when there are several.
TEXT: every piece of readable text, verbatim in quotes, and where it is. Write none if there is none.
PERSON: who is visible, clothing, what they hold, what their hands are doing (count raised fingers if any), gestures.
SETTING: room type, lighting, anything unusual.
Keep it under 120 words."""

GROQ_IMAGE_COST = 1815 + 250       # input tokens of an image request (image + prompt), for budget checks


@dataclass
class VisualContext:
    """What a turn should send to the model about the camera."""
    mode: str                          # "text" | "image"
    reason: str
    description: str | None            # description to include (may be of an older keyframe if mode == image)
    description_age_ms: float | None
    image: bytes | None                # JPEG to attach on the image path
    keyframe_id: int | None


class SceneMemory:
    def __init__(self, max_keyframes: int = 16) -> None:
        self.keyframes: OrderedDict[int, Keyframe] = OrderedDict()
        self.max = max_keyframes
        self.current_id: int | None = None
        self.by_seq: dict[int, int] = {}            # video seq -> keyframe id (for "restored")
        self.selector_state = "stable"
        self.latest_jpeg: bytes | None = None
        self.latest_t = 0.0
        self._next_id = 1

    def new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def add(self, kf: Keyframe, seq: int) -> None:
        self.keyframes[kf.id] = kf
        self.by_seq[seq] = kf.id
        self.current_id = kf.id
        while len(self.keyframes) > self.max:
            old_id, _ = self.keyframes.popitem(last=False)
            self.by_seq = {s: k for s, k in self.by_seq.items() if k != old_id}

    def restore(self, seq: int) -> int | None:
        kid = self.by_seq.get(seq)
        if kid in self.keyframes:
            self.current_id = kid
        return kid

    @property
    def current(self) -> Keyframe | None:
        return self.keyframes.get(self.current_id) if self.current_id is not None else None

    def last_described(self) -> Keyframe | None:
        for kf in reversed(self.keyframes.values()):
            if kf.description:
                return kf
        return None

    def context(self) -> VisualContext:
        now = now_ms()
        cur = self.current
        if cur is None:
            return VisualContext("text", "no camera", None, None, None, None)
        if self.selector_state == "changing" and self.latest_jpeg is not None:
            prev = self.last_described()
            return VisualContext("image", "scene changing right now", prev.description if prev else None,
                                 now - prev.described_t if prev else None, self.latest_jpeg, cur.id)
        if cur.description:
            return VisualContext("text", "description is fresh", cur.description, now - cur.described_t, None, cur.id)
        prev = self.last_described()
        return VisualContext("image", "description pending", prev.description if prev else None,
                             now - prev.described_t if prev else None, cur.jpeg, cur.id)


class SceneDescriber:
    """Background actor: describes the newest keyframe with a VLM."""

    def __init__(self, bus: Bus, memory: SceneMemory, llm: LLMClient | None, backends: list[str],
                 min_interval_s: float = 1.5, timeout_s: float = 8.0, groq_reserve_tokens: int = 2500) -> None:
        self.bus, self.memory, self.llm = bus, memory, llm
        self.backends = backends
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.groq_reserve = groq_reserve_tokens
        self._wake = asyncio.Event()
        self._last_call = 0.0
        self.in_flight: tuple[int, float, str] | None = None   # (keyframe id, started ms, backend)
        self.latency_ema: dict[str, float] = {}                  # per backend, for "will it finish soon?"
        self.described_event: dict[int, asyncio.Event] = {}
        self.stats = {"described": 0, "skipped_stale": 0, "failures": 0, "budget_skips": 0, "latency_ms": None}

    async def run(self) -> None:
        sub = self.bus.subscribe(KeyframeSelected, SceneRestored, maxsize=64, name="describer")
        worker = asyncio.create_task(self._worker(), name="describer-worker")
        try:
            async for _ in sub:
                self._wake.set()
        finally:
            worker.cancel()

    def _target(self) -> Keyframe | None:
        cur = self.memory.current
        return cur if cur is not None and cur.description is None else None

    async def _worker(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            kf = self._target()
            if kf is None:
                continue
            self._last_call = time.monotonic()
            started = now_ms()
            self.described_event.setdefault(kf.id, asyncio.Event())
            text, backend = await self._describe(kf, started)
            self.in_flight = None
            if text is None:
                continue
            kf.description, kf.described_t = text, now_ms()
            kf.meta.update(describe_ms=round(kf.described_t - started, 1), backend=backend)
            self.stats["described"] += 1
            self.stats["latency_ms"] = kf.meta["describe_ms"]
            prev = self.latency_ema.get(backend)
            self.latency_ema[backend] = kf.meta["describe_ms"] if prev is None else 0.7 * prev + 0.3 * kf.meta["describe_ms"]
            self.described_event[kf.id].set()
            for old in [k for k in self.described_event if k < kf.id - 20]:
                self.described_event.pop(old, None)
            self.bus.publish(SceneDescribed(keyframe_id=kf.id, text=text, latency_ms=kf.meta["describe_ms"],
                                            backend=backend))
            if self.memory.current is not kf:
                self.stats["skipped_stale"] += 1    # a newer keyframe arrived meanwhile
                self._wake.set()

    def expected_remaining_ms(self, keyframe_id: int) -> float | None:
        """If the given keyframe is being described right now, how long until it is likely done."""
        if not self.in_flight or self.in_flight[0] != keyframe_id:
            return None
        _, started, backend = self.in_flight
        est = self.latency_ema.get(backend, {"groq": 1000.0, "gemini": 3500.0}.get(backend, 1500.0))
        return max(0.0, est - (now_ms() - started))

    async def _describe(self, kf: Keyframe, started: float) -> tuple[str | None, str]:
        for backend in self.backends:
            self.in_flight = (kf.id, started, backend)
            try:
                if backend == "mock":
                    await asyncio.sleep(0.05)
                    return f"OBJECTS: mock description of keyframe {kf.id} ({kf.reason}).", "mock"
                if self.llm is None:
                    continue
                if backend == "gemini" and self.llm.gemini_key:
                    c = await self.llm.gemini_complete(DESCRIBE_PROMPT, kf.jpeg, DESCRIBE_SYSTEM, max_tokens=260,
                                                       timeout_s=self.timeout_s)
                    if c.text:
                        return c.text, "gemini"
                if backend == "groq" and self.llm.groq_key:
                    if not self.llm.available(self.llm.groq_model) or \
                            not self.llm.groq_budget.can_afford(GROQ_IMAGE_COST, reserve=self.groq_reserve):
                        self.stats["budget_skips"] += 1
                        continue
                    msgs = [{"role": "system", "content": DESCRIBE_SYSTEM},
                            {"role": "user", "content": [{"type": "text", "text": DESCRIBE_PROMPT},
                                                         LLMClient.image_part(kf.jpeg)]}]
                    c = await self.llm.groq_complete(msgs, max_tokens=260, timeout_s=self.timeout_s, lane="bg")
                    if c.text:
                        return c.text, "groq"
            except (LLMError, asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
                self.stats["failures"] += 1
                log.warning("describer backend %s failed: %r", backend, e)
        return None, ""
