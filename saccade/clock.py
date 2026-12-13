"""One monotonic clock for the whole server, in milliseconds.

Every timestamp in events and traces comes from here, so stage latencies are
simple subtractions and never mix clocks.
"""
from __future__ import annotations

import asyncio
import collections
import time

_T0 = time.perf_counter()


def now_ms() -> float:
    """Milliseconds since server start (monotonic, sub-millisecond resolution)."""
    return (time.perf_counter() - _T0) * 1000.0


class LoopLag:
    """Measures how late the asyncio event loop wakes up (a 20 ms sleep that returns after 300 ms
    means something blocked the loop for ~280 ms). Used to tell a slow network or provider apart
    from our own process stalling: both look like a slow first token from the inside."""

    def __init__(self, period_ms: float = 20.0, keep: int = 3000) -> None:
        self.period_ms = period_ms
        self.samples: collections.deque = collections.deque(maxlen=keep)   # (t_ms, lag_ms)
        self._task: asyncio.Task | None = None

    def ensure_started(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run(), name="loop-lag")

    async def _run(self) -> None:
        while True:
            t0 = now_ms()
            await asyncio.sleep(self.period_ms / 1000)
            t1 = now_ms()
            self.samples.append((t1, max(0.0, t1 - t0 - self.period_ms)))

    def max_between(self, t0: float, t1: float) -> float:
        return max((lag for t, lag in self.samples if t0 <= t <= t1 + self.period_ms), default=0.0)


LOOP_LAG = LoopLag()
