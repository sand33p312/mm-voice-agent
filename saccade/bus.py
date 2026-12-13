"""In-process event bus: typed pub/sub over bounded asyncio queues.

* publish() is synchronous and never blocks the publisher, so a slow consumer
  can never add latency to ingestion.
* Each subscription has its own bounded queue and an explicit overflow policy:
    "drop_oldest"  keep the freshest data (video, levels)
    "drop_newest"  keep what is already queued
  Overflows are counted and exposed in stats, never silent.
* Subscriptions match by event type, including subclasses.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import AsyncIterator, Iterable

from .events import Event


class Subscription:
    def __init__(self, bus: "Bus", types: tuple[type, ...], maxsize: int, policy: str, name: str):
        if policy not in ("drop_oldest", "drop_newest"):
            raise ValueError(policy)
        self.bus, self.types, self.policy, self.name = bus, types, policy, name
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0
        self.delivered = 0
        self.closed = False

    def matches(self, ev: Event) -> bool:
        return isinstance(ev, self.types)

    def offer(self, ev: Event) -> None:
        if self.closed:
            return
        try:
            self.queue.put_nowait(ev)
        except asyncio.QueueFull:
            self.dropped += 1
            if self.policy == "drop_oldest":
                try:
                    self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                self.queue.put_nowait(ev)

    async def get(self) -> Event:
        ev = await self.queue.get()
        self.delivered += 1
        return ev

    def get_nowait(self) -> Event | None:
        try:
            ev = self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None
        self.delivered += 1
        return ev

    def drain(self) -> int:
        """Discard everything queued (used on cancellation)."""
        n = 0
        while self.get_nowait() is not None:
            n += 1
        return n

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._iter()

    async def _iter(self):
        while not self.closed:
            yield await self.get()

    def close(self) -> None:
        self.closed = True
        self.bus._remove(self)


class Bus:
    def __init__(self) -> None:
        self._subs: list[Subscription] = []
        self.published: dict[str, int] = defaultdict(int)

    def subscribe(self, *types: type, maxsize: int = 256, policy: str = "drop_oldest",
                  name: str = "") -> Subscription:
        sub = Subscription(self, tuple(types) or (Event,), maxsize, policy, name or "+".join(t.__name__ for t in types))
        self._subs.append(sub)
        return sub

    def publish(self, ev: Event) -> None:
        self.published[type(ev).__name__] += 1
        for sub in self._subs:
            if sub.matches(ev):
                sub.offer(ev)

    def publish_many(self, evs: Iterable[Event]) -> None:
        for ev in evs:
            self.publish(ev)

    def _remove(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)

    def stats(self) -> dict:
        return {
            "published": dict(self.published),
            "subscriptions": {s.name: {"queued": s.queue.qsize(), "dropped": s.dropped, "delivered": s.delivered}
                              for s in self._subs},
        }
