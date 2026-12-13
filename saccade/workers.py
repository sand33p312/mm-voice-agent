"""Inference worker PROCESSES for ASR and TTS.

Why processes and not threads: the first real M1 benchmark showed ASR varying
133 to 325 ms and TTS 48 to 195 ms for similar inputs. Both models have Python
in their inner loops (Whisper's decoder, Piper's phonemiser), so in a thread
they compete for the GIL with the event loop that is moving 50 audio frames
and 5 video frames per second. In their own processes they run undisturbed and
the event loop stays responsive. The cost is one pipe round trip (<1 ms for a
few hundred KB of int16 audio).

Each worker loads its model ON START (in the child), warms it, then serves
calls one at a time. The parent wraps it in a proxy with the same interface as
the in-process model (`transcribe(pcm)` / `synth(text)` / `sample_rate`).
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time


def _set_interactive_qos() -> None:
    """macOS: ask for USER_INTERACTIVE quality of service, so the scheduler keeps this
    latency-critical worker on performance cores. Best effort; no-op elsewhere."""
    import sys

    if sys.platform != "darwin":
        return
    try:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        lib.pthread_set_qos_class_self_np(0x21, 0)       # QOS_CLASS_USER_INTERACTIVE
    except Exception:  # noqa: BLE001
        pass


def _worker_main(conn, kind: str, backend: str, env: dict) -> None:
    import os

    os.environ.update(env)
    _set_interactive_qos()
    try:
        if kind == "asr":
            from .asr import make_asr
            model = make_asr(backend)
        else:
            from .tts import make_tts
            model = make_tts(backend)
        warm_ms = model.warm()
        conn.send(("ready", {"name": model.name, "warm_ms": warm_ms,
                             "sample_rate": getattr(model, "sample_rate", 16000)}))
    except Exception as e:  # noqa: BLE001
        conn.send(("error", repr(e)))
        return
    while True:
        try:
            method, args = conn.recv()
        except EOFError:
            return
        if method == "quit":
            return
        try:
            t0 = time.perf_counter()
            result = getattr(model, method)(*args)
            conn.send(("ok", result, (time.perf_counter() - t0) * 1000))
        except Exception as e:  # noqa: BLE001
            conn.send(("error", repr(e), 0.0))


class ProcessWorker:
    def __init__(self, kind: str, backend: str, env: dict | None = None, start_timeout_s: float = 180.0) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, kind, backend, env or {}),
                                name=f"saccade-{kind}", daemon=True)
        self.proc.start()
        self._lock = threading.Lock()
        if not self._conn.poll(start_timeout_s):
            raise RuntimeError(f"{kind} worker did not start within {start_timeout_s}s")
        status, info = self._conn.recv()
        if status != "ready":
            raise RuntimeError(f"{kind} worker failed to load {backend!r}: {info}")
        self.name = info["name"]
        self.warm_ms = info["warm_ms"]
        self.sample_rate = info["sample_rate"]
        self.last_compute_ms = 0.0

    def call(self, method: str, *args):
        with self._lock:                       # one request at a time per worker
            self._conn.send((method, args))
            status, result, compute_ms = self._conn.recv()
        if status != "ok":
            raise RuntimeError(result)
        self.last_compute_ms = compute_ms
        return result

    def close(self) -> None:
        try:
            self._conn.send(("quit", ()))
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.terminate()


class ASRProxy:
    def __init__(self, w: ProcessWorker) -> None:
        self.w, self.name = w, w.name

    def transcribe(self, pcm):
        return self.w.call("transcribe", pcm)

    def warm(self) -> float:
        return self.w.warm_ms


class TTSProxy:
    def __init__(self, w: ProcessWorker) -> None:
        self.w, self.name, self.sample_rate = w, w.name, w.sample_rate

    def synth(self, text: str):
        return self.w.call("synth", text)

    def warm(self) -> float:
        return self.w.warm_ms


class LocalWorker:
    """Same `call` interface as ProcessWorker, for an in-process model (tests, mocks)."""

    def __init__(self, model) -> None:
        self.model = model
        self.name = model.name
        self.sample_rate = getattr(model, "sample_rate", 16000)
        self.last_compute_ms = 0.0

    def call(self, method: str, *args):
        import time as _t
        t0 = _t.perf_counter()
        try:
            return getattr(self.model, method)(*args)
        finally:
            self.last_compute_ms = (_t.perf_counter() - t0) * 1000


class StaleJob(Exception):
    """The job's turn was cancelled before a worker picked it up."""


class JobScheduler:
    """Priority scheduling of inference jobs over one or more workers.

    Found on the M1: with one recogniser, the real transcription at the end of a
    question queued behind a speculative one started at an earlier mid-sentence
    pause (ASR 140 ms when free, ~330 ms when queued, up to 1.6 s with several).
    Here:
      * jobs are ordered by priority (newest turn first; for TTS, phrase 1 first)
      * a job whose turn was cancelled is dropped before it starts (`is_stale`)
      * several workers (e.g. 2 ASR processes) let a fresh job start while a
        stale one is still finishing.
    """

    def __init__(self, workers: list, name: str) -> None:
        import asyncio
        import heapq  # noqa: F401
        from concurrent.futures import ThreadPoolExecutor

        self.name = name
        self.workers = workers
        self._threads = [ThreadPoolExecutor(1, thread_name_prefix=f"{name}{i}") for i in range(len(workers))]
        self._free = list(range(len(workers)))
        self._heap: list = []
        self._seq = 0
        self._wake: asyncio.Event | None = None
        self._task = None
        self.stats = {"jobs": 0, "dropped_stale": 0, "max_queue": 0, "busy_waits": 0}

    def _ensure_started(self) -> None:
        import asyncio

        if self._task is None:
            self._wake = asyncio.Event()
            self._task = asyncio.get_running_loop().create_task(self._dispatch(), name=f"{self.name}-sched")

    async def submit(self, method: str, args: tuple, priority: tuple, is_stale=lambda: False,
                     keep_free: int = 0, meta: dict | None = None):
        """keep_free: only dispatch if more than this many workers are free (warm-up jobs use 1
        so a real job always finds a free worker). meta: filled with queue_ms / compute_ms / worker."""
        import asyncio
        import heapq
        import time as _t

        self._ensure_started()
        fut = asyncio.get_running_loop().create_future()
        self._seq += 1
        fut.meta = meta if meta is not None else {}
        fut.meta["_t0"] = _t.perf_counter()
        fut.keep_free = keep_free
        heapq.heappush(self._heap, (priority, self._seq, method, args, is_stale, fut))
        self.stats["jobs"] += 1
        self.stats["max_queue"] = max(self.stats["max_queue"], len(self._heap))
        if not self._free:
            self.stats["busy_waits"] += 1
        self._wake.set()
        return await fut

    async def _dispatch(self) -> None:
        import asyncio
        import heapq

        loop = asyncio.get_running_loop()
        while True:
            await self._wake.wait()
            self._wake.clear()
            while self._heap and self._free:
                item = heapq.heappop(self._heap)
                _, _, method, args, is_stale, fut = item
                if fut.cancelled():
                    continue
                if is_stale():
                    self.stats["dropped_stale"] += 1
                    fut.set_exception(StaleJob())
                    continue
                if len(self._free) <= fut.keep_free:
                    heapq.heappush(self._heap, item)      # not now: keep a worker free for real work
                    break
                import time as _t
                fut.meta["queue_ms"] = round((_t.perf_counter() - fut.meta.pop("_t0")) * 1000, 1)
                fut.meta["worker"] = self._free[0]
                i = self._free.pop(0)
                cf = loop.run_in_executor(self._threads[i], self.workers[i].call, method, *args)
                cf.add_done_callback(lambda f, i=i, fut=fut: self._done(i, f, fut))

    def _done(self, i: int, f, fut) -> None:
        self._free.append(i)
        fut.meta["compute_ms"] = round(getattr(self.workers[i], "last_compute_ms", 0.0), 1)
        if not fut.done():
            if f.exception() is not None:
                fut.set_exception(f.exception())
            else:
                fut.set_result(f.result())
        self._wake.set()
