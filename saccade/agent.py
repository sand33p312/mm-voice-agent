"""Phase 3: the turn pipeline (ASR -> VLM stream -> phrase chunker -> TTS stream).

One `Turn` per answer attempt. Timeline (server clock, ms):

  end_t        TRUE end of the user's speech (last voiced VAD window)   <- TTFAB starts here
  paused_t     VAD SpeechPaused (64 ms of silence): the turn starts SPECULATIVELY
  asr_*        Whisper on the whole utterance (dedicated thread)
  llm_request  Groq stream opened: text path (scene description) or image path
  llm_first    first token
  phrase1      first speakable phrase complete (3 to 6 words)
  tts1         first phrase synthesised (dedicated TTS thread, overlaps with the LLM)
  commit       turn-taking decision: enough silence for THIS transcript (endpoint.py)
  first_audio  first audio byte sent to the client                       <- TTFAB ends here
  played       client reports the first sample actually playing ("mouth-to-ear")

Speculation: the turn starts after only 64 ms of silence, and its audio is held
until `commit`. If the user resumes speaking first, the turn is cancelled and
nothing was played (cost: some tokens). Cancellation is by epoch: every chunk
carries its turn id, stale ones are dropped on the server and in the browser.
"""
from __future__ import annotations

import asyncio
import collections
import re
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx
import numpy as np

from .bus import Bus
from .clock import LOOP_LAG, now_ms
from .endpoint import PhraseChunker, commit_delay_ms, completeness, is_filler
from .events import SpeechCandidate, SpeechCandidateRejected, SpeechPaused, SpeechResumed, SpeechStarted
from .llm import LLMClient, LLMError
from .protocol import encode_out
from .scene import GROQ_IMAGE_COST, SceneMemory, VisualContext
from .workers import JobScheduler, StaleJob

log = logging.getLogger("saccade.agent")

SYSTEM_PROMPT = (
    "You are Saccade, a real-time voice assistant that can see the user through their webcam. "
    "Each message gives you what the camera shows (a description of the current view, or the image itself) "
    "and what the user just said, transcribed from speech (it may contain small recognition errors). "
    "Reply the way a person talks: one or two short sentences, put the answer first, no lists, no markdown, "
    "no emojis. Speak as if you are looking at the scene yourself; never mention descriptions or images. "
    "If what they ask about is not visible, say so briefly. For small talk, just chat naturally."
)

AUDIO_CHUNK_MS = 100
_BACKCHANNEL = {"okay", "ok", "yeah", "yep", "yes", "mhm", "mm", "hmm", "uh", "huh", "right", "sure", "alright",
                "cool", "nice", "got", "it", "i", "see"}


@dataclass
class Turn:
    id: int
    utterance_id: int
    end_t: float
    paused_t: float
    audio: np.ndarray
    marks: dict = field(default_factory=dict)
    transcript: str = ""
    response: str = ""
    sent_text: str = ""
    path: str = ""
    path_reason: str = ""
    keyframe_id: int | None = None
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    cancel_reason: str = ""
    task: asyncio.Task | None = None
    subtasks: list = field(default_factory=list)
    llm_backend: str = ""
    detail: dict = field(default_factory=dict)     # worker queue/compute times, hedging, ...
    audio_sent_ms: float = 0.0
    sample_rate: int = 0

    def mark(self, name: str, t: float | None = None) -> None:
        self.marks.setdefault(name, round(t if t is not None else now_ms(), 2))

    def trace(self) -> dict:
        m = self.marks
        rel = {k: round(v - self.end_t, 1) for k, v in m.items()}
        stages = {}

        def span(a, b, name):
            if a in m and b in m:
                stages[name] = round(m[b] - m[a], 1)
        span("end", "paused", "vad_endpoint")
        span("asr_start", "asr_end", "asr")
        span("llm_request", "llm_first", "llm_ttft")
        span("llm_first", "phrase1", "first_phrase")
        span("tts1_start", "tts1", "tts_first")
        span("tts1", "first_audio", "wait_commit_or_send")
        return {"type": "TurnTrace", "turn_id": self.id, "utterance_id": self.utterance_id,
                "transcript": self.transcript, "response": self.response, "path": self.path,
                "path_reason": self.path_reason, "keyframe_id": self.keyframe_id, "llm_backend": self.llm_backend,
                "detail": self.detail,
                "ttfab_ms": rel.get("first_audio"), "mouth_to_ear_ms": rel.get("played"),
                "cancelled": self.cancelled, "cancel_reason": self.cancel_reason,
                "completeness": completeness(self.transcript) if self.transcript else None,
                "since_end_ms": rel, "stages_ms": stages}


async def mock_llm_stream(text: str, ttft_ms: float = 110.0, tok_per_s: float = 450.0) -> AsyncIterator[str]:
    """Stand-in for Groq when there is no network (tests): realistic TTFT and token rate."""
    await asyncio.sleep(ttft_ms / 1000)
    for i, w in enumerate(text.split(" ")):
        yield (" " if i else "") + w
        await asyncio.sleep(1.3 / tok_per_s)


class Agent:
    def __init__(self, bus: Bus, scene: SceneMemory, send_json, send_bytes, llm: LLMClient | None,
                 asr: JobScheduler, tts: JobScheduler, tts_sample_rate: int, cfg, log_fn=None,
                 vad_segmenter=None, describer=None) -> None:
        self.describer = describer
        self.bus, self.scene, self.llm, self.asr, self.tts = bus, scene, llm, asr, tts
        self.tts_sample_rate = tts_sample_rate
        self.send_json, self.send_bytes = send_json, send_bytes
        self.cfg = cfg
        self.log = log_fn or (lambda obj: None)
        self.seg = vad_segmenter
        self.turn: Turn | None = None          # the current (speculative or committed) turn
        self.playing_turn: int | None = None   # turn id the client says is audible
        self.history: list[dict] = []          # [{"role": "user"/"assistant", "content": str}]
        self._ducked: int | None = None        # turn whose playback is ducked (barge-in stage 1)
        self.echo = None                       # EchoGate (session sets it): gets every chunk we play
        self._interrupted: tuple | None = None # (turn, unheard text, time) of the last barge-in
        # Adaptive end-of-turn: a user who keeps pausing mid-question (answer started, then they
        # went on) gets a longer commit wait; it relaxes again after clean turns.
        self._commit_scale = 1.0
        self._next_id = 1
        self._speaking_utt: int | None = None
        self._warm_task: asyncio.Task | None = None
        self._ttft_hist: dict[str, collections.deque] = {}     # recent first-token times per model (hedge timing)
        self.stats = {"keepwarm_jobs": 0, "hedged": 0, "hedge_won": 0, "turns": 0, "answered": 0, "speculative_cancelled": 0, "ignored": 0, "barge_ins": 0,
                      "image_path": 0, "text_path": 0, "errors": 0, "waited_for_description": 0,
                      "image_skipped_budget": 0, "ducks": 0, "ducks_undone": 0, "resumed": 0, "premature_commits": 0, "llm_deferred": 0, "llm_retries": 0, "llm_model_fallbacks": 0, "llm_fallback_gemini": 0}

    # ------------------------------------------------------------------ events
    async def run(self) -> None:
        sub = self.bus.subscribe(SpeechPaused, SpeechResumed, SpeechStarted, SpeechCandidate,
                                 SpeechCandidateRejected, maxsize=64, name="agent")
        async for ev in sub:
            try:
                if isinstance(ev, SpeechCandidate):
                    self._on_candidate(ev)
                elif isinstance(ev, SpeechCandidateRejected):
                    self._on_candidate_rejected(ev)
                elif isinstance(ev, SpeechPaused):
                    self._on_paused(ev)
                elif isinstance(ev, SpeechResumed):
                    self._on_resumed(ev)
                elif isinstance(ev, SpeechStarted):
                    self._on_started(ev)
            except Exception:  # noqa: BLE001
                log.exception("agent event handling failed")

    def _on_paused(self, ev: SpeechPaused) -> None:
        self._speaking_utt = None
        cur = self.turn
        if cur and not cur.cancelled and cur.utterance_id == ev.utterance_id and not cur.committed.is_set():
            self.cancel(cur, "superseded by a longer pause")
        t = Turn(id=self._next_id, utterance_id=ev.utterance_id, end_t=ev.end_t, paused_t=ev.t, audio=ev.audio)
        self._next_id += 1
        t.mark("end", ev.end_t)
        t.mark("paused", ev.t)
        self.turn = t
        self.stats["turns"] += 1
        t.task = asyncio.create_task(self._pipeline(t), name=f"turn-{t.id}")

    def _on_resumed(self, ev: SpeechResumed) -> None:
        self._speaking_utt = ev.utterance_id
        cur = self.turn
        if cur and not cur.cancelled and cur.utterance_id == ev.utterance_id:
            if not cur.committed.is_set():
                self.stats["speculative_cancelled"] += 1
                self.cancel(cur, "user kept talking (speculative turn dropped, nothing played)")
            else:
                # the user was not done: they paused mid-question and we answered too early
                self._commit_scale = min(2.0, self._commit_scale + 0.25)
                self.stats["premature_commits"] += 1
                self.barge_in(cur, "user resumed while the answer was playing", onset_t=ev.resume_t or None)

    def _start_keepwarm(self, utterance_id: int) -> None:
        """Warm the ASR and TTS workers WHILE the user is speaking (idle time for them).

        Found on the M1: the first inference after a few idle seconds ran 2 to 10x
        slower (ASR 300 to 1,600 ms instead of ~140 ms) because the chip clocks down;
        turns right after a speculative job were fast. Tiny low-priority jobs during
        the utterance keep it at full speed for the real job at the end. Jobs are
        dropped as soon as the user pauses, so they never delay the real work."""
        if self._warm_task and not self._warm_task.done():
            self._warm_task.cancel()

        async def loop():
            speaking = lambda: self._speaking_utt == utterance_id  # noqa: E731
            ticks = 0
            while speaking() and ticks < 12:
                for sched in (self.asr, self.tts):
                    asyncio.create_task(self._warm_job(sched, speaking))
                ticks += 1
                await asyncio.sleep(self.cfg.keepwarm_interval_s)
        self._warm_task = asyncio.create_task(loop())

    async def _warm_job(self, sched, speaking) -> None:
        try:
            # (1, ...) sorts after all real jobs; keep_free=1 on multi-worker pools so a warm-up
            # never occupies the worker a real job needs, and never runs beside it on the GPU
            await sched.submit("keepwarm", (), (1, 0), lambda: not speaking(),
                               keep_free=1 if len(sched.workers) > 1 else 0)
            self.stats["keepwarm_jobs"] += 1
        except Exception:  # noqa: BLE001  (StaleJob when the user already paused)
            pass

    def _on_started(self, ev: SpeechStarted) -> None:
        """New speech while a turn is still being produced or is audible: stop it."""
        self._speaking_utt = ev.utterance_id
        if self.cfg.keepwarm_interval_s > 0:
            self._start_keepwarm(ev.utterance_id)
        cur = self.turn
        if cur is None or cur.cancelled:
            return
        audible = self.playing_turn == cur.id
        still_producing = "done" not in cur.marks
        if not (audible or still_producing):
            return
        if cur.committed.is_set():
            self.barge_in(cur, "user started speaking over the answer", onset_t=ev.onset_t)
        else:
            self.cancel(cur, "new utterance started")

    # ---- barge-in, stage 1: duck on the first voiced window, undo if it does not confirm
    def _audible_turn(self) -> Turn | None:
        cur = self.turn
        if cur is not None and not cur.cancelled and self.playing_turn == cur.id:
            return cur
        return None

    def _on_candidate(self, ev: SpeechCandidate) -> None:
        t = self._audible_turn()
        if t is None or self._ducked == t.id:
            return
        self._ducked = t.id
        t.marks["duck"] = round(now_ms(), 2)          # latest duck (an earlier one may have been withdrawn)
        self.stats["ducks"] += 1
        gain = getattr(self.cfg, "duck_gain", 0.15)
        if self.echo is not None:
            self.echo.out_gain = gain
        self.send_json({"type": "duck", "turn_id": t.id, "gain": gain, "onset_t": ev.onset_t, "server_t": now_ms()})

    def _on_candidate_rejected(self, ev: SpeechCandidateRejected) -> None:
        if self._ducked is None:
            return
        tid, self._ducked = self._ducked, None
        self.stats["ducks_undone"] += 1
        if self.echo is not None:
            self.echo.out_gain = 1.0
        self.send_json({"type": "duck", "turn_id": tid, "gain": 1.0, "server_t": now_ms()})

    def on_client_playback(self, msg: dict) -> None:
        """Client playback events: start (first sample audible), end, flushed."""
        tid, event = msg.get("turn_id"), msg.get("event")
        if self.echo is not None:
            self.echo.playback(tid, event, msg.get("t"))
        t = self.turn if self.turn and self.turn.id == tid else None
        if event == "start":
            self.playing_turn = tid
            if self.seg is not None:
                self.seg.agent_speaking = True
            if t is not None:
                t.mark("played")
                self._publish_trace(t)
        elif event in ("end", "flushed"):
            if self.playing_turn == tid:
                self.playing_turn = None
                if self.seg is not None:
                    self.seg.agent_speaking = False
            if t is not None and event == "flushed":
                t.mark("client_flushed")
                self._publish_trace(t)

    # ------------------------------------------------------------------ control
    def cancel(self, t: Turn, reason: str) -> None:
        if t.cancelled:
            return
        t.cancelled, t.cancel_reason = True, reason
        t.mark("cancelled")
        t.committed.set()                        # release anything waiting on the gate
        for task in [t.task, *t.subtasks]:
            if task is not None and not task.done():
                task.cancel()
        self.send_json({"type": "stop", "turn_id": t.id, "reason": reason, "server_t": now_ms()})
        self.log({"type": "turn_cancelled", "turn_id": t.id, "reason": reason})
        self._publish_trace(t)

    def barge_in(self, t: Turn, reason: str, onset_t: float | None = None) -> None:
        """Barge-in, stage 2 (confirmed speech): stop playback on the client and cancel the LLM
        stream and TTS jobs. Timings are logged for bench/bargein_bench.py."""
        now = now_ms()
        self.stats["barge_ins"] += 1
        t.mark("barge_in")
        unheard = self._truncate_history_to_heard(t)
        self._interrupted = (t, unheard, now)
        self._ducked = None
        info = {"onset_t": onset_t, "duck_t": t.marks.get("duck"), "stop_t": now}
        if onset_t is not None:
            info["detect_ms"] = round(now - onset_t, 1)
            if "duck" in t.marks:
                info["duck_ms"] = round(t.marks["duck"] - onset_t, 1)
        t.detail["barge_in"] = info
        self.log({"type": "barge_in", "turn_id": t.id, **info})
        self.cancel(t, reason)

    def _truncate_history_to_heard(self, t: Turn) -> str:
        """Keep only what the user could actually have heard of an interrupted answer.
        Returns the unheard rest, from the start of the sentence that was cut."""
        if not t.sent_text or "played" not in t.marks:
            return ""
        heard_ms = max(0.0, now_ms() - t.marks["played"])
        frac = min(1.0, heard_ms / max(1.0, t.audio_sent_ms))
        words = t.sent_text.split()
        n_heard = max(1, int(len(words) * frac))
        heard = " ".join(words[:n_heard])
        for h in reversed(self.history):
            if h["role"] == "assistant" and h.get("turn_id") == t.id:
                h["content"] = heard + " (interrupted)"
                break
        else:   # interrupted before the answer was complete: record what was heard
            self.history += [{"role": "user", "content": t.transcript},
                             {"role": "assistant", "content": heard + " (interrupted)", "turn_id": t.id}]
            self.history = self.history[-12:]
        # unheard part, restarting at the sentence the cut fell in
        full = (t.response or t.sent_text).strip()
        sentences = re.split(r"(?<=[.!?])\s+", full)
        pos, out = 0, []
        for sent in sentences:
            n = len(sent.split())
            if pos + n > n_heard or out:
                out.append(sent)
            pos += n
        return " ".join(out).strip()

    # ---- false barge-in: echo, cough or a backchannel ("okay", "mm-hmm") -> resume the answer
    def _is_false_barge_in(self, text: str) -> bool:
        if self._interrupted is None:
            return False
        prev, unheard, at = self._interrupted
        if not unheard or now_ms() - at > getattr(self.cfg, "resume_window_s", 4.0) * 1000:
            return False
        words = re.findall(r"[a-z']+", text.lower())
        if not words or is_filler(text):
            return True
        if len(words) <= 2 and all(w in _BACKCHANNEL for w in words):
            return True
        # our own voice leaking back: the transcript is a stretch of what we were saying
        said = re.findall(r"[a-z']+", (prev.response or "").lower())
        if len(words) < 3:
            return False
        for i in range(len(said) - len(words) + 1):
            if sum(a == b for a, b in zip(said[i:i + len(words)], words)) >= len(words) - 1:
                return True
        return False

    def _resume(self, t: Turn, why: str) -> None:
        prev, unheard, _ = self._interrupted
        self._interrupted = None
        self.stats["resumed"] += 1
        self.cancel(t, f"false barge-in ({why}): resuming the interrupted answer")
        r = Turn(id=self._next_id, utterance_id=t.utterance_id, end_t=now_ms(), paused_t=now_ms(),
                 audio=np.zeros(0, np.int16))
        self._next_id += 1
        r.path, r.path_reason, r.response = "resume", f"resumed turn {prev.id} after {why}", unheard
        r.transcript = prev.transcript
        r.committed.set()
        self.turn = r
        q: asyncio.Queue = asyncio.Queue()
        for sent in re.split(r"(?<=[.!?])\s+", unheard):
            if sent.strip():
                q.put_nowait(sent.strip())
        q.put_nowait(None)

        async def run():
            await self._speak(r, q)
            if not r.cancelled:
                r.mark("done")
                for h in reversed(self.history):
                    if h["role"] == "assistant" and h.get("turn_id") == prev.id:
                        h["content"] = (prev.response or "").strip()
                        break
        r.task = asyncio.create_task(run(), name=f"resume-{r.id}")
        self.send_json({"type": "resumed", "turn_id": r.id, "from_turn": prev.id, "why": why, "text": unheard})
        self.log({"type": "resumed", "turn_id": r.id, "from_turn": prev.id, "why": why})

    # ------------------------------------------------------------------ pipeline
    async def _pipeline(self, t: Turn) -> None:
        try:
            # 1. ASR on the whole utterance (pre-roll + speech); newest turn first, stale jobs dropped
            t.mark("asr_start")
            meta: dict = {}
            text = await self.asr.submit("transcribe", (t.audio,), (-t.id, 0), lambda: t.cancelled, meta=meta)
            t.detail["asr"] = {k: v for k, v in meta.items() if not k.startswith("_")}
            t.mark("asr_end")
            t.transcript = text
            self.send_json({"type": "transcript", "turn_id": t.id, "text": text, "completeness": completeness(text)})
            if self._is_false_barge_in(text):
                self._resume(t, "no words" if not text.strip() else f"heard {text.strip()!r}")
                return
            if not text or is_filler(text):
                self.stats["ignored"] += 1
                self.cancel(t, "nothing to answer (empty or filler)")
                return
            # 2. turn-taking gate: commit after enough silence for THIS transcript
            commit_at = t.end_t + commit_delay_ms(text) * self._commit_scale
            t.subtasks.append(asyncio.create_task(self._commit_timer(t, commit_at)))
            # Every request counts against the provider's requests-per-day limit (Groq free tier:
            # 100 per model per day). A transcript that sounds unfinished ("and the...") waits a full
            # second at the commit gate and the user usually goes on talking, so its speculative
            # request would be wasted. Start it only shortly before the gate opens; complete-sounding
            # questions (the common case) still start at once.
            if completeness(text) == "incomplete":
                lead = getattr(self.cfg, "llm_lead_ms", 300)
                delay = (commit_at - lead - now_ms()) / 1000
                if delay > 0:
                    self.stats["llm_deferred"] += 1
                    await asyncio.sleep(delay)
            # 3. prompt: history + camera context + transcript
            ctx = await self._visual_context(t)
            t.path, t.path_reason, t.keyframe_id = ctx.mode, ctx.reason, ctx.keyframe_id
            self.stats["image_path" if ctx.mode == "image" else "text_path"] += 1
            messages = self._messages(text, ctx)
            # 4. stream LLM -> chunker -> TTS queue
            phrases: asyncio.Queue = asyncio.Queue()
            tts_task = asyncio.create_task(self._speak(t, phrases))
            t.subtasks.append(tts_task)
            chunker = PhraseChunker()
            LOOP_LAG.ensure_started()
            t.mark("llm_request")
            async for delta in self._llm_stream(messages, text, t):
                if "llm_first" not in t.marks:
                    t.mark("llm_first")
                    # was our own event loop stalled while we waited? (vs. network / provider)
                    t.detail["loop_lag_max_ms"] = round(LOOP_LAG.max_between(t.marks["llm_request"],
                                                                             t.marks["llm_first"]), 1)
                t.response += delta
                self.send_json({"type": "response_delta", "turn_id": t.id, "text": delta})
                for p in chunker.feed(delta):
                    t.mark("phrase1")
                    phrases.put_nowait(p)
            for p in chunker.flush():
                t.mark("phrase1")
                phrases.put_nowait(p)
            t.mark("llm_done")
            phrases.put_nowait(None)
            await tts_task
            if not t.cancelled:
                t.mark("done")
                self.stats["answered"] += 1
                self._commit_scale = max(1.0, self._commit_scale - 0.05)
                self.history += [{"role": "user", "content": text},
                                 {"role": "assistant", "content": t.response.strip(), "turn_id": t.id}]
                self.history = self.history[-12:]
                self._publish_trace(t)
        except (asyncio.CancelledError, StaleJob):
            for task in t.subtasks:
                task.cancel()
        except Exception as e:  # noqa: BLE001
            self.stats["errors"] += 1
            log.exception("turn %s failed", t.id)
            self.send_json({"type": "error", "turn_id": t.id, "message": str(e)[:300]})
            self.cancel(t, f"error: {e!r}"[:200])

    async def _commit_timer(self, t: Turn, commit_at: float) -> None:
        delay = (commit_at - now_ms()) / 1000
        if delay > 0:
            await asyncio.sleep(delay)
        if not t.cancelled:
            t.mark("commit")
            t.committed.set()

    def _messages(self, text: str, ctx) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs += [{"role": h["role"], "content": h["content"]} for h in self.history[-8:]]
        if ctx.mode == "text":
            if ctx.description:
                cam = f"[Camera view, current]\n{ctx.description}"
            else:
                cam = "[Camera: no view available]"
            msgs.append({"role": "user", "content": f"{cam}\n\n[User said]\n{text}"})
        else:
            note = (f"[Earlier camera description, may be outdated]\n{ctx.description}\n\n"
                    if ctx.description else "")
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": f"{note}[Current camera frame attached]\n\n[User said]\n{text}"},
                LLMClient.image_part(ctx.image)]})
        return msgs

    async def _visual_context(self, t: Turn) -> VisualContext:
        """Choose text or image path. Two free-tier refinements (from the first M1 benchmark):
        * if the current keyframe's description is being made and is about to finish,
          wait for it (cheaper and usually faster than a fresh image request);
        * if Groq's per-minute token budget cannot afford an image, answer from the
          last description instead of failing with HTTP 429."""
        ctx = self.scene.context()
        if ctx.mode == "image" and ctx.reason == "description pending" and self.describer is not None:
            rem = self.describer.expected_remaining_ms(ctx.keyframe_id)
            ev = self.describer.described_event.get(ctx.keyframe_id)
            if rem is not None and ev is not None and rem <= self.cfg.await_description_ms:
                t0 = now_ms()
                try:
                    await asyncio.wait_for(ev.wait(), (rem + 80) / 1000)
                    ctx = self.scene.context()
                    if ctx.mode == "text":
                        ctx.reason = f"waited {now_ms() - t0:.0f} ms for the description"
                        self.stats["waited_for_description"] += 1
                except asyncio.TimeoutError:
                    pass
                t.mark("desc_wait_end")
        vision = self.cfg.chat_model or getattr(self.cfg, "groq_model", "")
        if ctx.mode == "image" and self.llm is not None and self.llm.groq_key and ctx.description \
                and (not self._budget(vision).can_afford(GROQ_IMAGE_COST,
                                                         reserve=getattr(self.cfg, "image_turn_reserve_tokens", 0))
                     or not self._available(vision)):
            self.stats["image_skipped_budget"] += 1
            ctx = VisualContext("text", "image over free-tier budget: last description (may be outdated)",
                                ctx.description + "\n(This view may be a few seconds old.)",
                                ctx.description_age_ms, None, ctx.keyframe_id)
        return ctx

    async def _llm_stream(self, messages: list[dict], text: str, t: Turn) -> AsyncIterator[str]:
        if self.cfg.chat_backend == "mock" or self.llm is None:
            t.llm_backend = "mock"
            async for d in mock_llm_stream(f"It looks like a green mug next to a red ball. "
                                           f"You asked: {text.strip()} Anything else?"):
                yield d
            return
        from .llm import estimate_input_tokens

        need = estimate_input_tokens(messages)
        chain = [m for m in self._model_chain(messages)
                 if self._available(m) and self._budget(m).can_afford(need)]
        last_err: Exception | None = None
        for i, model in enumerate(chain):
            backup = chain[i + 1] if i + 1 < len(chain) else None
            for attempt in (1, 2):
                yielded = False
                try:
                    async for d in self._hedged(model, backup, messages, t):
                        yielded = True
                        yield d
                    return
                except LLMError as e:
                    if yielded:
                        raise
                    last_err = e
                    if e.status == 429 and attempt == 1 and e.retry_after_s is not None and e.retry_after_s <= 1.2:
                        self.stats["llm_retries"] += 1
                        await asyncio.sleep(e.retry_after_s)
                        continue
                    if e.status in (400, 404) and hasattr(self.llm, "block"):
                        self.llm.block(model, 3600)          # model gone or request shape rejected
                    self.stats["llm_model_fallbacks"] += 1
                    log.warning("turn %d: %s failed (%s), trying the next model", t.id, model, e)
                    break
                except (httpx.HTTPError, asyncio.TimeoutError) as e:
                    if yielded:
                        raise
                    last_err = e
                    self.stats["llm_model_fallbacks"] += 1
                    break
        # every Groq model is rate-limited or failing: Gemini (slower, but an answer)
        self.stats["llm_fallback_gemini"] += 1
        t.llm_backend = "gemini (groq unavailable)"
        t.detail["groq_error"] = repr(last_err)[:160] if last_err else "all groq models over budget"
        async for d in self.llm.gemini_stream(messages, max_tokens=self.cfg.answer_max_tokens):
            yield d

    # -- model chain helpers (tolerant of test doubles without per-model budgets)
    def _model_chain(self, messages: list[dict]) -> list[str]:
        vision = self.cfg.chat_model or getattr(self.cfg, "groq_model", "") or getattr(self.llm, "groq_model", "")
        has_image = any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
                        for m in messages)
        if has_image:
            return [vision]
        text = [m.strip() for m in (getattr(self.cfg, "groq_text_models", "") or "").split(",") if m.strip()]
        if self.cfg.chat_model:
            text = [self.cfg.chat_model] + [m for m in text if m != self.cfg.chat_model]
        return text or [vision]

    def _available(self, model: str) -> bool:
        f = getattr(self.llm, "available", None)
        return f(model) if f else True

    def _requests_left(self, model: str) -> int | None:
        b = self._budget(model) if hasattr(self.llm, "budget") else None
        return getattr(b, "remaining_requests", None) if b is not None else None

    def _budget(self, model: str):
        f = getattr(self.llm, "budget", None)
        return f(model) if f else self.llm.groq_budget

    def _hedge_after_s(self, model: str, messages: list[dict]) -> float | None:
        """When to send the hedge. Never for image requests (a duplicate image costs ~1,800 input tokens
        of the per-minute budget). Otherwise after max(hedge_after_ms, 1.8 x this model's recent median
        first token), so a model that is normally slower (gpt-oss: ~400 ms) is not hedged on every turn."""
        if self.cfg.hedge_after_ms <= 0:
            return None
        if any(isinstance(m.get("content"), list) for m in messages):
            return None
        hist = sorted(self._ttft_hist.get(model, ()))
        after = self.cfg.hedge_after_ms
        if len(hist) >= 3:
            after = min(800.0, max(after, 1.8 * hist[len(hist) // 2]))
        return after / 1000

    def _stream(self, model: str, messages: list[dict], lane: str = "turn", info: dict | None = None):
        return self.llm.groq_stream(messages, max_tokens=self.cfg.answer_max_tokens, temperature=0.3,
                                    model=model or None, lane=lane, info=info)

    async def _hedged(self, model: str, backup: str | None, messages: list[dict], t: Turn) -> AsyncIterator[str]:
        """Hedged request ("The Tail at Scale", Dean and Barroso): if the first token has not
        arrived after `hedge_after_ms` (Groq's median is ~120 ms), send the request again on an
        INDEPENDENT connection and stream whichever answers first; the loser is cancelled.
        Run 5 showed why the connection matters: hedges sent over the same HTTP/2 connection never
        won once in 12 tries, because a stall on that connection holds every stream on it.
        `hedge_model="next"` races the next model in the chain instead (separate budget)."""
        from .llm import estimate_input_tokens

        q: asyncio.Queue = asyncio.Queue()
        names = [model]
        infos: list[dict] = [{}, {}]

        async def pump(idx: int, name: str) -> None:
            try:
                async for d in self._stream(name, messages, ("turn", "hedge")[idx], infos[idx]):
                    await q.put((idx, d))
                await q.put((idx, None))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                await q.put((idx, e))

        t.llm_backend = f"groq:{model}"
        tasks = [asyncio.create_task(pump(0, model))]
        t.subtasks.extend(tasks)
        winner, failed = None, set()
        hedge_s = self._hedge_after_s(model, messages)
        if self._requests_left(model) is not None and self._requests_left(model) < 40:
            hedge_s = None                         # requests-per-day nearly used up: no duplicates
        if getattr(self.cfg, "hedge_model", "same") == "next":
            hedge_to = backup or (model if not hasattr(self.llm, "budget") else None)
        else:
            hedge_to = model                       # same model, independent connection
        try:
            while True:
                can_hedge = (winner is None and len(tasks) == 1 and hedge_s is not None and hedge_to is not None
                             and self._available(hedge_to)
                             and self._budget(hedge_to).can_afford(estimate_input_tokens(messages), reserve=600))
                try:
                    idx, item = await asyncio.wait_for(q.get(), hedge_s if can_hedge else None)
                except asyncio.TimeoutError:
                    names.append(hedge_to)
                    tasks.append(asyncio.create_task(pump(1, hedge_to)))
                    t.subtasks.append(tasks[-1])
                    t.mark("hedge_sent")
                    t.detail["hedged"] = hedge_to
                    self.stats["hedged"] += 1
                    continue
                if winner is None:
                    if isinstance(item, Exception):
                        failed.add(idx)
                        if len(failed) == len(tasks):
                            raise item
                        continue
                    winner = idx
                    t.llm_backend = f"groq:{names[idx]}"
                    t.detail["llm"] = infos[idx]
                    ft = infos[idx].get("first_token_ms")
                    if ft is not None:
                        self._ttft_hist.setdefault(names[idx], collections.deque(maxlen=20)).append(ft)
                    if idx == 1:
                        self.stats["hedge_won"] += 1
                        t.detail["hedge_won"] = True
                    for k, task in enumerate(tasks):
                        if k != idx:
                            task.cancel()
                if idx != winner:
                    continue
                if item is None:
                    t.detail["llm"] = {**infos[winner]}
                    if len(tasks) > 1:
                        t.detail["llm_loser"] = infos[1 - winner]
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            for task in tasks:
                task.cancel()

    async def _speak(self, t: Turn, phrases: asyncio.Queue) -> None:
        try:
            await self._speak_inner(t, phrases)
        except (asyncio.CancelledError, StaleJob):
            pass

    async def _speak_inner(self, t: Turn, phrases: asyncio.Queue) -> None:
        sr = self.tts_sample_rate
        t.sample_rate = sr
        chunk = int(sr * AUDIO_CHUNK_MS / 1000)
        seq = 0
        first = True
        while True:
            p = await phrases.get()
            if p is None or t.cancelled:
                break
            if first:
                t.mark("tts1_start")
            try:     # newest turn first, phrase 1 before phrase 2; cancelled turns' jobs are dropped
                meta: dict = {}
                pcm = await self.tts.submit("synth", (p,), (-t.id, seq), lambda: t.cancelled, meta=meta)
                if first:
                    t.detail["tts1"] = {k: v for k, v in meta.items() if not k.startswith("_")}
            except StaleJob:
                return
            if first:
                t.mark("tts1")
            await t.committed.wait()               # speculative audio is held until the turn is confirmed
            if t.cancelled:
                return
            if self.echo is not None:
                self.echo.add_reference(t.id, pcm, sr)
            for i in range(0, len(pcm), chunk):
                self.send_bytes(encode_out(t.id, seq, sr, pcm[i:i + chunk].tobytes()))
                seq += 1
                if first:
                    t.mark("first_audio")
                    self._publish_trace(t)
                    first = False
            t.sent_text += (" " if t.sent_text else "") + p
            t.audio_sent_ms += len(pcm) * 1000 / sr
        if not t.cancelled:
            self.send_bytes(encode_out(t.id, seq, sr, b"", last=True))

    def _publish_trace(self, t: Turn) -> None:
        tr = t.trace()
        self.send_json(tr)
        self.log(tr)
