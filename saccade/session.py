"""A Session is one user conversation. It owns an event bus and the actors that
run on it, and outlives individual WebSocket connections (so a page reload or
a network blip resumes the same conversation).

Actors:
  ingest (inline)   decode frames, repair sequence gaps, publish AudioFrame / VideoFrame
  vad_actor         AudioFrame -> Silero -> SpeechStarted/Paused/Resumed/Ended + VADLevel
  vision_actor      VideoFrame -> features -> KeyframeSelector -> KeyframeSelected / SceneRestored
  describer         KeyframeSelected -> VLM in the background -> SceneDescribed
  notifier          speech + vision events -> JSON to the client HUD
  sender            the ONLY task that writes to the socket (ordering, no interleaving)
  stats_loop        1 Hz stats to the client
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import time
import uuid
from dataclasses import fields

import numpy as np

from .bus import Bus
from .clock import now_ms
from .config import Config
from .events import (AudioFrame, ClientConnected, ClientDisconnected, Event, KeyframeSelected, SceneDescribed,
                     SceneRestored, SpeechEnded, SpeechPaused, SpeechResumed, SpeechStarted, VADLevel, VideoFrame)
from .agent import Agent
from .llm import LLMClient
from .scene import SceneDescriber, SceneMemory
from .recorder import Recorder
from .protocol import KIND_AUDIO_IN, KIND_VIDEO_IN, ProtocolError, decode_in
from .vad import SegmenterParams, SileroVAD, StreamingVAD
from .echo import EchoGate
from .vision import Keyframe, KeyframeSelector, SelectorParams, analyse_jpeg, encode_for_vlm, thumbnail_jpeg

log = logging.getLogger("saccade.session")


class Session:
    def __init__(self, cfg: Config, session_id: str | None = None, llm: LLMClient | None = None,
                 speech=None) -> None:
        self.cfg = cfg
        self.llm = llm
        self.speech = speech           # shared SpeechModels (ASR + TTS + their threads), loaded once
        self.id = session_id or uuid.uuid4().hex[:12]
        self.bus = Bus()
        self.ws = None
        self.connected = False
        self.last_rx = time.monotonic()
        self.disconnected_at: float | None = None
        self._out: asyncio.Queue = asyncio.Queue(maxsize=1024)
        self._tasks: list[asyncio.Task] = []
        self._conn_tasks: list[asyncio.Task] = []
        self.vad = StreamingVAD(SileroVAD(), SegmenterParams(
            threshold_on=cfg.vad_threshold_on, threshold_off=cfg.vad_threshold_off,
            confirm_threshold=cfg.vad_confirm_threshold,
            min_speech_ms=cfg.vad_min_speech_ms, pause_ms=cfg.vad_pause_ms, end_ms=cfg.vad_end_ms,
            preroll_ms=cfg.vad_preroll_ms, max_utterance_s=cfg.vad_max_utterance_s,
            speaking_boost=cfg.vad_speaking_boost, barge_confirm_threshold=cfg.vad_barge_confirm_threshold,
            barge_min_speech_ms=cfg.vad_barge_min_speech_ms))
        self.stats = {"audio_frames": 0, "audio_gap_frames": 0, "video_frames": 0, "video_dropped_rate": 0,
                      "bad_frames": 0, "connections": 0, "client_rtt_ms": None, "vad_ms_per_window": 0.0,
                      "out_dropped": 0}
        self.scene = SceneMemory()
        self.selector = KeyframeSelector(SelectorParams())
        self.describer = SceneDescriber(self.bus, self.scene, llm,
                                        [b.strip() for b in cfg.describer_backends.split(",") if b.strip()],
                                        cfg.describer_min_interval_s, cfg.describer_timeout_s, cfg.groq_reserve_tokens)
        self.echo = EchoGate(threshold=cfg.echo_gate_threshold) if cfg.echo_gate_threshold > 0 else None
        self.agent = Agent(self.bus, self.scene, self.send_json, self.send_bytes, llm,
                           speech.asr, speech.tts, speech.tts_sample_rate, cfg, self.log,
                           self.vad.seg, self.describer) if speech is not None else None
        if self.agent is not None:
            self.agent.echo = self.echo
        self.vision_stats = {"frames_analysed": 0, "keyframes": 0, "state": "stable", "analysis_ms": 0.0}
        self.recorder: Recorder | None = None
        self._audio_ms = 0.0
        self._audio_seq: int | None = None
        self._video_seq: int | None = None
        self._last_video_t = -1e9
        self._log_file = None
        cfg.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_file = open(cfg.log_dir / f"session-{self.id}.jsonl", "a", buffering=1)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._vad_actor(), name="vad"),
                       asyncio.create_task(self._vision_actor(), name="vision"),
                       asyncio.create_task(self.describer.run(), name="describer"),
                       asyncio.create_task(self._notifier(), name="notifier")]
        if self.agent is not None:
            self._tasks.append(asyncio.create_task(self.agent.run(), name="agent"))

    def attach(self, ws) -> bool:
        resumed = self.stats["connections"] > 0
        self.ws = ws
        self.connected = True
        self.disconnected_at = None
        self.last_rx = time.monotonic()
        self.stats["connections"] += 1
        # A new connection starts a new audio timeline: reset VAD + sequence tracking.
        self.vad.reset()
        self.vad.seg._reset_to_silence()
        self._audio_seq = self._video_seq = None
        while not self._out.empty():
            self._out.get_nowait()
        if self.cfg.record:
            self.recorder = Recorder(self.cfg.record_dir, self.id)
            log.info("recording session to %s", self.recorder.dir)
        self._conn_tasks = [asyncio.create_task(self._sender(ws), name="sender"),
                            asyncio.create_task(self._stats_loop(), name="stats")]
        self.bus.publish(ClientConnected(session_id=self.id, resumed=resumed))
        return resumed

    def detach(self, reason: str) -> None:
        if not self.connected:
            return
        self.connected = False
        self.ws = None
        self.disconnected_at = time.monotonic()
        for t in self._conn_tasks:
            t.cancel()
        self._conn_tasks = []
        self.bus.publish(ClientDisconnected(session_id=self.id, reason=reason))
        self.log({"type": "disconnect", "reason": reason})
        if self.recorder is not None:
            path = self.recorder.close()
            log.info("recording saved: %s", path)
            self.recorder = None

    async def close(self) -> None:
        self.detach("session closed")
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t
        if self._log_file:
            self._log_file.close()

    # ------------------------------------------------------------------ outbound
    def send_json(self, obj: dict) -> None:
        self._enqueue(("text", json.dumps(obj, separators=(",", ":"))))

    def send_bytes(self, data: bytes) -> None:
        self._enqueue(("bytes", data))

    def _enqueue(self, item) -> None:
        if not self.connected:
            return
        try:
            self._out.put_nowait(item)
        except asyncio.QueueFull:
            self.stats["out_dropped"] += 1

    async def _sender(self, ws) -> None:
        try:
            while True:
                kind, data = await self._out.get()
                if kind == "text":
                    await ws.send_str(data)
                else:
                    await ws.send_bytes(data)
        except (ConnectionResetError, RuntimeError, asyncio.CancelledError):
            pass

    # ------------------------------------------------------------------ inbound
    def on_binary(self, data: bytes) -> None:
        self.last_rx = time.monotonic()
        t = now_ms()
        try:
            fr = decode_in(data)
        except ProtocolError as e:
            self.stats["bad_frames"] += 1
            log.debug("bad frame: %s", e)
            return
        if fr.kind == KIND_AUDIO_IN:
            pcm = np.frombuffer(fr.payload, dtype=np.int16)
            # Lost frames would shift the audio timeline; fill them with silence instead.
            if self._audio_seq is not None:
                gap = (fr.seq - self._audio_seq - 1) & 0xFFFFFFFF
                if 0 < gap < 500:
                    self.stats["audio_gap_frames"] += gap
                    filler = np.zeros(gap * len(pcm), dtype=np.int16)
                    self._audio_ms += len(filler) / 16.0
                    if self.recorder:
                        self.recorder.audio(filler)
                    self.bus.publish(AudioFrame(seq=-1, pcm=filler, audio_ms_end=self._audio_ms,
                                                client_ts=fr.client_ts, t=t))
            self._audio_seq = fr.seq
            self.stats["audio_frames"] += 1
            self._audio_ms += len(pcm) / 16.0
            if self.recorder:
                self.recorder.audio(pcm)
            self.bus.publish(AudioFrame(seq=fr.seq, pcm=pcm, audio_ms_end=self._audio_ms, client_ts=fr.client_ts, t=t))
        elif fr.kind == KIND_VIDEO_IN:
            if t - self._last_video_t < 1000.0 / self.cfg.max_video_fps * 0.8:
                self.stats["video_dropped_rate"] += 1
                return
            self._last_video_t = t
            self.stats["video_frames"] += 1
            if self.recorder:
                self.recorder.video(fr.seq, fr.payload, t, fr.client_ts)
            self.bus.publish(VideoFrame(seq=fr.seq, jpeg=fr.payload, client_ts=fr.client_ts, t=t))

    def on_text(self, raw: str) -> None:
        self.last_rx = time.monotonic()
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            self.stats["bad_frames"] += 1
            return
        kind = msg.get("type")
        if kind == "ping":
            self.send_json({"type": "pong", "id": msg.get("id"), "t": msg.get("t"), "server_t": now_ms()})
            if msg.get("rtt") is not None:
                self.stats["client_rtt_ms"] = msg["rtt"]
        elif kind == "reset_history" and self.agent is not None:
            self.agent.history.clear()
        elif kind == "playback" and self.agent is not None:
            self.agent.on_client_playback(msg)
        elif kind == "client_log":
            self.log({"type": "client", **msg})

    # ------------------------------------------------------------------ actors
    async def _vad_actor(self) -> None:
        sub = self.bus.subscribe(AudioFrame, maxsize=2000, policy="drop_newest", name="vad")
        last_level = 0.0
        cost_ema = 0.0
        async for fr in sub:
            t0 = time.perf_counter()
            echo = self.echo.is_echo(fr.pcm, fr.client_ts) if self.echo is not None else False
            evs = self.vad.push(fr.pcm, fr.t, echo=echo)
            n_windows = max(1, len(fr.pcm) // 512)
            cost_ema = 0.9 * cost_ema + 0.1 * ((time.perf_counter() - t0) * 1000 / n_windows)
            self.stats["vad_ms_per_window"] = round(cost_ema, 3)
            for ev in evs:
                self.bus.publish(ev)
            if fr.t - last_level >= 100:
                last_level = fr.t
                rms = float(np.sqrt(np.mean(fr.pcm.astype(np.float32) ** 2)) + 1e-9) if len(fr.pcm) else 1e-9
                self.bus.publish(VADLevel(prob=round(self.vad.last_prob, 3),
                                          rms_db=round(max(-96.0, 20 * np.log10(rms / 32768.0)), 1), state=self.vad.seg.state))

    async def _vision_actor(self) -> None:
        """Newest frames matter: a queue of 3 with drop_oldest means analysis can never fall behind."""
        sub = self.bus.subscribe(VideoFrame, maxsize=3, policy="drop_oldest", name="vision")
        cost_ema = 0.0
        async for fr in sub:
            t0 = time.perf_counter()
            feats, _ = await asyncio.to_thread(analyse_jpeg, fr.jpeg)
            cost_ema = 0.9 * cost_ema + 0.1 * (time.perf_counter() - t0) * 1000
            self.scene.latest_jpeg, self.scene.latest_t = fr.jpeg, fr.t
            dec, chosen = self.selector.push(fr.t / 1000.0, feats, fr)
            self.scene.selector_state = self.selector.state
            vs = self.vision_stats
            vs.update(frames_analysed=vs["frames_analysed"] + 1, state=self.selector.state,
                      analysis_ms=round(cost_ema, 2), d_key=dec.d_key, d_prev=dec.d_prev)
            if dec.keyframe and chosen is not None:
                jpeg, w, h = await asyncio.to_thread(encode_for_vlm, chosen.jpeg, self.cfg.vlm_image_long_side)
                thumb = await asyncio.to_thread(thumbnail_jpeg, chosen.jpeg)
                kf = Keyframe(id=self.scene.new_id(), t=chosen.t, decided_t=fr.t, reason=dec.reason, jpeg=jpeg,
                              thumb_jpeg=thumb, width=w, height=h, sharp=dec.sharp, d_key=dec.d_key)
                self.scene.add(kf, chosen.seq)
                vs["keyframes"] += 1
                self.bus.publish(KeyframeSelected(keyframe=kf, frames_seen=vs["frames_analysed"]))
            elif dec.reason == "restored" and dec.restored_to is not None:
                kid = self.scene.restore(dec.restored_to.seq)
                if kid is not None:
                    self.bus.publish(SceneRestored(keyframe_id=kid))

    async def _notifier(self) -> None:
        sub = self.bus.subscribe(SpeechStarted, SpeechPaused, SpeechResumed, SpeechEnded, VADLevel,
                                 KeyframeSelected, SceneDescribed, SceneRestored,
                                 maxsize=256, policy="drop_oldest", name="notifier")
        async for ev in sub:
            if isinstance(ev, KeyframeSelected):
                kf = ev.keyframe
                msg = {"type": "KeyframeSelected", "id": kf.id, "reason": kf.reason, "t": round(kf.t, 1),
                       "decided_t": round(kf.decided_t, 1), "d_key": kf.d_key, "sharp": kf.sharp,
                       "frames_seen": ev.frames_seen, "bytes": len(kf.jpeg), "size": [kf.width, kf.height],
                       "thumb": base64.b64encode(kf.thumb_jpeg).decode()}
                self.send_json(msg)
                self.log({k: v for k, v in msg.items() if k != "thumb"})
                continue
            msg = event_to_json(ev)
            self.send_json(msg)
            if not isinstance(ev, VADLevel):
                self.log(msg)

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            self.send_json({"type": "stats", "server_t": now_ms(), **self.stats, "bus": self.bus.stats(),
                            "vision": {**self.vision_stats, **self.selector.stats},
                            "echo_gate": self.echo.stats if self.echo else None,
                            "describer": self.describer.stats,
                            "agent": self.agent.stats if self.agent else None,
                            "schedulers": {"asr": self.speech.asr.stats, "tts": self.speech.tts.stats}
                            if self.speech else None,
                            "groq_budget": {"remaining_tokens": self.llm.groq_budget.remaining_tokens,
                                            "used_last_min": self.llm.groq_budget.used_last_minute(),
                                            "blocked_models_s": self.llm.blocked()}
                            if self.llm else None})

    def log(self, obj: dict) -> None:
        if self._log_file and not self._log_file.closed:
            self._log_file.write(json.dumps({"server_t": round(now_ms(), 2), **obj}) + "\n")


def event_to_json(ev: Event) -> dict:
    d = {"type": type(ev).__name__}
    for f in fields(ev):
        v = getattr(ev, f.name)
        if isinstance(v, np.ndarray):
            d[f.name + "_ms"] = round(len(v) / 16.0, 1)   # send duration, never raw audio
        elif isinstance(v, float):
            d[f.name] = round(v, 2)
        else:
            d[f.name] = v
    return d


class SessionRegistry:
    def __init__(self, cfg: Config, llm: LLMClient | None = None, speech=None) -> None:
        self.cfg = cfg
        self.llm = llm
        self.speech = speech
        self.sessions: dict[str, Session] = {}

    def get_or_create(self, session_id: str | None) -> Session:
        if session_id and session_id in self.sessions:
            return self.sessions[session_id]
        s = Session(self.cfg, session_id if session_id and len(session_id) <= 64 else None, self.llm, self.speech)
        s.start()
        self.sessions[s.id] = s
        return s

    async def gc_loop(self) -> None:
        while True:
            await asyncio.sleep(5.0)
            now = time.monotonic()
            for sid, s in list(self.sessions.items()):
                if s.connected and now - s.last_rx > self.cfg.stale_after_s and s.ws is not None:
                    log.info("session %s stale, closing socket", sid)
                    with contextlib.suppress(Exception):
                        await s.ws.close(code=4000, message=b"stale")
                if not s.connected and s.disconnected_at and now - s.disconnected_at > self.cfg.session_ttl_s:
                    await s.close()
                    del self.sessions[sid]

    def stats(self) -> dict:
        return {sid: {"connected": s.connected, **s.stats} for sid, s in self.sessions.items()}
