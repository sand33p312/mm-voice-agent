"""HTTP + WebSocket server.

    python -m saccade.server            # http://127.0.0.1:8765

Routes
  GET /            browser client (web/index.html)
  GET /web/...     client assets
  GET /ws          the session WebSocket (see saccade/protocol.py)
  GET /api/stats   per-session counters (JSON)
  GET /healthz     liveness
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging

from aiohttp import WSMsgType, web

from .clock import now_ms
from .config import ROOT, Config
from .asr import make_asr
from .llm import LLMClient
from .tts import make_tts
from .session import SessionRegistry
from .vad import silero_model_path

log = logging.getLogger("saccade.server")
HELLO_TIMEOUT_S = 5.0


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    cfg: Config = request.app["cfg"]
    registry: SessionRegistry = request.app["registry"]
    ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024, compress=False, autoping=True)
    await ws.prepare(request)

    # The first message must be a hello; it names the session to resume, if any.
    try:
        first = await ws.receive(timeout=HELLO_TIMEOUT_S)
        hello = json.loads(first.data) if first.type == WSMsgType.TEXT else {}
    except (asyncio.TimeoutError, json.JSONDecodeError, TypeError):
        hello = {}
    if hello.get("type") != "hello":
        await ws.close(code=4001, message=b"expected hello")
        return ws

    session = registry.get_or_create(hello.get("session"))
    if session.connected and session.ws is not None:     # same session opened twice: newest wins
        with contextlib.suppress(Exception):
            await session.ws.close(code=4002, message=b"replaced by a newer connection")
        session.detach("replaced")
    resumed = session.attach(ws)
    session.send_json({"type": "welcome", "session": session.id, "resumed": resumed, "server_t": now_ms(),
                       "audio_in_rate": cfg.audio_in_rate, "audio_frame_ms": cfg.audio_frame_ms,
                       "heartbeat_s": cfg.heartbeat_s, "max_video_fps": cfg.max_video_fps})
    session.log({"type": "connect", "resumed": resumed, "client": hello.get("client"),
                 "user_agent": request.headers.get("User-Agent", "")[:120]})
    log.info("session %s %s", session.id, "resumed" if resumed else "started")

    reason = "closed by client"
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                session.on_binary(msg.data)
            elif msg.type == WSMsgType.TEXT:
                session.on_text(msg.data)
            elif msg.type == WSMsgType.ERROR:
                reason = f"socket error: {ws.exception()!r}"
                break
    finally:
        if session.ws is ws:
            session.detach(reason)
    return ws


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(request.app["cfg"].web_dir / "index.html",
                            headers={"Cache-Control": "no-store"})


async def stats(request: web.Request) -> web.Response:
    return web.json_response(request.app["registry"].stats())


async def healthz(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "server_t": now_ms()})


class SpeechModels:
    """ASR + TTS loaded and warmed ONCE at startup (first inference compiles kernels).

    Default: each model runs in worker PROCESSES (saccade/workers.py) so it never
    competes with the event loop for the GIL, behind a JobScheduler that runs the
    newest turn's work first and drops cancelled turns' jobs. `asr_workers` > 1
    lets a fresh transcription start while a stale speculative one finishes.
    `SACCADE_SPEECH_IN_PROCESS=0` runs single in-process models instead.
    """

    def __init__(self, cfg: Config) -> None:
        import os

        from .workers import JobScheduler, LocalWorker, ProcessWorker

        os.environ.setdefault("SACCADE_ASR_AUDIO_CTX", cfg.asr_audio_ctx)
        env = {k: v for k, v in os.environ.items() if k.startswith("SACCADE_")}
        if cfg.speech_in_process:
            asr_w = [ProcessWorker("asr", cfg.asr_backend, env) for _ in range(max(1, cfg.asr_workers))]
            tts_w = [ProcessWorker("tts", cfg.tts_backend, {**env, "OMP_NUM_THREADS": "2"})
                     for _ in range(max(1, cfg.tts_workers))]
            self.processes = asr_w + tts_w
        else:
            from concurrent.futures import ThreadPoolExecutor
            # MLX streams are per-thread: create AND use each model on the same thread.
            ex_a, ex_t = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
            a = ex_a.submit(make_asr, cfg.asr_backend).result()
            t = ex_t.submit(make_tts, cfg.tts_backend).result()
            ex_a.submit(a.warm).result()
            ex_t.submit(t.warm).result()
            asr_w, tts_w = [LocalWorker(a)], [LocalWorker(t)]
            self.processes = []
        self.asr = JobScheduler(asr_w, "asr")
        self.tts = JobScheduler(tts_w, "tts")
        self.asr_name, self.tts_name = asr_w[0].name, tts_w[0].name
        self.tts_sample_rate = tts_w[0].sample_rate
        log.info("ASR %s x%d, TTS %s @ %d Hz x%d, %s", self.asr_name, len(asr_w), self.tts_name,
                 self.tts_sample_rate, len(tts_w), "worker processes" if self.processes else "in-process")
        for w in self.processes:
            log.info("  %s worker warm-up %.0f ms", w.name, w.warm_ms)

    def close(self) -> None:
        for w in self.processes:
            w.close()


def build_app(cfg: Config) -> web.Application:
    silero_model_path()  # fail fast with a clear error if the VAD model is missing
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    llm = LLMClient(groq_model=cfg.groq_model, gemini_model=cfg.gemini_model)
    llm.groq_budget.itpm_limit = cfg.groq_itpm
    app = web.Application()
    app["cfg"] = cfg
    app["llm"] = llm
    speech = SpeechModels(cfg)
    app["speech"] = speech
    app["registry"] = SessionRegistry(cfg, llm, speech)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/api/stats", stats)
    app.router.add_get("/healthz", healthz)
    app.router.add_static("/web/", cfg.web_dir, append_version=True)

    async def start_bg(app):
        app["gc"] = asyncio.create_task(app["registry"].gc_loop())
        if llm.groq_key or llm.gemini_key:
            llm.start_keepalive()          # warm TLS connections, re-warmed every 25 s
        log.info("models: groq=%s (%s), gemini=%s (%s), describer=%s", cfg.groq_model,
                 "key ok" if llm.groq_key else "NO KEY", cfg.gemini_model,
                 "key ok" if llm.gemini_key else "NO KEY", cfg.describer_backends)

    async def stop_bg(app):
        app["gc"].cancel()
        for s in list(app["registry"].sessions.values()):
            await s.close()
        await llm.aclose()
        speech.close()

    app.on_startup.append(start_bg)
    app.on_cleanup.append(stop_bg)
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Saccade server")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env()
    if args.host:
        cfg.host = args.host
    if args.port:
        cfg.port = args.port
    print(f"Saccade server on http://{cfg.host}:{cfg.port}  (open it in Chrome)")
    web.run_app(build_app(cfg), host=cfg.host, port=cfg.port, print=None)


if __name__ == "__main__":
    main()
