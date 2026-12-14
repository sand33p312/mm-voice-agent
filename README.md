# Saccade

A real-time multimodal voice agent. It watches your webcam, listens to your microphone and
answers out loud. From the moment you stop speaking to the first byte of its spoken answer
takes a median of **402 ms** on a MacBook Air M1 (8 GB RAM) with free-tier cloud models
(368 ms in the best run). Talk over it and it stops in a median of **65 ms**.

The name comes from the eye's *saccades*: the brain does not process every frame it sees, it
jumps between the moments that carry information. Saccade does the same with the webcam stream,
and keeps vision off the critical path entirely.

| Requirement | Target | Measured on the M1 |
|---|---|---|
| Time to first audio byte (TTFAB), 30 spoken questions | < 500 ms | **p50 402 ms, 25/30 under 500 ms** (best run: p50 368, p90 421, 28/30) |
| Visual-verbal accuracy (same 30 questions) | correct answers | **30/30** |
| Barge-in: generation and playback cancelled | < 150 ms | **p50 65 ms, p90 126 ms, 20/22 under 150 ms**; volume ducked in p50 29 ms |
| Agent hearing itself (own voice in the mic at -30/-20 dB) | no false stops | **1/8** false stops (18/18 without the echo gate, offline) |
| VAD recall, false triggers (4 noise conditions) | precise | **100% recall, 0 false triggers, onset error 6 to 13 ms** |
| Video frames analysed by the VLM | few, informative | **11 of 410 frames (97% saved), 10/10 scene changes, 0 decoys** |

**Demo video:** [Google Drive](https://drive.google.com/file/d/1hnfnG2hVBQghG7JXrDJ8iqn7Y1DOX6yA/view?usp=sharing)

All numbers are client-measured; how and why is in the report:
[PDF](docs/REPORT.pdf) (LaTeX source in [`docs/report/`](docs/report/report.tex)) or
[Markdown](docs/REPORT.md).

## How it works, in one paragraph

The browser streams 16 kHz audio and 5 fps JPEG over one WebSocket. Silero VAD segments speech;
at 64 ms of silence the turn starts *speculatively*: Whisper (MLX, on the Mac's GPU) transcribes,
and Groq streams an answer token by token into Piper TTS, which streams 100 ms audio chunks back.
The audio is held until a semantic end-of-turn gate confirms the user is done. Vision never sits
on that path: a keyframe selector picks the few frames where the scene actually changed, a
background describer turns each into text, and the question is answered from that text in
~120 ms. Only when the scene is changing right now does a turn send the image itself. When the
user talks over an answer, playback is ducked on the first voiced 32 ms window and cut when the
speech is confirmed. An echo gate, which knows exactly what the agent played and when, stops it
from interrupting itself.

```mermaid
flowchart LR
  subgraph Browser
    MIC[mic worklet 16 kHz] --> WS
    CAM[camera 5 fps JPEG] --> WS
    WS --> PLAY[playback worklet<br/>duck / flush]
  end
  WS[(WebSocket)] --> BUS{{typed event bus}}
  BUS --> VAD[VAD actor<br/>Silero + echo gate]
  BUS --> VIS[vision actor<br/>keyframe selector]
  VIS --> DESC[scene describer<br/>background VLM]
  VAD --> AG[agent: turn state machine]
  DESC --> MEM[(scene memory)]
  MEM --> AG
  AG --> ASR[ASR workers<br/>Whisper MLX x2]
  AG --> LLM[Groq stream<br/>hedged, 3 connections]
  LLM --> CH[phrase chunker] --> TTS[TTS worker<br/>Piper]
  TTS --> WS
```

## Quick start (Apple Silicon Mac)

```bash
git clone https://github.com/sand33p312/mm-voice-agent.git && cd mm-voice-agent
bash scripts/setup_mac.sh          # Python 3.12 venv, dependencies, model files (~5 min)
# put your free API keys in .env (created by the setup script):
#   GROQ_API_KEY    https://console.groq.com/keys
#   GEMINI_API_KEY  https://aistudio.google.com/apikey  (background scene describer)
source .venv/bin/activate
python -m saccade.server           # then open http://127.0.0.1:8765 in Chrome and click Start
```

Headphones give the cleanest demo, but speakers work too: that is what the echo gate is for.
The page shows the live TTFAB with a per-stage waterfall, the keyframes the selector kept, the
scene description, the conversation and an event log.

No API keys? `SACCADE_CHAT_BACKEND=mock SACCADE_DESCRIBER_BACKENDS=mock python -m saccade.server`
runs the whole pipeline with a canned answer.

## Reproducing the numbers

```bash
bash scripts/run_all.sh            # every benchmark below (~25 min), writes bench/results/SUMMARY.md
```

| What | Command | Output in `bench/results/` |
|---|---|---|
| Component latencies on this machine (step 0) | `python scripts/probe_all.py` | `probe_summary.txt` |
| VAD recall, false triggers, endpoint delay | `python bench/vad_testset.py && python bench/vad_eval.py` | `vad_eval.txt` |
| Keyframe selection vs uniform and 1 fps sampling | `python bench/vision_testset.py && python bench/vision_eval.py` | `vision_eval.txt` |
| Facts kept by the scene describer | `python bench/describer_check.py` | `describer_check.txt` |
| Whisper encoder window (speed vs accuracy) | `python bench/asr_ctx_check.py` | `asr_ctx_check.txt` |
| Which Groq models answer right now | `python scripts/groq_check.py` | console |
| **TTFAB over 30 spoken questions + accuracy** | `python bench/ttfab_bench.py --runs 30` (server running) | `ttfab_bench.txt` |
| Echo gate, offline | `python bench/echo_gate_eval.py` | `echo_gate_eval.txt` |
| **Barge-in, backchannels, echo** | `python bench/bargein_bench.py` (server running) | `bargein_bench.txt` |
| Transport: packet loss and reconnect | `python bench/ws_client.py bench/data/vad/clean.wav --drop-rate 0.03 --reconnect-at 6` | console |
| Browser end to end (headless Chrome, fake mic and camera) | `python tests/browser_smoke.py` | `browser_smoke.png` |
| Unit tests (51) | `python -m pytest -q` | |

The benchmarks use synthesised speech (Kokoro voices, different from the agent's Piper voice) and
scripted video, so they run the same on any Mac. Each per-phase script (`scripts/run_phase1.sh`
to `run_phase4.sh`) runs that phase's checks and then opens the live demo.

## Configuration

Every field of [`saccade/config.py`](saccade/config.py) can be overridden with an environment
variable `SACCADE_<FIELD>`, for example:

| Variable | Default | Meaning |
|---|---|---|
| `SACCADE_GROQ_TEXT_MODELS` | `qwen/qwen3.8-27b,openai/gpt-oss-20b` | answer models, tried in order (each has its own daily limit) |
| `SACCADE_HEDGE_AFTER_MS` | `220` | send a second request on another connection if no first token by then |
| `SACCADE_ASR_AUDIO_CTX` | `8` | Whisper encoder window in seconds (`full` = 30 s) |
| `SACCADE_DESCRIBER_BACKENDS` | `gemini,groq` | background scene describer, in order |
| `SACCADE_VAD_PAUSE_MS` | `64` | silence that starts the speculative turn |
| `SACCADE_ECHO_GATE_THRESHOLD` | `0.6` | 0 turns the echo gate off |
| `SACCADE_RECORD` | `0` | `1` records sessions (frames, audio, events) to `recordings/` |

## Layout

```
saccade/            the server
  server.py           aiohttp app, model workers, sessions
  session.py          one connection: ingestion, actors, stats
  bus.py, events.py   typed event bus with bounded queues and drop policies
  protocol.py         16-byte binary frame header (audio, video, audio out)
  vad.py              Silero VAD + hysteresis segmenter (candidate / start / pause / resume / end)
  echo.py             echo gate: is this mic frame our own voice?
  vision.py           keyframe selector ("saccades")
  scene.py            scene memory + background describer
  agent.py            turn state machine: speculative start, commit gate, LLM, TTS, barge-in
  llm.py              Groq / Gemini streaming, rate budgets, hedging, connection lanes
  asr.py, tts.py      Whisper (MLX), Piper; mocks for tests
  workers.py          process workers + priority job scheduler (newest turn first)
  endpoint.py         end-of-turn semantics, phrase chunker
web/                browser client, no build step (capture and playback AudioWorklets)
bench/              benchmarks, labelled test-data generators, headless clients
scripts/            setup, step-0 probe, per-phase runners, run_all.sh
tests/              unit tests and a headless-Chrome end-to-end test
docs/               REPORT.pdf + report/report.tex (the report), REPORT.md (same, Markdown)
```

## Requirements and limits

* Apple Silicon Mac for local ASR (MLX). Other platforms run everything except Whisper on MLX;
  use `SACCADE_ASR_BACKEND=mock` to try the pipeline.
* Free tiers: Groq allows about 200K tokens per model per day, so `run_all.sh` once or twice a day.
  When a model is capped the agent moves to the next one, and to Gemini as a last resort (slower).
* Rebuild the report PDF after changing it: `cd docs/report && latexmk -pdf report.tex && cp report.pdf ../REPORT.pdf`.
* Answers that need the image itself (the scene is changing while you ask) take 0.6 to 1.2 s:
  sending an image to a cloud VLM costs that much on its own. See the report, section 7.

## Author

Sandeep ([@sand33p312](https://github.com/sand33p312))
