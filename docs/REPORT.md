# Saccade: a sub-500 ms real-time multimodal voice agent

**Technical report.** Hardware: MacBook Air, Apple M1, 8 GB RAM, home network in India.
Models: free tiers only (Groq `qwen/qwen3.8-27b`, Gemini `gemini-3.5-flash-lite`), local Silero
VAD, Whisper base.en (MLX) and Piper TTS. All numbers are from this machine; every one can be
regenerated with `bash scripts/run_all.sh` (raw data in `bench/results/`).

## 1. Results at a glance

| Requirement | Target | Result |
|---|---|---|
| Streaming ingestion of webcam + mic | robust | one WebSocket, 20 ms audio / 5 fps JPEG frames, sequence gaps filled, reconnect with session resume |
| VAD | precise | 100% recall, 0 false triggers, 0 false resumes over 4 noise conditions; onset error 6 to 13 ms |
| Dynamic visual downsampling | save compute, keep information | 11 of 410 frames kept (97.3% saved), 10/10 scene changes, 0 decoys, 0 blurred frames |
| Token optimisation | | a scene description is ~60 to 150 tokens vs 1,815 per image; 97% fewer image tokens than 1 fps |
| **TTFAB, 30 spoken questions** | **< 500 ms** | **final run: p50 402 ms, mean 433 ms, 25/30 under 500 ms; best run: p50 368 ms, p90 421 ms, 28/30** |
| Visual-verbal accuracy | correct | **30/30** in both runs |
| **Barge-in** | **< 150 ms** | **stop p50 65 ms, p90 126 ms, 20/22 under 150 ms; duck p50 29 ms; 0 audio chunks after a stop** |
| Echo robustness | | 1/8 false stops with the agent's voice leaking into the mic at -30 and -20 dB (6/6 per level with the echo gate off) |
| Architecture | async, decoupled | typed event bus, actors, process workers, per-turn cancellation; 51 tests |

**The core idea.** Measured on this machine, a cloud VLM answers a text prompt in ~110 ms but
needs 0.4 to 3.9 s once an image is attached. So vision is moved *off* the critical path: a
keyframe selector picks the few frames where the scene changed, a background describer turns
each into text while the user is still talking, and the question is answered from that text.
The image itself is sent only when the scene is changing at the moment of the question.

## 2. How latency is measured

**TTFAB** is measured by the *client*, from the **true end of speech** to the arrival of the
first byte of answer audio. The true end is the last 10 ms frame within 40 dB of the utterance's
peak, found in the synthesised question audio, and the client knows the exact send time of every
20 ms frame. So TTFAB includes the VAD silence wait, ASR, the LLM, TTS and both localhost hops:
nothing is excluded. (An absolute -45 dBFS end threshold was tried first and dropped: it clipped
quiet speakers' endings by up to 160 ms, which would have flattered the numbers.)

The server records a per-stage trace for every turn (`vad_endpoint`, `asr`, `llm_ttft`,
`first_phrase`, `tts_first`, `wait_commit_or_send`), plus worker queue and compute time, Groq's
own queue time, the response-header time and the event loop's lag. The live HUD, the benchmarks
and this report read the same trace.

**Barge-in** is measured by the client from the first voiced sample of the interruption to
receiving "duck" (volume dipped) and "stop" (playback flushed, generation cancelled). It excludes
the browser's audio output latency, which the HUD reports separately (typically 10 to 40 ms).

**Test data** is synthesised: Kokoro voices for the user (four voices, different from the
agent's Piper voice) and a scripted 82 s video of a desk scene, with three random variants.
The benchmarks therefore run identically on any Mac and have exact ground truth.

## 3. Architecture

```mermaid
flowchart TB
  subgraph Browser
    MIC[mic AudioWorklet<br/>16 kHz int16] --> WS
    CAM[camera 5 fps JPEG] --> WS
    WS --> PLAY[playback AudioWorklet<br/>per-turn queue, duck, flush]
  end
  WS[(WebSocket<br/>16-byte binary header)] --> BUS{{typed event bus<br/>bounded queues}}
  BUS --> VAD[VAD actor<br/>Silero + segmenter + echo gate]
  BUS --> VIS[vision actor<br/>keyframe selector]
  VIS --> DESC[scene describer<br/>background, newest first]
  DESC --> MEM[(scene memory)]
  VAD -->|candidate / started / paused / resumed| AG[agent<br/>turn state machine]
  MEM --> AG
  AG --> ASR[ASR process workers<br/>Whisper MLX x2]
  AG --> LLM[LLM client<br/>Groq stream, hedged,<br/>3 connection lanes]
  LLM --> CH[phrase chunker] --> TTS[TTS process worker<br/>Piper]
  TTS -->|100 ms chunks, turn id| WS
```

Design rules:

1. **Actors on an event bus, not callbacks.** Ingestion (WebSocket), perception (VAD, vision),
   inference (agent, workers) and rendering (browser) only exchange typed events. The benchmark
   clients replace the browser without any server change.
2. **Bounded queues with explicit policies.** Video drops the oldest frame (analysis can never
   fall behind); audio is never dropped; sequence gaps from a lossy link are filled with silence
   so the audio timeline stays exact.
3. **Nothing blocking on the event loop.** ASR and TTS run in separate *processes* (a GIL-bound
   thread pool made ASR and TTS times swing by 2x in benchmark run 1). A job scheduler serves the
   newest turn first and drops jobs of cancelled turns.
4. **Every turn has an id.** Cancelling a turn cancels its LLM stream (HTTP/2 stream reset), its
   pending TTS jobs and its audio: the browser drops chunks of any turn older than the newest.
   Speculative cancellation, barge-in and false-barge-in resume all use this one mechanism.
5. **Measured, not assumed.** Every design choice below came from a measurement on the target
   machine, and the benchmark that motivated it is in the repository.

## 4. Step 0: what the target machine forced

`scripts/probe_all.py` measured each candidate component in its own process (medians of 3 runs
after warm-up):

| Component | Option | Median | Decision |
|---|---|---|---|
| Network | TCP connect to Groq / Google | 6 ms | nearby edges; distance is not the problem |
| LLM, text only | Groq `qwen/qwen3.8-27b` | **112 ms** to first token | chosen |
| VLM, with image | Groq `qwen/qwen3.8-27b` | 0.4 / 1.2 / 3.9 s | correct, but slow and erratic: **off the critical path** |
| VLM | Gemini 3.5 Flash-Lite | 0.8 to 5.1 s, one timeout | background describer only |
| Local VLM (MLX) | SmolVLM2 256M / 500M, Qwen3-VL-2B 4-bit | 3.8 / 4.3 / 1.9 s | too slow on an M1 |
| TTS | Kokoro ONNX | 1,040 to 1,230 ms | too slow |
| TTS | **Piper** lessac-medium | **89 ms** for 1.9 s of audio | chosen |
| ASR | **Whisper base.en (MLX)** | **143 ms**, exact transcript | chosen |
| ASR | Parakeet TDT 0.6B batch / streaming | 236 / 710 ms | slower here |
| ASR | Whisper small.en (MLX) | 627 ms | too slow |

Image cost on Groq is 1,815 input tokens at any resolution from 224 to 640 px
(`bench/image_cost_probe.py`), so shrinking images saves nothing there; Gemini at medium media
resolution costs 550 tokens and was its fastest setting.

## 5. Phase 1: streaming ingestion and VAD

**Transport.** One WebSocket per session. Binary frames carry a 16-byte little-endian header
(kind, flags, sequence number, client timestamp): 20 ms of 16 kHz int16 audio, or a 640x480 JPEG
at 5 fps. Answer audio goes back as 100 ms chunks tagged with the turn id and sample rate. JSON
messages carry control (playback events, pings, stats). WebSocket was chosen over WebRTC: on
localhost WebRTC's NAT traversal and jitter buffers buy nothing, and exact, inspectable framing
makes client-side measurement possible. With 3% of audio frames dropped and a forced reconnect
mid-session (`bench/ws_client.py --drop-rate 0.03 --reconnect-at 6`), the session resumes, 96
missing frames are filled with silence, and every question is still answered.

**VAD.** Silero VAD v5 (ONNX, 32 ms windows, 0.4 ms per window) feeds a hysteresis segmenter:

| State | Meaning | Event |
|---|---|---|
| SILENCE to PENDING | probability >= 0.5 | `SpeechCandidate` (used to duck playback) |
| PENDING to SPEECH | 96 ms of windows at >= 0.8 | `SpeechStarted` |
| SPEECH to PAUSED | 64 ms below 0.35 | `SpeechPaused`: the speculative turn starts here |
| PAUSED to SPEECH | 96 ms of confirmed speech | `SpeechResumed`: the speculative turn is dropped |
| PAUSED to SILENCE | 1,200 ms of silence | `SpeechEnded` |

A 320 ms pre-roll keeps the first syllable. Confirmation is strict for both starting and resuming:
a beep right after a question (recorded on the M1, kept as a regression test) used to glue the
next question onto the previous one.

**Measured** on labelled tracks of 16 questions each (`bench/vad_eval.py`):

| Condition | Recall | False triggers | False resumes | Distractors triggered | Onset error | Endpoint (VAD share of TTFAB) |
|---|---|---|---|---|---|---|
| clean | 1.000 | 0 | 0 | 0/5 | 13 ms | 122 ms |
| white noise, 20 dB SNR | 1.000 | 0 | 0 | 0/5 | 6 ms | 101 ms |
| pink noise, 10 dB SNR | 1.000 | 0 | 0 | 0/5 | 6 ms | 116 ms |
| distractor sounds after speech | 1.000 | 0 | 0 | 0/16 | 10 ms | 128 ms |

**End of turn.** The pipeline starts at 64 ms of silence, but answer audio is released only when
a commit gate agrees the user is done: 250 ms for a complete-looking transcript, 400 ms if
neutral, 1,000 ms if it ends like an unfinished thought ("and", "so the", a trailing comma). The
audio is already synthesised and waiting, so for complete questions the gate usually costs
nothing. If the user resumes right after an answer started, the gate for that session grows by
25% (up to 2x) and relaxes after clean turns.

## 6. Phase 2: dynamic visual buffering and token optimisation

**Keyframe selection ("saccades")**, about 2.4 ms per frame:

* Every frame is decoded straight to a 64x48 thumbnail (JPEG draft mode) in YCbCr. Luma is
  normalised by its own spread and chroma by its mean, so auto-exposure and lighting drift do not
  look like change.
* The change score is the mean of the 2 most changed blocks out of 48 (8x8 px), with a +/-2 px
  shift search against camera shake. A whole-frame average missed small objects (a mug entering
  one corner barely moved it).
* The motion floor adapts: the 25th percentile of the last 50 frame-to-frame differences.
* A change must come with motion: a big difference with no motion is lighting, not a scene.
* While the scene moves, frames are buffered; when it settles, the *sharpest* frame of the
  settled window becomes the keyframe. Transients that come and go are rejected, and a scene that
  returns to an earlier keyframe reuses it ("restored") instead of being described again.
* A camera warm-up period (auto-exposure) and a 30 s heartbeat for static scenes.

Measured on the 82 s scripted clip with 10 scene changes, a gesture, a lighting decoy and motion
blur (`bench/vision_eval.py`, final run; three random variants gave the same result for Saccade,
and an earlier run kept 12 frames with the same recall):

| Method | Frames sent | Saved | Event recall | Gesture caught | Decoys sent | Blurred sent | Image tokens |
|---|---|---|---|---|---|---|---|
| **Saccade** | **11** | **97.3%** | **1.00** | **yes** | **0** | **0** | **22,528** |
| Uniform, same budget (11) | 11 | 97.3% | 0.60 to 0.70 | yes | 2 to 3 | 0 to 2 | 22,528 |
| 1 fps | 82 | 80.0% | 1.00 | yes | 51 to 56 | 11 to 16 | 167,936 |
| Every frame (5 fps) | 410 | 0% | 1.00 | yes | 312 | 63 | 839,680 |

On real webcam footage recorded on the M1 (`scripts/record_session.sh`, replayed with
`bench/replay_vision.py`), 165 frames gave 10 keyframes.

**Asynchronous visual grounding.** Each keyframe is described in the background (newest first,
structured: objects, visible text verbatim, the person, the setting). A question is answered
from text: transcript + current description + recent history, about 500 input tokens instead of
about 2,300 with the image, and 112 ms to first token instead of seconds. Routing per turn:

| Situation | Path | Typical TTFAB |
|---|---|---|
| Description of the current scene is ready | **text** | 300 to 450 ms |
| Description is being made and finishes within 400 ms | wait for it, then text | + up to 400 ms |
| Scene changing right now, or no description | **image** (keyframe sent directly) | 600 to 1,200 ms |
| Image path but the per-minute token budget cannot afford an image | text with the last description, marked as possibly outdated | text speed |

The describer prefers Gemini: its 1 to 4 s latency is hidden in the background, and it keeps
Groq's per-minute budget for the user's turns. A fact check of the descriptions
(`bench/describer_check.py`, 45 scripted facts) found that small objects (the ball) were the
facts most often missed, which is why a changing scene sends the image itself rather than
trusting an old description.

## 7. Phase 3: pipelined streaming inference

**Pipeline** (every stage overlaps the next):

1. At 64 ms of silence the turn starts speculatively; ASR runs on the whole utterance (pre-roll +
   speech) in a worker process.
2. The answer streams from Groq (`reasoning_effort: none`) over a warm HTTP/2 connection.
3. A phrase chunker cuts the first phrase short (3 to 6 words, or the first comma) so TTS can
   start almost immediately; later phrases are whole sentences for natural prosody.
4. Piper synthesises each phrase in a worker process; audio is sent in 100 ms chunks as soon as
   the commit gate opens. If the user keeps talking, the whole turn is cancelled.

**Results** (30 spoken questions about the scripted scenes, 4 voices; `bench/ttfab_bench.py`,
client-measured):

| Run | n | p50 | p90 | p95 | mean | min | max | < 500 ms | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| **Final (`run_all.sh`)** | 30 | **402 ms** | 514 ms | 647 ms | 433 ms | 315 ms | 812 ms | **25/30** | **30/30** |
| Best (run 9, before the Phase 4 changes) | 30 | 368 ms | 421 ms | 528 ms | 405 ms | 307 ms | 1,114 ms | 28/30 | 30/30 |

Final run, median stage times: VAD endpoint 74 ms, ASR 73 ms, LLM first token 126 ms, first
phrase 12 ms, TTS first chunk 80 ms, commit wait 1 ms. 29 turns took the text path (p50 402 ms);
one took the image path (647 ms, of which 398 ms was the VLM's first token with the image). The
two slow first tokens of the run spent 170 to 190 ms in Groq's own queue (the hedge won one of
them), and our event loop never lagged more than 3 ms: the difference between runs comes from
the provider and the machine's load on the day, not from the pipeline.

**How it got there.** Each benchmark run was diagnosed from its traces before changing anything.

| Run | p50 | < 500 ms | Accuracy | What the traces showed | Change |
|---|---|---|---|---|---|
| 1 | 673 ms | 3/27 | 15/27 | describer timeouts sent text turns down the image path; ASR/TTS times swung 2x; HTTP 429s | ASR and TTS in worker processes; 429 retry, Gemini fallback, budget-aware routing |
| 2 | 702 ms | n/a | 28/30 | the first inference after a few idle seconds was 2 to 10x slower: the idle M1 clocks down | keep-warm jobs while the user speaks, interactive QoS, 2 ASR workers, newest-first scheduler |
| 3 | 463 ms | 21/30 | 30/30 | tail from one 429 and one 909 ms first token | local token accounting, hedged requests |
| 4 | 1,508 ms | 2/19 | 18/19 | the primary model's **daily** token cap was exhausted: 15 of 19 answers came from Gemini | Groq model chain (limits are per model), circuit breaker for capped models |
| 5 | 556 ms | 6/30 | 30/30 | 11 slow first tokens; the hedge fired every time and **never won** | hedges on an **independent connection** |
| 6 | 493 ms | 17/30 | 30/30 | slow tokens down to 3; Groq queue ~50 ms and our loop lag < 4 ms in each, so the stall was on the shared network path | diagnostics kept; images never hedged; describer to Gemini |
| 7 | 519 ms | 12/30 | 30/30 | network fine; **ASR now the bottleneck** (median 168 ms, one 1.4 s spike) | Whisper encoder window (below) |
| 8 | 376 ms* | 16/30 | 15/16 | "only the real audio" window: 3x faster, but 14 empty transcripts | sweep the window instead |
| **9** | **368 ms** | **28/30** | **30/30** | ASR 152 to 68 ms at identical accuracy | 8 s window, chosen automatically |
| Final | 402 ms | 25/30 | 30/30 | 2 slow first tokens, both in Groq's queue; 1 image-path turn | final measurement, after Phase 4 |

\* median of the answered runs only.

Two findings from this table are worth stating on their own:

* **Hedging is useless on a shared HTTP/2 connection.** All requests to one host share one TCP
  connection; when it stalls (a lost packet waits for a retransmit timeout), the hedge stalls
  with it. The client now keeps three warm connections to Groq: turns, hedges, background
  describer. The hedge fires at 220 ms (just above the 120 to 180 ms fast mode) or 1.8x the
  model's recent median, whichever is later, and is never used for image requests (a duplicate
  image costs 1,815 tokens of the per-minute budget).
* **Whisper pays for 30 s of audio even for a 2 s question.** Its encoder always processes a 30 s
  window. Slicing the encoder's position embeddings lets it run on a shorter window
  (`saccade/asr.py`), but too short a window makes the decoder stop early.
  `bench/asr_ctx_check.py` sweeps the window over 64 questions in 4 noise conditions:

| Encoder window | Word error rate | Empty transcripts | Median time |
|---|---|---|---|
| full 30 s | 1.8% | 0 | 155 ms |
| 15 s | 1.8% | 0 | 85 ms |
| 10 s | 1.8% | 0 | 71 ms |
| **8 s (chosen)** | **1.8%** | **0** | **64 ms** |
| 6 s | 2.8% | 1 | 58 ms |
| 4 s | 22.2% | 13 | 61 ms |
| real audio + 0.5 s | 33.0% | 24 | 79 ms |

The run script picks the smallest window that keeps the full window's accuracy. Long utterances
always keep at least 5 s of silence after the speech (a 10 s utterance with only 0.5 s of tail
came back empty in a barge-in run).

**Free-tier engineering.** Groq's free tier limits each model separately (8K tokens per minute,
200K per day). The client accounts for input tokens locally per model, skips a model that hit a
long 429 until it recovers, falls through `qwen/qwen3.8-27b` then `openai/gpt-oss-20b` (its
hidden reasoning needs extra output tokens, or it returns empty answers), and uses Gemini only
when every Groq model is unavailable. An image turn must leave budget for two text turns in the
same minute; otherwise it answers from the last description, marked as possibly outdated.

**Robustness details.** Whisper sometimes loops on laughter ("Hehehe..." hundreds of times):
transcripts with a very low compression ratio or a short unit repeated 8+ times are dropped.
Known Whisper hallucinations on silence ("Thank you.") are filtered.

**Image path.** When the scene is changing during the question, the turn sends the keyframe to
the VLM. The benchmark's image-path turn took 647 ms and live sessions measured 620 to 1,121 ms. This is the honest cost of a
cloud VLM with an image on this network, and the reason the design keeps it the exception.

## 8. Phase 4: barge-in

**Two stages**, so the reaction is immediate while the hard decision waits for evidence:

1. **Duck** on the first voiced 32 ms window (`SpeechCandidate`): playback volume drops to 0.15
   (-16 dB) within about 2 ms in the playback worklet. If the sound does not confirm as speech
   (`SpeechCandidateRejected`: a click, a cough), the volume comes back.
2. **Stop** on confirmed speech: the client flushes its playback buffer, the LLM stream is
   cancelled and pending TTS jobs are dropped. History keeps only the words the user could have
   heard, estimated from playback time.

**Echo gate** (`saccade/echo.py`). The browser's echo canceller removes most, not all, of the
agent's voice from the mic. The server knows exactly what it played and when (the client stamps
playback start and every mic frame with the same browser clock), so for every mic frame it
computes the normalised cross-correlation of the last 64 ms of mic audio against what it played,
over 0 to 300 ms of delay. Once the echo path's delay and level are learned from three
consistent, confident frames, a frame is echo if it correlates at that delay, or if its energy is
no more than about 2 dB above the echo the path predicts (quiet passages, where correlation is
noisy). The user talking adds energy, so double talk passes. VAD windows that are mostly echo
get speech probability 0. It gates the VAD only; it does not subtract the echo.

`bench/echo_gate_eval.py` (offline, real VAD, the agent's voice leaking into the mic):

| | Gate off | Gate on |
|---|---|---|
| False barge-ins, own voice at -30 / -20 / -14 dB | 6/6, 6/6, 6/6 | 0/6, 1/6, 1/6 |
| User interrupts over that echo: time to confirm | never (already stopped by the echo) | 65 to 95 ms median |

With echo handled, barge-in confirmation while the agent is talking needs only 64 ms at
probability >= 0.7 (normal turns keep 96 ms at 0.8). Speech after a pause of more than 700 ms
while the agent talks starts a new utterance, so an interruption is not glued onto the question.

**False barge-in recovery.** If the interruption turns out to be empty, a cough, a backchannel
("okay", "yeah", "mm-hmm") or a stretch of the agent's own words, the agent resumes the unheard
rest of its answer from the sentence where it was cut.

`bench/bargein_bench.py` drives the real server with a client that emulates the browser's
playback (so the agent's own audio can leak back into its mic):

| | Run 1 | Run 2 | **Final (`run_all.sh`)** |
|---|---|---|---|
| Duck received, p50 / p90 | 22 / 80 ms | 23 / 43 ms | **29 / 43 ms** |
| Stop received, p50 / p90 / max | 123 / 2,163 / 2,483 ms | 66 / 123 / 141 ms | **65 / 126 / 398 ms** |
| Stops under 150 ms | 14/22 | 22/22 | **20/22** |
| Audio chunks after a stop | 0 | 0 | **0** |
| False stops, own voice at -30 / -20 dB | 2/4, 4/4 | 0/4, 0/4 | **0/4, 1/4** |
| "Okay." mid-answer resumed the answer | 6/6 | 5/6 | **6/6** (resume gap ~1.3 s) |

Run 1's slow stops were short words ("Wait, stop.") that never reached the old echo-safety
threshold (+0.15 on every threshold while the agent talked); the echo gate replaced that margin.
In the final run, 2 of 22 stops were slow (163 and 398 ms): in both, "Wait" did not confirm as
speech and the stop came on "stop". The duck still came 24 to 29 ms after the first syllable, so
the agent audibly reacted at once. The one false stop at -20 dB matches the offline result
(1/6 at -20 dB): residual echo that loud is more than a browser's echo canceller normally leaves.

## 9. Code quality and reproducibility

* `bash scripts/setup_mac.sh` builds everything on a fresh Mac; `bash scripts/run_all.sh`
  regenerates every number in this report and writes `bench/results/SUMMARY.md`.
* 51 unit tests (`python -m pytest -q`): protocol, bus, segmenter (including a real M1
  recording), keyframe selector, end-of-turn rules, phrase chunker, agent pipeline (speculative
  cancel, 429 retry, Gemini fallback, model chain, hedging on an independent connection, budget
  routing, scheduler), barge-in (duck, stop, timing, resume), echo gate. Plus a headless-Chrome
  end-to-end test with a fake camera and microphone (`tests/browser_smoke.py`).
* Every setting is in one dataclass (`saccade/config.py`) and can be overridden with
  `SACCADE_<FIELD>` environment variables. Model ids live in config, behind one client.
* Sessions can be recorded (`SACCADE_RECORD=1`) and replayed through the vision pipeline; every
  turn's trace is logged as JSON lines in `logs/`.

## 10. Limitations and what I would do next

* **Free-tier cloud models.** Latency tails come from the network path and the provider's queue
  (both visible in the traces). A paid tier, or a regional endpoint, would remove the daily caps
  and the per-minute budget that sometimes forces a text answer from a slightly old description.
* **The image path is 0.6 to 1.2 s.** A faster local VLM (an M-series Pro/Max, or a smaller
  distilled model) could answer "what just changed" locally.
* **Live ASR is slower than in the benchmark** (150 to 400 ms on some live turns) when Chrome,
  the camera and the GPU compete on an 8 GB M1. A streaming ASR that transcribes while the user
  speaks would remove ASR from the critical path entirely.
* **The echo gate gates, it does not cancel.** If the echo is as loud as the user (-14 dB in the
  test), some of the user's frames are gated too. A full adaptive filter that subtracts the echo
  would also clean the audio sent to ASR.
* **Backchannel resume takes ~1.3 s** (the "okay" has to be transcribed first). An acoustic
  backchannel classifier could decide earlier.
