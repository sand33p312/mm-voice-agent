"""All tunables in one place. Every field can be overridden by an environment
variable named SACCADE_<FIELD> (e.g. SACCADE_VAD_PAUSE_MS=128)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    # ---- transport ----
    host: str = "127.0.0.1"
    port: int = 8765
    audio_in_rate: int = 16000          # client sends 16 kHz mono int16
    audio_frame_ms: int = 20            # 320 samples per frame
    heartbeat_s: float = 2.0            # client ping interval
    stale_after_s: float = 6.0          # no traffic for this long -> drop connection
    session_ttl_s: float = 60.0         # keep a disconnected session this long for resume
    max_video_fps: float = 6.0          # server ignores video faster than this

    # ---- VAD (Silero v5, 512-sample windows = 32 ms at 16 kHz) ----
    vad_threshold_on: float = 0.5       # probability to enter speech
    vad_threshold_off: float = 0.35     # probability to stay in speech (hysteresis)
    vad_confirm_threshold: float = 0.8  # windows must be this sure to confirm a start/resume (rejects beeps)
    vad_min_speech_ms: int = 96         # voiced time needed to confirm a start
    vad_pause_ms: int = 64              # silence that triggers a tentative end (pipeline starts); see bench/vad_eval.py
    vad_end_ms: int = 1200              # silence that hard-ends the utterance (long: natural mid-sentence pauses)
    vad_preroll_ms: int = 320           # audio kept before the onset
    vad_max_utterance_s: float = 30.0
    # Extra VAD threshold while the agent talks. Was 0.15 (confirm needed p >= 0.95): the M1 barge-in
    # benchmark showed short words like "Wait, stop." then never confirmed (6 of 16 stops took 0.6 to
    # 2.5 s). Echo is now handled by the reference-based echo gate, so the boost can be small.
    vad_speaking_boost: float = 0.05
    echo_gate_threshold: float = 0.6    # normalised correlation with what we played (0 = gate off)
    vad_barge_confirm_threshold: float = 0.7   # faster confirmation while the agent talks (barge-in)
    vad_barge_min_speech_ms: int = 64
    # ---- barge-in (Phase 4) ----
    duck_gain: float = 0.15             # stage 1: playback volume on the first voiced window (-16 dB)
    resume_window_s: float = 4.0        # a false barge-in (echo, cough, "okay") within this resumes the answer

    # ---- vision (Phase 2) ----
    vlm_image_long_side: int = 640      # keyframes are re-encoded to this size for the VLM
    # Gemini first: the describer runs in the background, so its 1 to 4 s latency is hidden, while every
    # Groq image (about 2,000 input tokens) comes out of the same per-minute budget as the user's turns.
    # A live session on the M1 showed one image turn + describer calls pushing the fast model over
    # budget for a minute, so later answers fell back to a slower model.
    describer_backends: str = "gemini,groq"   # tried in order (Groq only while budget allows); "mock" offline
    describer_min_interval_s: float = 1.5
    describer_timeout_s: float = 10.0  # background work: a slow description is still useful, a timeout is not
    groq_reserve_tokens: int = 2500     # describer never spends Groq budget below this (user turns first)
    image_turn_reserve_tokens: int = 1500   # an image turn must leave room for ~2 text turns in the minute

    # ---- turn pipeline (Phase 3) ----
    asr_backend: str = "whisper"        # whisper | parakeet | mock
    asr_audio_ctx: str = "8"            # Whisper encoder window: full (30 s) | seconds, e.g. "10" | short
                                        # (scripts/run_phase3.sh sets it from bench/asr_ctx_check.py)
    tts_backend: str = "piper"          # piper | kokoro | mock
    chat_backend: str = "groq"          # groq | mock
    chat_model: str = ""                # empty = groq_model (same model serves text and image turns)
    answer_max_tokens: int = 90
    # Hedge: if no first token after hedge_after_ms, send a second request on an independent connection
    # and stream whichever answers first. Run 5 on the M1: Groq's first token is bimodal (120 to 180 ms,
    # or 560 to 1700 ms), so 220 ms fires only on the slow mode.
    hedge_after_ms: float = 220         # 0 = off
    hedge_model: str = "same"           # "same" = duplicate on the hedge connection | "next" = next model in the chain
    # Text-only turns try these Groq models in order. Groq limits are per model (e.g. 200K tokens/day
    # each on the free tier), so a chain both multiplies the daily budget and gives the hedge a second,
    # independent model to race. A model that hits a long 429 (daily cap) or rejects the request is
    # skipped until it recovers. Image turns use groq_model (vision) and then Gemini.
    # Each model has its own free-tier allowance (100 requests a day each), so a longer chain lasts
    # longer. The llama-3.x models returned 404 on the development account (free tier).
    groq_text_models: str = "qwen/qwen3.8-27b,openai/gpt-oss-20b"
    llm_lead_ms: float = 300            # unfinished-sounding turns start the LLM this long before the commit gate
    groq_itpm: int = 7000               # Groq free tier: input tokens per minute (vision model)
    await_description_ms: float = 400   # wait for an in-flight scene description if it should finish within this
    speech_in_process: bool = True
    keepwarm_interval_s: float = 0.7    # warm ASR/TTS workers while the user speaks (0 = off)
    asr_workers: int = 2                # a fresh transcription never queues behind a stale speculative one
    tts_workers: int = 1      # ASR/TTS in worker processes (no GIL contention with the event loop)

    # ---- models ----
    groq_model: str = "qwen/qwen3.8-27b"
    gemini_model: str = "gemini-3.5-flash-lite"

    # ---- recording (off by default; SACCADE_RECORD=1) ----
    record: bool = False

    # ---- paths ----
    record_dir: Path = field(default_factory=lambda: ROOT / "recordings")
    web_dir: Path = field(default_factory=lambda: ROOT / "web")
    log_dir: Path = field(default_factory=lambda: ROOT / "logs")

    @classmethod
    def from_env(cls) -> "Config":
        cfg = cls()
        for f in fields(cls):
            raw = os.environ.get(f"SACCADE_{f.name.upper()}")
            if raw is None:
                continue
            cur = getattr(cfg, f.name)
            if isinstance(cur, bool):
                val = raw.lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                val = int(raw)
            elif isinstance(cur, float):
                val = float(raw)
            elif isinstance(cur, Path):
                val = Path(raw)
            else:
                val = raw
            setattr(cfg, f.name, val)
        return cfg

    @property
    def samples_per_ms(self) -> int:
        return self.audio_in_rate // 1000
