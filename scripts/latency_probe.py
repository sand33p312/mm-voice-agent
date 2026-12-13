#!/usr/bin/env python3
"""Step 0: latency probe (v2).

Measures, on *this* machine and network, each candidate component of the
pipeline so backend choices are made from data, not guesses. Each section is
meant to run in its OWN process (see scripts/probe_all.py), so one slow or
memory-hungry model cannot stall the others. This matters on an 8 GB Mac.

Sections:
  assets          make the test image and the spoken test question (wav)
  net             TCP connect (~1 network round trip) and TLS handshake per provider
  groq            Groq vision model, streamed: time to first token / first phrase
  gemini          Gemini Flash-Lite (REST, streamed), same metrics
  gemini_live     Gemini Live session: question + image in, time to first audio out
  tts_kokoro      Kokoro ONNX on CPU, with thread settings
  tts_kokoro_mlx  Kokoro on the Apple GPU (MLX)
  tts_piper       Piper (VITS) voices, very light CPU TTS
  asr_parakeet    Parakeet TDT on MLX: batch and true streaming
  asr_whisper     Whisper (MLX) small models
  vlm_local       small on-device vision-language models (MLX)

Usage:
  python scripts/probe_all.py                       # everything, isolated
  python scripts/latency_probe.py --only tts_piper  # one section, this process
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import io
import json
import os
import platform
import socket
import ssl
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "bench" / "assets"
IMAGE_PATH = ASSETS_DIR / "probe_image.jpg"
QUESTION_WAV = ASSETS_DIR / "probe_question_16k.wav"

SYSTEM_PROMPT = (
    "You are a real-time voice assistant looking through the user's camera. "
    "Answer in one or two short spoken sentences. No lists, no markdown."
)
QUESTION = "What shapes and colours do you see, and what does the text say?"
SHORT_PHRASE = "Sure, I can see a red circle."
SPOKEN_QUESTION = "What colour is the object I am holding up to the camera?"

LOCAL_VLMS = [
    "mlx-community/SmolVLM2-256M-Video-Instruct-mlx",
    "mlx-community/SmolVLM2-500M-Video-Instruct-mlx",
    "mlx-community/Qwen3-VL-2B-Instruct-4bit",
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def now() -> float:
    return time.perf_counter()


def ms(x: float) -> float:
    return round(x * 1000.0, 1)


def summarize(values) -> dict:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "min": round(vals[0], 1), "median": round(statistics.median(vals), 1),
            "mean": round(statistics.fmean(vals), 1), "max": round(vals[-1], 1)}


def first_phrase_ready(text: str) -> bool:
    """Same rule the real phrase chunker uses for the first TTS chunk."""
    words = text.split()
    if len(words) >= 6:
        return True
    return len(words) >= 3 and text.rstrip()[-1:] in ",.!?;:"


def log(*a) -> None:
    print("  ", *a, flush=True)


def load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]}
    if sys.platform == "darwin":
        for key, name in [("machdep.cpu.brand_string", "chip"), ("hw.memsize", "ram_bytes"),
                          ("hw.perflevel0.physicalcpu", "p_cores"), ("hw.perflevel1.physicalcpu", "e_cores")]:
            try:
                info[name] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
            except Exception:
                pass
        if "ram_bytes" in info:
            info["ram_gb"] = round(int(info["ram_bytes"]) / 2**30)
    return info


def p_cores() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True))
    except Exception:
        return max(1, (os.cpu_count() or 2) // 2)


def peak_rss_mb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 0)


def read_question_audio():
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(QUESTION_WAV, dtype="float32")
    assert sr == 16000
    return np.asarray(audio, dtype="float32")


@dataclass
class StreamRun:
    ok: bool
    ttft_ms: float | None = None          # first non-empty text token
    first_phrase_ms: float | None = None  # first chunk the TTS could start on
    total_ms: float | None = None
    text: str = ""
    error: str = ""


def pack(rs: list[StreamRun]) -> dict:
    good = [r for r in rs if r.ok]
    return {
        "ttft_ms": summarize([r.ttft_ms for r in good]),
        "first_phrase_ms": summarize([r.first_phrase_ms for r in good]),
        "total_ms": summarize([r.total_ms for r in good]),
        "errors": [r.error for r in rs if not r.ok][:3],
        "sample_answer": good[-1].text if good else "",
    }


def brief(r: StreamRun) -> str:
    if not r.ok:
        return "ERROR " + r.error[:200]
    return f"ttft={r.ttft_ms} ms, first_phrase={r.first_phrase_ms} ms, total={r.total_ms} ms :: {r.text[:70]!r}"


# --------------------------------------------------------------------------
# assets
# --------------------------------------------------------------------------
def section_assets(args) -> dict:
    """Synthetic scene with known ground truth + the spoken question as 16 kHz wav."""
    import numpy as np
    import soundfile as sf
    from PIL import Image, ImageDraw, ImageFont

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (512, 384), (235, 235, 230))
    d = ImageDraw.Draw(img)
    d.ellipse((40, 60, 200, 220), fill=(220, 30, 30))
    d.rectangle((290, 70, 450, 230), fill=(30, 70, 220))
    font = None
    for cand in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(cand):
            font = ImageFont.truetype(cand, 44)
            break
    d.text((120, 280), "SACCADE 42", fill=(20, 20, 20), font=font or ImageFont.load_default())
    img.save(IMAGE_PATH, format="JPEG", quality=80)

    from kokoro_onnx import Kokoro

    model = MODELS_DIR / "kokoro-v1.0.fp16.onnx"
    if not model.exists():
        model = MODELS_DIR / "kokoro-v1.0.onnx"
    k = Kokoro(str(model), str(MODELS_DIR / "voices-v1.0.bin"))
    audio, sr = k.create(SPOKEN_QUESTION, voice="am_michael", lang="en-us")
    n_out = int(len(audio) * 16000 / sr)
    audio16 = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio).astype("float32")
    sf.write(QUESTION_WAV, audio16, 16000)
    return {"image": str(IMAGE_PATH.relative_to(ROOT)), "image_bytes": IMAGE_PATH.stat().st_size,
            "question_wav": str(QUESTION_WAV.relative_to(ROOT)), "question_seconds": round(n_out / 16000, 2)}


# --------------------------------------------------------------------------
# network + cloud VLMs
# --------------------------------------------------------------------------
def section_net(args) -> dict:
    out = {}
    ctx = ssl.create_default_context()
    for host in ["api.groq.com", "generativelanguage.googleapis.com"]:
        tcp, tls, errs = [], [], []
        for _ in range(5):
            try:
                addr = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4]
                t0 = now()
                sock = socket.create_connection(addr[:2], timeout=10)
                t1 = now()
                ssock = ctx.wrap_socket(sock, server_hostname=host)
                t2 = now()
                ssock.close()
                tcp.append(ms(t1 - t0))
                tls.append(ms(t2 - t1))
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e)[:200])
        out[host] = {"tcp_connect_ms": summarize(tcp), "tls_handshake_ms": summarize(tls), "errors": errs[:2]}
        log(host, "tcp", out[host]["tcp_connect_ms"].get("median"), "ms, tls", out[host]["tls_handshake_ms"].get("median"), "ms")
    return out


async def _consume_sse(resp, t0: float, extract) -> StreamRun:
    run = StreamRun(ok=True)
    text = ""
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            delta = extract(json.loads(payload))
        except Exception:  # noqa: BLE001
            continue
        if delta:
            if run.ttft_ms is None:
                run.ttft_ms = ms(now() - t0)
            text += delta
            if run.first_phrase_ms is None and first_phrase_ready(text):
                run.first_phrase_ms = ms(now() - t0)
    run.total_ms = ms(now() - t0)
    run.text = text.strip()
    if run.first_phrase_ms is None and text:
        run.first_phrase_ms = run.total_ms
    return run


async def _stream_runs(client, label, runs, make_request, extract, gap_s) -> list[StreamRun]:
    rs = []
    for i in range(runs):
        method, url, kw = make_request()
        t0 = now()
        try:
            async with client.stream(method, url, **kw) as resp:
                if resp.status_code != 200:
                    err = (await resp.aread()).decode(errors="replace")[:300]
                    rs.append(StreamRun(ok=False, error=f"HTTP {resp.status_code}: {err}"))
                else:
                    rs.append(await _consume_sse(resp, t0, extract))
        except Exception as e:  # noqa: BLE001
            rs.append(StreamRun(ok=False, error=repr(e)[:300]))
        log(f"{label} run {i + 1}/{runs}: {brief(rs[-1])}")
        if rs[-1].error.startswith("HTTP 401"):
            break  # bad key: no point repeating
        if i < runs - 1:
            await asyncio.sleep(gap_s)
    return rs


async def section_groq(args) -> dict:
    import httpx

    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return {"skipped": "GROQ_API_KEY not set in .env"}
    model = args.groq_model
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {key}"}
    img_b64 = base64.b64encode(IMAGE_PATH.read_bytes()).decode()

    def req(with_image: bool):
        content = [{"type": "text", "text": QUESTION if with_image else "In one short sentence, say hello."}]
        if with_image:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}})
        body = {"model": model, "stream": True, "max_tokens": 60, "temperature": 0.2, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]}
        return lambda: ("POST", url, {"headers": headers, "json": body})

    def extract(obj):
        ch = obj.get("choices") or [{}]
        return (ch[0].get("delta") or {}).get("content")

    res = {"model": model}
    async with httpx.AsyncClient(http2=True, timeout=30) as client:
        t0 = now()
        r = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
        res.update(warmup_ms=ms(now() - t0), warmup_status=r.status_code, http_version=r.http_version)
        if r.status_code == 401:
            res["error"] = "Groq API key rejected (401). Create a new key at https://console.groq.com/keys"
            log(res["error"])
            return res
        res["text_only"] = pack(await _stream_runs(client, "groq text", args.runs, req(False), extract, 2.0))
        # Free tier: 8K tokens/min and each image costs 2,048 tokens, so space image calls out.
        res["with_image"] = pack(await _stream_runs(client, "groq image", args.runs, req(True), extract, args.groq_gap))
    return res


async def section_gemini(args) -> dict:
    import httpx

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return {"skipped": "GEMINI_API_KEY not set in .env"}
    base = "https://generativelanguage.googleapis.com/v1beta/models"
    headers = {"x-goog-api-key": key}
    img_b64 = base64.b64encode(IMAGE_PATH.read_bytes()).decode()

    def body(with_image, thinking):
        parts = [{"text": QUESTION if with_image else "In one short sentence, say hello."}]
        if with_image:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img_b64}})
        gen = {"maxOutputTokens": 60, "temperature": 0.2}
        if thinking is not None:
            gen["thinkingConfig"] = thinking
        return {"system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": parts}], "generationConfig": gen}

    def extract(obj):
        cands = obj.get("candidates") or []
        if not cands:
            return None
        parts = (cands[0].get("content") or {}).get("parts") or []
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    out = {}
    async with httpx.AsyncClient(http2=True, timeout=30) as client:
        for model in args.gemini_models.split(","):
            res = {}
            t0 = now()
            r = await client.get(f"{base}/{model}", headers=headers)
            res.update(warmup_ms=ms(now() - t0), warmup_status=r.status_code)
            if r.status_code != 200:
                res["error"] = r.text[:300]
                out[model] = res
                log(f"gemini {model}: not available ({r.status_code})")
                continue
            url = f"{base}/{model}:streamGenerateContent?alt=sse"
            thinking = None
            for variant in [{"thinkingLevel": "minimal"}, {"thinkingBudget": 0}, None]:
                rr = await client.post(url, headers=headers, json=body(False, variant))
                if rr.status_code == 200:
                    thinking = variant
                    break
            res["thinking_config_used"] = thinking
            for label, img in [("text_only", False), ("with_image", True)]:
                b = body(img, thinking)
                res[label] = pack(await _stream_runs(client, f"gemini {model} {label}", args.runs,
                                                     lambda b=b: ("POST", url, {"headers": headers, "json": b}),
                                                     extract, 1.0))
            out[model] = res
    return out


async def section_gemini_live(args) -> dict:
    """Persistent Live session: no per-request connection setup. Measures text+image in -> first audio out."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return {"skipped": "GEMINI_API_KEY not set in .env"}
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return {"skipped": "google-genai not installed"}

    client = genai.Client(api_key=key)
    config = {"response_modalities": ["AUDIO"], "system_instruction": SYSTEM_PROMPT}
    times, errs = [], []
    t0 = now()
    try:
        async with client.aio.live.connect(model=args.live_model, config=config) as session:
            connect_ms = ms(now() - t0)
            log(f"live connected in {connect_ms} ms")
            for i in range(args.runs):
                await session.send_realtime_input(video=types.Blob(data=IMAGE_PATH.read_bytes(), mime_type="image/jpeg"))
                await asyncio.sleep(0.5)  # frame arrives before the question, as it would in a live stream
                t0 = now()
                await session.send_client_content(turns={"role": "user", "parts": [{"text": QUESTION}]},
                                                  turn_complete=True)
                first = None
                async for msg in session.receive():
                    if first is None and getattr(msg, "data", None):
                        first = ms(now() - t0)
                    sc = getattr(msg, "server_content", None)
                    if sc is not None and getattr(sc, "turn_complete", False):
                        break
                times.append(first)
                log(f"live run {i + 1}/{args.runs}: first audio {first} ms")
                await asyncio.sleep(1.0)
    except Exception as e:  # noqa: BLE001
        errs.append(repr(e)[:300])
        log("live error:", errs[-1])
        return {"model": args.live_model, "error": errs[-1], "first_audio_ms": summarize(times)}
    return {"model": args.live_model, "connect_ms": connect_ms, "first_audio_ms": summarize(times)}


# --------------------------------------------------------------------------
# local TTS
# --------------------------------------------------------------------------
def _time_tts(fn, runs: int) -> dict:
    fn()  # warm-up
    times, dur = [], 0.0
    for _ in range(runs):
        t0 = now()
        audio, sr = fn()
        times.append(ms(now() - t0))
        dur = len(audio) / sr
    return {"first_phrase_synth_ms": summarize(times), "audio_seconds": round(dur, 2)}


def section_tts_kokoro(args) -> dict:
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    out = {}
    voices = str(MODELS_DIR / "voices-v1.0.bin")
    pc = p_cores()
    variants = [("kokoro-v1.0.fp16.onnx", None), ("kokoro-v1.0.fp16.onnx", pc), ("kokoro-v1.0.fp16.onnx", 2),
                ("kokoro-v1.0.onnx", pc)]
    for name, threads in variants:
        label = f"{name}:threads={threads or 'default'}"
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if threads:
                so.intra_op_num_threads = threads
                so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(MODELS_DIR / name), sess_options=so, providers=["CPUExecutionProvider"])
            k = Kokoro.from_session(sess, voices)
            res = _time_tts(lambda: k.create(SHORT_PHRASE, voice="af_heart", lang="en-us"), args.runs)
            out[label] = res
            log(f"kokoro {label}: {res['first_phrase_synth_ms']}")
            del k, sess
            gc.collect()
        except Exception as e:  # noqa: BLE001
            out[label] = {"error": repr(e)[:300]}
            log(f"kokoro {label}: ERROR {e!r}"[:300])
    out["phrase"] = SHORT_PHRASE
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def section_tts_kokoro_mlx(args) -> dict:
    import numpy as np
    from mlx_audio.tts.utils import load_model

    t0 = now()
    model = load_model("mlx-community/Kokoro-82M-bf16")
    load = ms(now() - t0)

    def synth():
        chunks = [np.asarray(r.audio) for r in model.generate(text=SHORT_PHRASE, voice="af_heart", speed=1.0,
                                                               lang_code="a")]
        audio = np.concatenate(chunks) if chunks else np.zeros(1)
        if np.isnan(audio).any():
            raise RuntimeError("MLX Kokoro produced NaN audio")
        return audio, 24000

    res = _time_tts(synth, args.runs)
    res.update(load_ms=load, peak_rss_mb=peak_rss_mb())
    log(f"kokoro mlx: {res['first_phrase_synth_ms']}")
    return res


def section_tts_piper(args) -> dict:
    import numpy as np

    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice

    out = {}
    voices = sorted((MODELS_DIR / "piper").glob("*.onnx"))
    if not voices:
        return {"skipped": "no Piper voices in models/piper (run scripts/setup_mac.sh)"}
    for path in voices:
        try:
            v = PiperVoice.load(str(path))

            def synth(v=v):
                chunks = list(v.synthesize(SHORT_PHRASE))
                return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate

            res = _time_tts(synth, args.runs)
            out[path.stem] = res
            log(f"piper {path.stem}: {res['first_phrase_synth_ms']}")
        except Exception as e:  # noqa: BLE001
            out[path.stem] = {"error": repr(e)[:300]}
            log(f"piper {path.stem}: ERROR {e!r}"[:300])
    out["peak_rss_mb"] = peak_rss_mb()
    return out


# --------------------------------------------------------------------------
# local ASR
# --------------------------------------------------------------------------
def section_asr_parakeet(args) -> dict:
    import mlx.core as mx
    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel

    audio = read_question_audio()
    out = {"reference": SPOKEN_QUESTION, "audio_seconds": round(len(audio) / 16000, 2)}
    repo = args.parakeet_repo
    t0 = now()
    model = from_pretrained(repo)
    out["load_ms"] = ms(now() - t0)
    log(f"parakeet loaded in {out['load_ms']} ms")

    # 1) batch: whole utterance at once (what a naive pipeline does at end of speech)
    def batch():
        mel = get_logmel(mx.array(audio), model.preprocessor_config)
        return model.generate(mel)[0].text

    batch()
    times, text = [], ""
    for _ in range(args.runs):
        t0 = now()
        text = batch()
        times.append(ms(now() - t0))
    out["batch"] = {"transcribe_ms": summarize(times), "text": text}
    log(f"parakeet batch: {out['batch']['transcribe_ms']} -> {text!r}")

    # 2) streaming: feed 160 ms chunks as they would arrive; latency = time to
    #    process the LAST chunk and read the result (what we pay after end of speech).
    chunk = 2560
    finals, per_chunk = [], []
    for _ in range(args.runs):
        with model.transcribe_stream(context_size=(256, 256)) as stream:
            for i in range(0, len(audio), chunk):
                t0 = now()
                stream.add_audio(mx.array(audio[i:i + chunk]))
                per_chunk.append(ms(now() - t0))
            t0 = now()
            text = stream.result.text
            last = per_chunk[-1]
            finals.append(round(last + ms(now() - t0), 1))
    out["streaming"] = {"tail_latency_ms": summarize(finals), "per_chunk_ms": summarize(per_chunk),
                        "chunk_ms": 160, "text": text}
    log(f"parakeet streaming tail: {out['streaming']['tail_latency_ms']} -> {text!r}")
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def section_asr_whisper(args) -> dict:
    import mlx_whisper

    audio = read_question_audio()
    out = {"reference": SPOKEN_QUESTION}
    for repo in ["mlx-community/whisper-base.en-mlx", "mlx-community/whisper-small.en-mlx"]:
        try:
            fn = lambda: mlx_whisper.transcribe(audio, path_or_hf_repo=repo, language="en",  # noqa: E731
                                                 temperature=0.0)["text"].strip()
            fn()
            times, text = [], ""
            for _ in range(args.runs):
                t0 = now()
                text = fn()
                times.append(ms(now() - t0))
            out[repo.split("/")[-1]] = {"transcribe_ms": summarize(times), "text": text}
            log(f"whisper {repo}: {summarize(times)} -> {text!r}")
        except Exception as e:  # noqa: BLE001
            out[repo.split("/")[-1]] = {"error": repr(e)[:300]}
            log(f"whisper {repo}: ERROR {e!r}"[:300])
    out["peak_rss_mb"] = peak_rss_mb()
    return out


# --------------------------------------------------------------------------
# local VLM
# --------------------------------------------------------------------------
def section_vlm_local(args) -> dict:
    from mlx_vlm import apply_chat_template, load, stream_generate

    repo = args.vlm_repo
    t0 = now()
    model, processor = load(repo)
    load_ms = ms(now() - t0)
    config = model.config
    prompt = apply_chat_template(processor, config, QUESTION + " Answer in one short sentence.", num_images=1)
    log(f"{repo} loaded in {load_ms} ms")

    def one() -> StreamRun:
        run = StreamRun(ok=True)
        text = ""
        t0 = now()
        for res in stream_generate(model, processor, prompt, image=[str(IMAGE_PATH)], max_tokens=40,
                                   temperature=0.0):
            if res.text:
                if run.ttft_ms is None:
                    run.ttft_ms = ms(now() - t0)
                text += res.text
                if run.first_phrase_ms is None and first_phrase_ready(text):
                    run.first_phrase_ms = ms(now() - t0)
        run.total_ms = ms(now() - t0)
        run.text = text.strip()
        return run

    one()  # warm-up
    rs = []
    for i in range(args.runs):
        rs.append(one())
        log(f"{repo} run {i + 1}: {brief(rs[-1])}")
    out = pack(rs)
    out.update(model=repo, load_ms=load_ms, peak_rss_mb=peak_rss_mb())
    return out


SECTIONS = {
    "assets": section_assets, "net": section_net, "groq": section_groq, "gemini": section_gemini,
    "gemini_live": section_gemini_live, "tts_kokoro": section_tts_kokoro, "tts_kokoro_mlx": section_tts_kokoro_mlx,
    "tts_piper": section_tts_piper, "asr_parakeet": section_asr_parakeet, "asr_whisper": section_asr_whisper,
    "vlm_local": section_vlm_local,
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", required=True, help="one section name: " + ", ".join(SECTIONS))
    ap.add_argument("--out", help="write this section's JSON result here")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--groq-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--groq-gap", type=float, default=22.0, help="seconds between image requests (free-tier TPM)")
    ap.add_argument("--gemini-models", default="gemini-3.5-flash-lite")
    ap.add_argument("--live-model", default="gemini-3.8-live")
    ap.add_argument("--parakeet-repo", default="mlx-community/parakeet-tdt-0.6b-v2")
    ap.add_argument("--vlm-repo", default=LOCAL_VLMS[0])
    return ap


def main() -> None:
    args = build_parser().parse_args()
    load_env()
    fn = SECTIONS[args.only]
    try:
        res = fn(args)
        if asyncio.iscoroutine(res):
            res = asyncio.run(res)
    except Exception as e:  # noqa: BLE001
        res = {"error": repr(e)[:500], "trace": traceback.format_exc()[-1500:]}
        log(f"{args.only} failed: {e!r}"[:500])
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, default=str))
    else:
        print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
