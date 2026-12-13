#!/usr/bin/env python3
"""Run every latency-probe section in its own process, with a timeout each.

Isolation keeps memory low on 8 GB Macs (each model is freed when its process
exits) and a hang in one section cannot block the rest.

    python scripts/probe_all.py                  # all sections
    python scripts/probe_all.py --skip groq      # all except some
    python scripts/probe_all.py --only tts_piper,asr_parakeet
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latency_probe as lp  # noqa: E402

# (section, timeout seconds, extra args). Timeouts include first-time model downloads.
PLAN = [
    ("assets", 300, []),
    ("net", 120, []),
    ("groq", 300, []),
    ("gemini", 300, []),
    ("gemini_live", 180, []),
    ("tts_kokoro", 600, []),
    ("tts_piper", 300, []),
    ("tts_kokoro_mlx", 900, []),
    ("asr_parakeet", 1200, []),
    ("asr_whisper", 900, []),
] + [("vlm_local", 1500, ["--vlm-repo", repo]) for repo in lp.LOCAL_VLMS]


def run_section(name: str, timeout: int, extra: list[str], runs: int) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = f.name
    cmd = [sys.executable, str(Path(__file__).with_name("latency_probe.py")), "--only", name, "--out", out_path,
           "--runs", str(runs), *extra]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, timeout=timeout)
        if proc.returncode != 0:
            return {"error": f"exited with code {proc.returncode} (likely out of memory if -9)"}
        return json.loads(Path(out_path).read_text())
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout}s"}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}
    finally:
        print(f"   ({name} took {time.time() - t0:.0f}s)", flush=True)


def med(d: dict | None, key: str):
    return ((d or {}).get(key) or {}).get("median")


def summary(results: dict) -> list[str]:
    L = []
    hw = results["hardware"]
    L.append(f"machine: {hw.get('chip', hw.get('machine'))}, RAM {hw.get('ram_gb', '?')} GB, python {hw.get('python')}")

    def err(v):
        return v.get("skipped") or v.get("error")

    for host, v in (results.get("net") or {}).items():
        if isinstance(v, dict) and "tcp_connect_ms" in v:
            L.append(f"net   {host:36s} tcp(~RTT) {med(v, 'tcp_connect_ms')}  tls {med(v, 'tls_handshake_ms')}")
    g = results.get("groq") or {}
    if err(g):
        L.append(f"groq  {err(g)}")
    for label in ["text_only", "with_image"]:
        if label in g:
            L.append(f"groq  {g['model']} {label:10s} ttft {med(g[label], 'ttft_ms')}  "
                     f"first_phrase {med(g[label], 'first_phrase_ms')}  errors {len(g[label]['errors'])}")
    gem = results.get("gemini") or {}
    if err(gem):
        L.append(f"gemini {err(gem)}")
    for model, v in gem.items():
        if isinstance(v, dict):
            for label in ["text_only", "with_image"]:
                if label in v:
                    L.append(f"gemini {model} {label:10s} ttft {med(v[label], 'ttft_ms')} "
                             f"(min {(v[label]['ttft_ms'] or {}).get('min')}, max {(v[label]['ttft_ms'] or {}).get('max')})"
                             f"  errors {len(v[label]['errors'])}")
    lv = results.get("gemini_live") or {}
    L.append(f"live  {lv.get('model', '')} first audio {med(lv, 'first_audio_ms')}  {err(lv) or ''}")
    for sec in ["tts_kokoro", "tts_piper"]:
        v = results.get(sec) or {}
        if err(v):
            L.append(f"tts   {sec}: {err(v)}")
        for name, r in v.items():
            if isinstance(r, dict) and "first_phrase_synth_ms" in r:
                L.append(f"tts   {sec}:{name:38s} {med(r, 'first_phrase_synth_ms')} ms for {r['audio_seconds']} s audio")
            elif isinstance(r, dict) and "error" in r:
                L.append(f"tts   {sec}:{name:38s} ERROR {r['error'][:80]}")
    km = results.get("tts_kokoro_mlx") or {}
    L.append(f"tts   kokoro_mlx {med(km, 'first_phrase_synth_ms') or err(km)}")
    p = results.get("asr_parakeet") or {}
    if err(p):
        L.append(f"asr   parakeet: {err(p)}")
    else:
        L.append(f"asr   parakeet batch {med(p.get('batch'), 'transcribe_ms')} ms, streaming tail "
                 f"{med(p.get('streaming'), 'tail_latency_ms')} ms -> {p.get('streaming', {}).get('text')!r}")
    w = results.get("asr_whisper") or {}
    for name, r in w.items():
        if isinstance(r, dict) and "transcribe_ms" in r:
            L.append(f"asr   {name:30s} {med(r, 'transcribe_ms')} ms -> {r['text']!r}")
    for key, v in results.items():
        if key.startswith("vlm_local:"):
            if err(v):
                L.append(f"vlm   {key[10:]}: {str(err(v))[:120]}")
            else:
                L.append(f"vlm   {key[10:]} ttft {med(v, 'ttft_ms')} first_phrase {med(v, 'first_phrase_ms')} "
                         f"rss {v.get('peak_rss_mb')} MB -> {v.get('sample_answer')!r}")
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    skip = set(filter(None, args.skip.split(",")))

    results = {"hardware": lp.hardware_info(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    print("hardware:", results["hardware"], flush=True)
    for name, timeout, extra in PLAN:
        if (only and name not in only) or name in skip:
            continue
        if name != "assets" and not lp.IMAGE_PATH.exists():
            print("\n--- assets (needed first) ---", flush=True)
            results["assets"] = run_section("assets", 300, [], args.runs)
        key = name if name != "vlm_local" else f"vlm_local:{extra[1]}"
        print(f"\n--- {key} ---", flush=True)
        results[key] = run_section(name, timeout, extra, args.runs)

    out_dir = lp.ROOT / "bench" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"probe-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(results, indent=2, default=str))
    lines = summary(results)
    (out_dir / "probe_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n================ SUMMARY (median ms) ================")
    print("\n".join(lines))
    print(f"\nfull results: {path.relative_to(lp.ROOT)}")


if __name__ == "__main__":
    main()
