#!/usr/bin/env python3
"""One-page summary of the latest benchmark results (bench/results/*.txt) as Markdown.

    python bench/summarize.py > bench/results/SUMMARY.md
"""
from __future__ import annotations

import platform
import re
import subprocess
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "bench" / "results"


def read(name: str) -> str:
    p = R / name
    return p.read_text(errors="replace") if p.exists() else ""


def grab(text: str, pattern: str, default: str = "n/a") -> str:
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else default


def machine() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
        return f"{chip}, {mem:.0f} GB RAM, {platform.system()} {platform.mac_ver()[0]}"
    except Exception:  # noqa: BLE001
        return platform.platform()


def main() -> None:
    out = [f"# Benchmark summary\n\n{time.strftime('%Y-%m-%d %H:%M')} on {machine()}\n"]

    t = read("pytest.txt")
    tests = grab(t, r"(\d+ passed[^\n]*)")
    out.append(f"**Unit tests:** {tests}\n")

    v = read("vad_eval.txt")
    out.append("## Phase 1: VAD (labelled tracks)\n\n```")
    out += [ln for ln in v.splitlines() if ln.strip() and not ln.startswith("(")]
    out.append("```\n")

    vi = read("vision_eval.txt")
    out.append("## Phase 2: frame selection (82 s scripted clip, reference)\n\n```")
    out += vi.split("--- variant")[0].strip().splitlines()[:9]
    out.append("```\n")

    a = read("asr_ctx_check.txt")
    out.append("## Phase 3: Whisper encoder window\n\n```")
    out += [ln for ln in a.splitlines() if "window" in ln or "chosen" in ln]
    out.append("```\n")

    tt = read("ttfab_bench.txt")
    block = tt[tt.find("===="):] if "====" in tt else tt
    out.append("## Phase 3: TTFAB (client-measured from the true end of speech)\n\n```")
    out += [ln for ln in block.splitlines() if ln.strip()][:12]
    out.append("```\n")

    e = read("echo_gate_eval.txt")
    out.append("## Phase 4: echo gate (offline)\n\n```")
    out += [ln for ln in e.splitlines() if ln.strip()]
    out.append("```\n")

    b = read("bargein_bench.txt")
    block = b[b.find("===="):] if "====" in b else b
    out.append("## Phase 4: barge-in (client-measured from the first voiced sample)\n\n```")
    out += [ln for ln in block.splitlines() if ln.strip()]
    out.append("```")
    print("\n".join(out))


if __name__ == "__main__":
    main()
