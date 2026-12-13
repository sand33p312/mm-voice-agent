#!/usr/bin/env python3
"""Browser end-to-end smoke test (Playwright + Chrome with fake media devices).

Chrome plays a wav file as the microphone and a synthetic pattern as the
camera. The real page runs: AudioWorklet capture, JPEG frames, WebSocket,
HUD. We assert the server saw audio + video and the HUD logged speech events.

    python tests/browser_smoke.py [--wav bench/data/vad/clean.wav] [--seconds 14]
Requires: pip install playwright && playwright install chromium (or a local Chrome).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


async def run(url: str, wav: str, seconds: float, screenshot: str, y4m: str | None = None) -> int:
    from playwright.async_api import async_playwright

    args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav}", "--autoplay-policy=no-user-gesture-required"]
    if y4m:
        args.append(f"--use-file-for-fake-video-capture={y4m}")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=chrome, args=args, headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(url)
        await page.click("#start")
        await page.wait_for_timeout(int(seconds * 1000))
        log = await page.inner_text("#log")
        hud = {k: await page.inner_text(f"#{k}") for k in ["conn", "rtt", "k-audio", "k-gaps", "k-video", "k-vad", "k-utt", "vsum", "ttfab", "ttfab-sub", "dist"]}
        n_keyframes = await page.locator(".kf").count()
        await page.screenshot(path=screenshot, full_page=True)
        await browser.close()

    stats = json.loads(urllib.request.urlopen(url.rstrip("/") + "/api/stats").read())
    print("HUD:", hud)
    print("server sessions:", json.dumps(stats))
    print("log tail:\n" + "\n".join(log.splitlines()[-12:]))
    sess = max(stats.values(), key=lambda s: s["audio_frames"])
    checks = {
        "no page errors": not errors,
        "connected": hud["conn"].startswith("connected"),
        "audio streamed (>= 80% of real time)": sess["audio_frames"] >= 0.8 * seconds * 50,
        "video streamed": sess["video_frames"] >= seconds * 3,
        "speech detected": "speech started" in log,
        "tentative ends detected": "tentative end" in log,
        "keyframes shown in HUD": n_keyframes >= 1,
        "agent answered and its audio played": "agent audio playing" in log,
        "TTFAB shown in HUD": hud.get("ttfab", "–") not in ("–", ""),
        "video mostly NOT sent to the model (>= 80% saved)": sess["video_frames"] > 0 and n_keyframes <= 0.2 * sess["video_frames"],
    }
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    if errors:
        print("page errors:", errors[:5])
    return 0 if all(checks.values()) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765/")
    ap.add_argument("--wav", default=str(ROOT / "bench" / "data" / "vad" / "clean.wav"))
    ap.add_argument("--seconds", type=float, default=14)
    ap.add_argument("--screenshot", default=str(ROOT / "bench" / "results" / "browser_smoke.png"))
    ap.add_argument("--y4m", help="fake camera file (bench/make_y4m.py); default: Chrome's test pattern")
    a = ap.parse_args()
    sys.exit(asyncio.run(run(a.url, a.wav, a.seconds, a.screenshot, a.y4m)))


if __name__ == "__main__":
    main()
