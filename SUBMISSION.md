# Submission: Saccade, a real-time multimodal voice agent

| Deliverable | Where |
|---|---|
| Code | this archive, also at https://github.com/sand33p312/mm-voice-agent |
| Report | [`docs/REPORT.pdf`](docs/REPORT.pdf) (LaTeX source in `docs/report/`, Markdown copy in `docs/REPORT.md`) |
| Demo video | https://drive.google.com/file/d/1hnfnG2hVBQghG7JXrDJ8iqn7Y1DOX6yA/view?usp=sharing |
| Setup and run | [`README.md`](README.md) |

## Results (MacBook Air M1, 8 GB RAM, free-tier models)

| Requirement | Target | Measured |
|---|---|---|
| Time to first audio byte, 30 spoken questions | < 500 ms | median 402 ms (best run 368 ms), 30/30 answers correct |
| Barge-in: playback and generation cancelled | < 150 ms | median 65 ms, 90th percentile 126 ms; volume ducked in a median of 29 ms |
| Frames sent to the vision model | few, informative | 11 of 410 (97% saved), all 10 scene changes kept |
| Voice activity detection | precise | 100% recall, no false triggers, 4 noise conditions |

Every number can be regenerated with `bash scripts/run_all.sh`; raw results are in `bench/results/`.

## Note on the demo video

The live part of the video was recorded while Groq's free tier allowed it. Groq now limits each
model to 100 requests a day on the free tier, and testing used that allowance, so the rest of the
video walks through the measured results in the report. The code runs unchanged on Groq's paid
tier, which removes the daily cap.

## Running it

```bash
bash scripts/setup_mac.sh            # Apple Silicon Mac, Python 3.12, ~5 minutes
# then put GROQ_API_KEY and GEMINI_API_KEY in .env (created by the setup script; both have free tiers)
source .venv/bin/activate
python -m saccade.server             # open http://127.0.0.1:8765 in Chrome and click Start
```

No API keys or model files are included in this archive.
