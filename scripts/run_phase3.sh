#!/usr/bin/env bash
# Phase 3 on this Mac: tests, then the TTFAB benchmark (30 spoken questions about
# the scripted scenes, client-measured), then the live agent in Chrome.
#   bash scripts/run_phase3.sh [runs]
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1
RUNS="${1:-30}"
mkdir -p bench/results

echo "==> Unit tests"
python -m pytest -q

[ -f bench/data/vision/truth.json ] || python bench/vision_testset.py

echo "==> Whisper encoder window sweep (speed and accuracy, about 2 minutes)"
python bench/asr_ctx_check.py | tee bench/results/asr_ctx_check.txt || true
if [ -z "${SACCADE_ASR_AUDIO_CTX:-}" ] && [ -f bench/results/asr_ctx.txt ]; then
  export SACCADE_ASR_AUDIO_CTX="$(cat bench/results/asr_ctx.txt)"
fi
echo "    Whisper window: ${SACCADE_ASR_AUDIO_CTX:-full}"

echo "==> Starting the server for the benchmark"

python -m saccade.server > bench/results/bench_server_log.txt 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8765/healthz >/dev/null && break; sleep 1; done
grep -E "warm|models:" bench/results/bench_server_log.txt || true

if [ ! -f bench/results/image_cost_probe.json ] || [ "${2:-}" = "--probe" ]; then
  echo "==> Image cost probe: tokens and latency by image size (about 2 minutes)"
  python bench/image_cost_probe.py | tee bench/results/image_cost_probe.txt
fi

echo "==> Groq models available right now (free tier limits are per model, per day)"
python scripts/groq_check.py || true

echo "==> TTFAB benchmark: $RUNS runs (about 10 s each)"
python bench/ttfab_bench.py --runs "$RUNS" | tee bench/results/ttfab_bench.txt
kill $SERVER 2>/dev/null || true
sleep 1

echo
echo "==> Live: Chrome opens. Click Start and ask about what you show the camera."
echo "    Headphones recommended (otherwise the agent may hear itself). Ctrl+C to stop."
( sleep 3; open -a "Google Chrome" "http://127.0.0.1:8765/" 2>/dev/null || open "http://127.0.0.1:8765/" ) &
python -m saccade.server 2>&1 | tee bench/results/server_log.txt
