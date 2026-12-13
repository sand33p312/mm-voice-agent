#!/usr/bin/env bash
# Phase 4 on this Mac: tests, the barge-in benchmark (interruptions, backchannels, echo),
# then the live agent in Chrome.
#   bash scripts/run_phase4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p bench/results
if [ -z "${SACCADE_ASR_AUDIO_CTX:-}" ] && [ -f bench/results/asr_ctx.txt ]; then
  export SACCADE_ASR_AUDIO_CTX="$(cat bench/results/asr_ctx.txt)"
fi

echo "==> Unit tests"
python -m pytest -q

echo "==> Echo gate, offline (agent's own voice at -30/-20/-14 dB, with and without the gate)"
python bench/echo_gate_eval.py | tee bench/results/echo_gate_eval.txt

echo "==> Starting the server for the benchmark"
python -m saccade.server > bench/results/bargein_server_log.txt 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8765/healthz >/dev/null && break; sleep 1; done

echo "==> Barge-in benchmark: 16 interruptions, 6 backchannels, 8 echo trials (about 5 minutes)"
python bench/bargein_bench.py | tee bench/results/bargein_bench.txt
kill $SERVER 2>/dev/null || true
sleep 1

echo
echo "==> Live: Chrome opens. Ask for something long (\"tell me a story\") and talk over it."
echo "    Try it with speakers too: the agent should not interrupt itself. Ctrl+C to stop."
( sleep 3; open -a "Google Chrome" "http://127.0.0.1:8765/" 2>/dev/null || open "http://127.0.0.1:8765/" ) &
python -m saccade.server 2>&1 | tee bench/results/server_log.txt
