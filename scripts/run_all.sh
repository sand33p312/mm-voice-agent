#!/usr/bin/env bash
# Every benchmark in one go, for the numbers in docs/REPORT.md (about 25 minutes, no live part).
#   bash scripts/run_all.sh
# Writes bench/results/*.txt|json and a one-page bench/results/SUMMARY.md.
# Uses Groq's free tier: run it at most once or twice a day (about 130K of 200K daily tokens).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p bench/results
R=bench/results

start_server() {
  python -m saccade.server > "$1" 2>&1 &
  SERVER=$!
  for i in $(seq 1 90); do curl -sf http://127.0.0.1:8765/healthz >/dev/null && return 0; sleep 1; done
  echo "server did not start, see $1"; exit 1
}
stop_server() { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; sleep 1; }
trap 'kill ${SERVER:-0} 2>/dev/null || true' EXIT

echo "==> [1/8] Unit tests"
python -m pytest -q | tee $R/pytest.txt

echo "==> [2/8] Phase 1: VAD on labelled tracks (4 conditions)"
[ -f bench/data/vad/clean.json ] || python bench/vad_testset.py
python bench/vad_eval.py | tee $R/vad_eval.txt

echo "==> [3/8] Phase 2: frame selection vs fixed-rate sampling (4 scripted clips)"
[ -f bench/data/vision/truth.json ] || python bench/vision_testset.py
for s in 1 2 3; do [ -f bench/data/vision_seed$s/truth.json ] || python bench/vision_testset.py --seed $s; done
{ python bench/vision_eval.py
  for s in 1 2 3; do echo; echo "--- variant $s ---"
    python bench/vision_eval.py --data bench/data/vision_seed$s --out $R/vision_eval_seed$s.json | sed -n 4,9p; done
} | tee $R/vision_eval.txt

echo "==> [4/8] Phase 3: Whisper encoder window sweep"
python bench/asr_ctx_check.py | tee $R/asr_ctx_check.txt
export SACCADE_ASR_AUDIO_CTX="$(cat $R/asr_ctx.txt 2>/dev/null || echo 8)"

echo "==> [5/8] Phase 3: Groq availability, then TTFAB over 30 spoken questions"
start_server $R/bench_server_log.txt
python scripts/groq_check.py | tee $R/groq_check.txt || true
python bench/ttfab_bench.py --runs 30 | tee $R/ttfab_bench.txt
stop_server

echo "==> [6/8] Phase 4: echo gate offline"
python bench/echo_gate_eval.py | tee $R/echo_gate_eval.txt

echo "==> [7/8] Phase 4: barge-in benchmark"
start_server $R/bargein_server_log.txt
python bench/bargein_bench.py | tee $R/bargein_bench.txt
stop_server

echo "==> [8/8] Summary"
python bench/summarize.py | tee $R/SUMMARY.md
