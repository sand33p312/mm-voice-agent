#!/usr/bin/env bash
# Phase 1 check on this Mac: install new deps, run tests, measure VAD precision,
# then start the server so you can try it live in Chrome.
#   bash scripts/run_phase1.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p bench/results

echo "==> Installing Phase 1 dependencies"
python -m pip install -q -r requirements.txt
python -m pip install -q --no-deps silero-vad

echo "==> Unit tests"
python -m pytest -q

echo "==> Building labelled VAD test tracks (first time takes about a minute)"
python bench/vad_testset.py

echo "==> VAD precision on this machine"
python bench/vad_eval.py | tee bench/results/vad_eval.txt

echo
echo "==> Starting the server. Chrome will open; click Start and talk."
echo "    (Stop the server with Ctrl+C when done.)"
( sleep 2; open -a "Google Chrome" "http://127.0.0.1:8765/" 2>/dev/null || open "http://127.0.0.1:8765/" ) &
python -m saccade.server 2>&1 | tee bench/results/server_log.txt
