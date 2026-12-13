#!/usr/bin/env bash
# Step 0 in one command: set up the environment, then run the latency probe.
#   bash scripts/run_step0.sh            # setup + all probes
#   bash scripts/run_step0.sh --skip groq
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/results
bash scripts/setup_mac.sh 2>&1 | tee bench/results/setup_log.txt
source .venv/bin/activate
export PYTHONUNBUFFERED=1
python scripts/probe_all.py "$@" 2>&1 | tee bench/results/probe_log.txt
printf "\n\033[1mStep 0 finished: results in bench/results/probe_summary.txt\033[0m\n"
