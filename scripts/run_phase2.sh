#!/usr/bin/env bash
# Phase 2 check on this Mac: tests, frame-selection benchmark (4 clips),
# real scene-describer check (Gemini), then the live server in Chrome.
#   bash scripts/run_phase2.sh              (add --groq to also test Groq as describer, ~4 min)
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p bench/results

echo "==> Unit tests"
python -m pytest -q

echo "==> Building scripted video clips (reference + 3 variants)"
python bench/vision_testset.py
for s in 1 2 3; do python bench/vision_testset.py --seed $s; done

echo "==> Frame selection vs fixed-rate sampling"
{ python bench/vision_eval.py
  for s in 1 2 3; do echo; echo "--- variant $s ---"; python bench/vision_eval.py --data bench/data/vision_seed$s --out bench/results/vision_eval_seed$s.json | sed -n 4,9p; done
} | tee bench/results/vision_eval.txt

echo "==> Scene describer: how many facts survive in the text description (real API)"
BACKENDS=gemini
if [ "${1:-}" = "--groq" ]; then BACKENDS=gemini,groq; fi
python bench/describer_check.py --backends $BACKENDS | tee bench/results/describer_check.txt

echo
echo "==> Starting the server. In Chrome click Start, then move things in front of the camera."
( sleep 2; open -a "Google Chrome" "http://127.0.0.1:8765/" 2>/dev/null || open "http://127.0.0.1:8765/" ) &
python -m saccade.server 2>&1 | tee bench/results/server_log.txt
