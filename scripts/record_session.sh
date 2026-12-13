#!/usr/bin/env bash
# Record a real session (camera frames + mic audio, kept on this Mac only) so
# frame selection can be tuned and replayed on real footage.
#   bash scripts/record_session.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
cat <<'TXT'

Recording a ~75 s session. After clicking Start in Chrome, do this slowly:
   1. Sit normally and talk about anything for ~10 s
   2. Pick up a cup or bottle, hold it still ~3 s, put it down
   3. Show your phone screen to the camera ~3 s, put it away
   4. Hold up 2 fingers ~3 s, then 4 fingers ~3 s
   5. Hold up a paper with a word written on it ~3 s
   6. Wave at the camera ~3 s
   7. Sit still ~5 s
Then click Stop in Chrome and press Ctrl+C here.

TXT
( sleep 2; open -a "Google Chrome" "http://127.0.0.1:8765/" 2>/dev/null || open "http://127.0.0.1:8765/" ) &
SACCADE_RECORD=1 python -m saccade.server 2>&1 | tee bench/results/record_log.txt
