#!/usr/bin/env bash
# One-command setup for Apple Silicon Macs (also works on Linux without the MLX extras).
#   bash scripts/setup_mac.sh
set -euo pipefail
cd "$(dirname "$0")/.."

say() { printf "\n\033[1m==> %s\033[0m\n" "$1"; }

say "Creating virtual environment (.venv, Python 3.12)"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  PIP=(uv pip install --python .venv/bin/python)
else
  PY=""
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<(3,14) else 1)'; then
      PY="$cand"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "Need Python 3.10 to 3.13. Easiest fix: brew install uv   (then re-run this script)"; exit 1
  fi
  "$PY" -m venv .venv
  PIP=(.venv/bin/python -m pip install)
  .venv/bin/python -m pip install -q --upgrade pip
fi

say "Installing Python dependencies"
"${PIP[@]}" -r requirements.txt
# Silero VAD: we only need its ONNX model file, not its torch dependency.
"${PIP[@]}" --no-deps silero-vad
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  "${PIP[@]}" -r requirements-mac.txt
else
  echo "(not Apple Silicon: skipping MLX extras)"
fi

say "Downloading Kokoro TTS model files into models/"
mkdir -p models
BASE=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
for f in voices-v1.0.bin kokoro-v1.0.onnx kokoro-v1.0.fp16.onnx; do
  if [ ! -s "models/$f" ]; then curl -L --fail --progress-bar -o "models/$f" "$BASE/$f"; else echo "models/$f already present"; fi
done

say "Downloading Piper TTS voices into models/piper/"
mkdir -p models/piper
.venv/bin/python -m piper_tts.download_voices --data-dir models/piper en_US-lessac-low en_US-lessac-medium \
  || echo "(Piper voice download failed; the probe will skip Piper)"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Put your GROQ_API_KEY and GEMINI_API_KEY in it."
fi

say "Done. Activate with:  source .venv/bin/activate"
