#!/bin/bash
# Start the local AI detector and open it in the browser.
# First run creates .venv and downloads ~8 GB of models (one time).
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First run: setting up Python environment…"
  python3 -m venv .venv || { echo "python3 not found — install Python 3.10+ from python.org"; exit 1; }
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt || exit 1
fi
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python server.py "$@"
