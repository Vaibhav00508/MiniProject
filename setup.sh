#!/usr/bin/env bash
# One-time setup on macOS: venv, dependencies, XGBoost OpenMP fix, sample data, models.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q
bash scripts/fix_xgboost_macos.sh .venv/bin/python
[ -f .env ] || cp .env.example .env
.venv/bin/python scripts/train_models.py   # every service with a dataset (real data in data/real/, demo card data)
echo "Setup complete. Start the app with: ./run.sh"
