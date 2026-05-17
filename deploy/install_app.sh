#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/stunting-api}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -f "$APP_DIR/requirements.txt" ]; then
  echo "requirements.txt tidak ditemukan di $APP_DIR"
  exit 1
fi

if [ ! -f "$APP_DIR/models/best_model_random_forest.joblib" ]; then
  echo "Model tidak ditemukan di $APP_DIR/models/best_model_random_forest.joblib"
  exit 1
fi

cd "$APP_DIR"

"$PYTHON_BIN" -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "Virtualenv dan dependency selesai di-install di $APP_DIR/.venv"
