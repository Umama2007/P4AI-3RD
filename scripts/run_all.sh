#!/usr/bin/env bash
# Single-command end-to-end reproducible pipeline for Road Damage Classifier
# Runs local CPU/GPU training, logs all runs to Databricks MLflow, syncs outputs
# with the Unity Catalog Volume, downloads ./outputs/ artifacts, and runs pytest.

set -euo pipefail

export PYTHONUTF8=1
export MLFLOW_DISABLE_AGENT_HINT=1

if [ ! -f ".env" ] && [ -z "${DATABRICKS_USER:-}" ]; then
    echo "Error: Missing .env file (and DATABRICKS_USER is not set)." >&2
    echo "Copy .env.example to .env and fill in your Databricks settings first." >&2
    exit 1
fi

if [ -x ".venv/Scripts/python.exe" ]; then
    PYTHON_BIN=".venv/Scripts/python.exe"
elif [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
else
    PYTHON_BIN="python3"
fi

echo "=== [1/6] Verifying Databricks tracking server & Unity Catalog Volume ==="
"$PYTHON_BIN" -m src.databricks_setup

echo "=== [2/6] Preparing RDD2022 dataset & stratified 70/15/15 splits ==="
"$PYTHON_BIN" -m src.prepare_data

echo "=== [3/6] Running 25-trial Optuna hyperparameter tuning ==="
"$PYTHON_BIN" -m src.tune

echo "=== [4/6] Training baseline vs ResNet18 models & evaluating once on test set ==="
"$PYTHON_BIN" -m src.evaluate

echo "=== [5/6] Downloading final logged model & test artifacts to ./outputs/ ==="
"$PYTHON_BIN" -m src.sync_outputs --action download

echo "=== [6/6] Running automated test suite ==="
"$PYTHON_BIN" -m pytest -v

echo "=== Pipeline completed successfully! Launch web app with: ==="
echo "    $PYTHON_BIN -m uvicorn app.main:app --host 0.0.0.0 --port 7860"

