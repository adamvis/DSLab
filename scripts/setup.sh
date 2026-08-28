#!/usr/bin/env bash
# One-time setup, run from git-bash (or any bash) at the repo root:
#   ./scripts/setup.sh
#
# No Docker involved: uv manages the Python environment, MinIO is a single
# native executable, and Feast/MLflow are pure-Python packages using local
# files/SQLite -- everything runs directly on the host.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "created .env from .env.example"
fi

echo "==> uv sync (creates .venv, installs pinned deps)"
uv sync

echo "==> downloading MinIO binary"
MINIO_BIN="$(./scripts/download_minio.sh | tail -1)"

echo "==> starting MinIO briefly to create the mlflow bucket"
set -a; source .env; set +a
"$MINIO_BIN" server ./data/minio --address ":9000" --console-address ":9001" > /tmp/irrbb_minio_setup.log 2>&1 &
MINIO_PID=$!
trap 'kill $MINIO_PID 2>/dev/null || true' EXIT
uv run python -m irrbb_demo.minio_utils
kill $MINIO_PID 2>/dev/null || true
trap - EXIT

echo "==> generating synthetic data + registering Feast definitions"
uv run python -m irrbb_demo.features
(cd feature_repo && uv run --project .. feast apply)

echo ""
echo "Setup complete. Open four git-bash terminals for the live demo and run, one per terminal:"
echo "  ./scripts/start_minio.sh"
echo "  ./scripts/start_mlflow.sh"
echo "  ./scripts/start_dagster.sh"
echo "  ./scripts/start_notebook.sh   (optional, for the walkthrough notebook)"
