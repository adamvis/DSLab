#!/usr/bin/env bash
# Starts the Dagster webserver + daemon (dagster dev) with the asset graph
# for the IRRBB pass-through pipeline. Requires MinIO and MLflow (see
# start_minio.sh / start_mlflow.sh) to already be running.
#   UI: http://127.0.0.1:3000
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f .env ] && set -a && source .env && set +a

# Set (and mkdir) *after* sourcing .env: Dagster requires an absolute path
# and reloads .env itself, which would otherwise clobber this with a
# relative value if it were defined there instead.
export DAGSTER_HOME="$(pwd)/.dagster_home"
mkdir -p "$DAGSTER_HOME"

exec uv run dagster dev -h 127.0.0.1 -p 3000
