#!/usr/bin/env bash
# Starts the MLflow tracking server + UI, using MinIO as its S3-compatible
# artifact store and a local SQLite file as the backend metadata store.
# Leave this running in its own terminal for the whole session.
#   UI: http://127.0.0.1:5000
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f .env ] && set -a && source .env && set +a

export MLFLOW_S3_ENDPOINT_URL="${MINIO_ENDPOINT:-http://127.0.0.1:9000}"
export AWS_ACCESS_KEY_ID="${MINIO_ROOT_USER:-minioadmin}"
export AWS_SECRET_ACCESS_KEY="${MINIO_ROOT_PASSWORD:-minioadmin}"

exec uv run mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root "s3://${MLFLOW_BUCKET:-mlflow}/" \
  --host 127.0.0.1 \
  --port 5000
