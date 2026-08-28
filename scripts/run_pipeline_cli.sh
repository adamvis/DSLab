#!/usr/bin/env bash
# Fallback / smoke-test path: runs the whole pipeline (simulate -> feast ->
# train -> infer) as a straight sequential script, without Dagster. Useful
# to sanity-check the stack quickly, or if the Dagster UI can't be shown.
# Requires MinIO and MLflow to already be running.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f .env ] && set -a && source .env && set +a
export MLFLOW_S3_ENDPOINT_URL="${MINIO_ENDPOINT:-http://127.0.0.1:9000}"
export AWS_ACCESS_KEY_ID="${MINIO_ROOT_USER:-minioadmin}"
export AWS_SECRET_ACCESS_KEY="${MINIO_ROOT_PASSWORD:-minioadmin}"

uv run python -m irrbb_demo.run_pipeline
