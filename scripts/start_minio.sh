#!/usr/bin/env bash
# Starts the native MinIO server (no Docker) with a web console for the demo.
# Leave this running in its own terminal for the whole session.
#   API:     http://127.0.0.1:9000
#   Console: http://127.0.0.1:9001
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f .env ] && set -a && source .env && set +a

MINIO_BIN="./bin/minio.exe"
[ -f "$MINIO_BIN" ] || MINIO_BIN="./bin/minio"
if [ ! -f "$MINIO_BIN" ]; then
  echo "MinIO binary not found -- run ./scripts/setup.sh first." >&2
  exit 1
fi

exec "$MINIO_BIN" server ./data/minio --address ":9000" --console-address ":9001"
