#!/usr/bin/env bash
# Downloads the native MinIO server binary for the current OS -- no Docker
# required. Works from git-bash on Windows (uname reports MINGW*/MSYS*) as
# well as Linux/macOS, since MinIO ships a single self-contained executable
# for each platform.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="$REPO_ROOT/bin"
mkdir -p "$BIN_DIR"

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    URL="https://dl.min.io/server/minio/release/windows-amd64/minio.exe"
    DEST="$BIN_DIR/minio.exe"
    ;;
  Darwin*)
    if [ "$(uname -m)" = "arm64" ]; then
      URL="https://dl.min.io/server/minio/release/darwin-arm64/minio"
    else
      URL="https://dl.min.io/server/minio/release/darwin-amd64/minio"
    fi
    DEST="$BIN_DIR/minio"
    ;;
  *)
    URL="https://dl.min.io/server/minio/release/linux-amd64/minio"
    DEST="$BIN_DIR/minio"
    ;;
esac

if [ -f "$DEST" ]; then
  echo "MinIO binary already present at $DEST"
else
  echo "Downloading MinIO from $URL"
  curl -sL -o "$DEST" "$URL"
  chmod +x "$DEST" || true
fi

echo "$DEST"
