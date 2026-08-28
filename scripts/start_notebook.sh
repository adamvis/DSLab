#!/usr/bin/env bash
# Launches Jupyter with the demo walkthrough notebook.
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f .env ] && set -a && source .env && set +a

exec uv run --group dev jupyter lab notebooks/demo_walkthrough.ipynb
