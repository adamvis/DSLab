"""Thin wrapper for invoking the Feast CLI from Dagster/scripts.

Feast doesn't expose a `python -m feast` entry point, so we shell out to the
`feast` console script that uv installs alongside the interpreter in the
same virtual environment -- this keeps everything pinned to the project's
venv on both git-bash/Windows (`Scripts/feast.exe`) and Linux/macOS
(`bin/feast`), rather than depending on `feast` being on PATH.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

from irrbb_demo.config import FEATURE_REPO_PATH


def reassert_sqlite_converters() -> None:
    """Re-register Feast's sqlite3 type converters right before an online read.

    Feast's local online store registers global `sqlite3.register_converter`
    hooks for "date"/"datetime"/"timestamp" columns when
    `feast.infra.online_stores.sqlite` is imported. Because these converters
    are global to the `sqlite3` module (not per-connection), anything else in
    the same process that also registers a "timestamp" converter -- notably
    IPython, which mlflow imports lazily the first time it prints a clickable
    run/model link -- silently overwrites Feast's converter and breaks the
    online store with `ValueError: Invalid isoformat string: '<epoch>'`. Call
    this right before any `get_online_features()` call to make sure Feast's
    converters are the ones actually in effect at read time.
    """
    from feast.infra.online_stores.sqlite import (
        convert_date,
        convert_datetime,
        convert_timestamp,
    )

    sqlite3.register_converter("date", convert_date)
    sqlite3.register_converter("datetime", convert_datetime)
    sqlite3.register_converter("timestamp", convert_timestamp)


def _feast_cli_path() -> Path:
    venv_bin = Path(sys.executable).parent
    candidate = venv_bin / ("feast.exe" if sys.platform.startswith("win") else "feast")
    if candidate.exists():
        return candidate
    return Path("feast")  # fall back to PATH lookup


def run_feast(*args: str) -> str:
    cli = _feast_cli_path()
    result = subprocess.run(
        [str(cli), *args],
        cwd=FEATURE_REPO_PATH,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"`feast {' '.join(args)}` failed:\n{output}")
    return output


def feast_apply() -> str:
    return run_feast("apply")


def feast_materialize(start_iso: str, end_iso: str) -> str:
    return run_feast("materialize", start_iso, end_iso)
