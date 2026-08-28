"""Shared configuration, read from environment variables (see .env.example).

Every component of the stack (MinIO, MLflow, Feast, Dagster, the notebook)
reads the same handful of settings from here so there is exactly one place
that defines "where things live" for the local demo.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "http://127.0.0.1:9000")
MINIO_ROOT_USER = os.environ.get("MINIO_ROOT_USER", "minioadmin")
MINIO_ROOT_PASSWORD = os.environ.get("MINIO_ROOT_PASSWORD", "minioadmin")
MLFLOW_BUCKET = os.environ.get("MLFLOW_BUCKET", "mlflow")

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "irrbb-pass-through")
MLFLOW_REGISTERED_MODEL_NAME = os.environ.get(
    "MLFLOW_REGISTERED_MODEL_NAME", "irrbb-sigmoid-pass-through"
)

FEATURE_REPO_PATH = str(REPO_ROOT / "feature_repo")


def apply_minio_env_for_mlflow() -> None:
    """Point boto3 / mlflow's S3 artifact client at the local MinIO server."""
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", MINIO_ENDPOINT)
    os.environ.setdefault("AWS_ACCESS_KEY_ID", MINIO_ROOT_USER)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", MINIO_ROOT_PASSWORD)
