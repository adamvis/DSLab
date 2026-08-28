"""Bootstrap the MinIO bucket that MLflow uses as its S3-compatible artifact store."""

from __future__ import annotations

import time

import boto3
from botocore.client import Config as BotoConfig
from botocore.exceptions import ClientError, EndpointConnectionError

from irrbb_demo.config import MINIO_ENDPOINT, MINIO_ROOT_PASSWORD, MINIO_ROOT_USER, MLFLOW_BUCKET


def _client():
    return boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_ROOT_USER,
        aws_secret_access_key=MINIO_ROOT_PASSWORD,
        config=BotoConfig(signature_version="s3v4"),
        region_name="us-east-1",
    )


def wait_for_minio(timeout_s: int = 30) -> None:
    client = _client()
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            client.list_buckets()
            return
        except (ClientError, EndpointConnectionError) as exc:
            last_err = exc
            time.sleep(1)
    raise TimeoutError(f"MinIO not reachable at {MINIO_ENDPOINT} after {timeout_s}s: {last_err}")


def ensure_bucket(bucket: str = MLFLOW_BUCKET) -> None:
    client = _client()
    existing = {b["Name"] for b in client.list_buckets().get("Buckets", [])}
    if bucket not in existing:
        client.create_bucket(Bucket=bucket)
        print(f"created MinIO bucket '{bucket}'")
    else:
        print(f"MinIO bucket '{bucket}' already exists")


if __name__ == "__main__":
    wait_for_minio()
    ensure_bucket()
