"""AWS S3 storage adapter."""
from __future__ import annotations

from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from src.cloud.base import StorageClient
from src.utils.logger import logger


class AWSStorageAdapter(StorageClient):
    def __init__(self, bucket_name: str, region_name: str, aws_access_key_id: str | None = None,
                 aws_secret_access_key: str | None = None):
        self.bucket_name = bucket_name
        self._client = boto3.client(
            "s3",
            region_name=region_name,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
        )

    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        self._client.upload_file(str(local_path), self.bucket_name, remote_key)
        uri = f"s3://{self.bucket_name}/{remote_key}"
        logger.info(f"[aws] uploaded {local_path} -> {uri}")
        return uri

    def download_file(self, remote_key: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket_name, remote_key, str(local_path))
        return local_path

    def upload_bytes(self, data: bytes, remote_key: str) -> str:
        self._client.put_object(Bucket=self.bucket_name, Key=remote_key, Body=data)
        return f"s3://{self.bucket_name}/{remote_key}"

    def download_bytes(self, remote_key: str) -> bytes:
        obj = self._client.get_object(Bucket=self.bucket_name, Key=remote_key)
        return obj["Body"].read()

    def list_objects(self, prefix: str = "") -> list[str]:
        paginator = self._client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys

    def delete_object(self, remote_key: str) -> None:
        self._client.delete_object(Bucket=self.bucket_name, Key=remote_key)

    def exists(self, remote_key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket_name, Key=remote_key)
            return True
        except ClientError:
            return False
