"""Google Cloud Storage adapter."""
from __future__ import annotations

from pathlib import Path

from google.cloud import storage
from google.cloud.exceptions import NotFound

from src.cloud.base import StorageClient
from src.utils.logger import logger


class GCPStorageAdapter(StorageClient):
    def __init__(self, bucket_name: str, project_id: str | None = None,
                 credentials_json: str | None = None):
        if credentials_json:
            self._client = storage.Client.from_service_account_json(credentials_json, project=project_id)
        else:
            self._client = storage.Client(project=project_id)
        self.bucket_name = bucket_name
        self._bucket = self._client.bucket(bucket_name)

    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        blob = self._bucket.blob(remote_key)
        blob.upload_from_filename(str(local_path))
        uri = f"gs://{self.bucket_name}/{remote_key}"
        logger.info(f"[gcp] uploaded {local_path} -> {uri}")
        return uri

    def download_file(self, remote_key: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._bucket.blob(remote_key).download_to_filename(str(local_path))
        return local_path

    def upload_bytes(self, data: bytes, remote_key: str) -> str:
        self._bucket.blob(remote_key).upload_from_string(data)
        return f"gs://{self.bucket_name}/{remote_key}"

    def download_bytes(self, remote_key: str) -> bytes:
        return self._bucket.blob(remote_key).download_as_bytes()

    def list_objects(self, prefix: str = "") -> list[str]:
        return [b.name for b in self._client.list_blobs(self.bucket_name, prefix=prefix)]

    def delete_object(self, remote_key: str) -> None:
        self._bucket.blob(remote_key).delete()

    def exists(self, remote_key: str) -> bool:
        try:
            return self._bucket.blob(remote_key).exists()
        except NotFound:
            return False
