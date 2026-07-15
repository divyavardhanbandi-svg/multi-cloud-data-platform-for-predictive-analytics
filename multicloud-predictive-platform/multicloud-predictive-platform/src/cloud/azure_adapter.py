"""Azure Blob Storage adapter."""
from __future__ import annotations

from pathlib import Path

from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobServiceClient

from src.cloud.base import StorageClient
from src.utils.logger import logger


class AzureStorageAdapter(StorageClient):
    def __init__(self, connection_string: str, container_name: str):
        self._service_client = BlobServiceClient.from_connection_string(connection_string)
        self.container_name = container_name
        self._container_client = self._service_client.get_container_client(container_name)
        if not self._container_client.exists():
            self._container_client.create_container()

    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        with open(local_path, "rb") as f:
            self._container_client.upload_blob(name=remote_key, data=f, overwrite=True)
        uri = f"azure://{self.container_name}/{remote_key}"
        logger.info(f"[azure] uploaded {local_path} -> {uri}")
        return uri

    def download_file(self, remote_key: str, local_path: str | Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        stream = self._container_client.download_blob(remote_key)
        with open(local_path, "wb") as f:
            f.write(stream.readall())
        return local_path

    def upload_bytes(self, data: bytes, remote_key: str) -> str:
        self._container_client.upload_blob(name=remote_key, data=data, overwrite=True)
        return f"azure://{self.container_name}/{remote_key}"

    def download_bytes(self, remote_key: str) -> bytes:
        return self._container_client.download_blob(remote_key).readall()

    def list_objects(self, prefix: str = "") -> list[str]:
        return [b.name for b in self._container_client.list_blobs(name_starts_with=prefix)]

    def delete_object(self, remote_key: str) -> None:
        self._container_client.delete_blob(remote_key)

    def exists(self, remote_key: str) -> bool:
        try:
            self._container_client.get_blob_client(remote_key).get_blob_properties()
            return True
        except ResourceNotFoundError:
            return False
