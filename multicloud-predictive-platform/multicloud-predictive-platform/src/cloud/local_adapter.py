"""Local filesystem adapter -- used for local dev, CI, and unit tests so the
whole pipeline runs without any real cloud credentials."""
from __future__ import annotations

import shutil
from pathlib import Path

from src.cloud.base import StorageClient
from src.utils.logger import logger


class LocalStorageAdapter(StorageClient):
    def __init__(self, root_dir: str | Path = "./data/lake"):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve(self, remote_key: str) -> Path:
        path = self.root_dir / remote_key
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        dest = self._resolve(remote_key)
        shutil.copyfile(local_path, dest)
        logger.info(f"[local] uploaded {local_path} -> {dest}")
        return str(dest)

    def download_file(self, remote_key: str, local_path: str | Path) -> Path:
        src = self._resolve(remote_key)
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local_path)
        return local_path

    def upload_bytes(self, data: bytes, remote_key: str) -> str:
        dest = self._resolve(remote_key)
        dest.write_bytes(data)
        return str(dest)

    def download_bytes(self, remote_key: str) -> bytes:
        return self._resolve(remote_key).read_bytes()

    def list_objects(self, prefix: str = "") -> list[str]:
        base = self.root_dir / prefix
        if base.is_file():
            return [str(base.relative_to(self.root_dir))]
        if not base.exists():
            return []
        return [
            str(p.relative_to(self.root_dir))
            for p in base.rglob("*")
            if p.is_file()
        ]

    def delete_object(self, remote_key: str) -> None:
        path = self._resolve(remote_key)
        if path.exists():
            path.unlink()

    def exists(self, remote_key: str) -> bool:
        return self._resolve(remote_key).exists()
