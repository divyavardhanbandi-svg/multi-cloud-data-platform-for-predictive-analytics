"""
Abstract storage interface.

Every concrete cloud adapter (AWS S3, GCP Cloud Storage, Azure Blob, or the
local-filesystem fallback used for dev/tests) implements this same contract.
Application code (ingestion, feature engineering, model registry, API) never
imports a cloud SDK directly -- it only talks to this interface, which is
what makes the platform "multi-cloud": swapping providers is a one-line
config change (CLOUD_PROVIDER=aws|gcp|azure|local), not a code change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class StorageClient(ABC):
    """Common contract implemented by every cloud storage adapter."""

    @abstractmethod
    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        """Upload a local file to the remote store. Returns the remote URI."""

    @abstractmethod
    def download_file(self, remote_key: str, local_path: str | Path) -> Path:
        """Download a remote object to a local path. Returns the local path."""

    @abstractmethod
    def upload_bytes(self, data: bytes, remote_key: str) -> str:
        """Upload an in-memory byte payload. Returns the remote URI."""

    @abstractmethod
    def download_bytes(self, remote_key: str) -> bytes:
        """Download an object and return its raw bytes."""

    @abstractmethod
    def list_objects(self, prefix: str = "") -> list[str]:
        """List object keys under a given prefix."""

    @abstractmethod
    def delete_object(self, remote_key: str) -> None:
        """Delete a remote object."""

    @abstractmethod
    def exists(self, remote_key: str) -> bool:
        """Return True if the given key exists in the store."""
