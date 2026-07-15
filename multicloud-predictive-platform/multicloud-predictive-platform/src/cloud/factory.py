"""
Factory that returns the correct StorageClient implementation based on
config.settings.cloud_provider. This is the single switch point for
multi-cloud behavior -- nothing else in the codebase branches on provider.
"""
from __future__ import annotations

from functools import lru_cache

from config.settings import CloudProvider, settings
from src.cloud.base import StorageClient
from src.utils.logger import logger


@lru_cache(maxsize=1)
def get_storage_client() -> StorageClient:
    provider = settings.cloud_provider
    logger.info(f"Initializing storage client for provider: {provider.value}")

    if provider == CloudProvider.AWS:
        from src.cloud.aws_adapter import AWSStorageAdapter

        return AWSStorageAdapter(
            bucket_name=settings.aws_bucket_name,
            region_name=settings.aws_region,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
        )

    if provider == CloudProvider.GCP:
        from src.cloud.gcp_adapter import GCPStorageAdapter

        return GCPStorageAdapter(
            bucket_name=settings.gcp_bucket_name,
            project_id=settings.gcp_project_id,
            credentials_json=settings.gcp_credentials_json,
        )

    if provider == CloudProvider.AZURE:
        from src.cloud.azure_adapter import AzureStorageAdapter

        return AzureStorageAdapter(
            connection_string=settings.azure_storage_connection_string,
            container_name=settings.azure_container_name,
        )

    # Default / fallback: local filesystem (dev & tests)
    from src.cloud.local_adapter import LocalStorageAdapter

    return LocalStorageAdapter()
