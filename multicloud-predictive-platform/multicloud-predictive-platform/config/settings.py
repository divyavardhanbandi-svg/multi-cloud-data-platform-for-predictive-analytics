"""
Centralized application configuration.

Loads settings from environment variables (and a local .env file, if present)
so the same codebase can run unmodified against AWS, GCP, Azure, or a local
filesystem backend -- the core idea behind the multi-cloud platform.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class CloudProvider(str, Enum):
    AWS = "aws"
    GCP = "gcp"
    AZURE = "azure"
    LOCAL = "local"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", protected_namespaces=("settings_",)
    )

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    api_port: int = 8000
    model_registry_path: Path = Path("./models_store")

    # Active provider
    cloud_provider: CloudProvider = CloudProvider.LOCAL

    # AWS
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_region: str = "us-east-1"
    aws_bucket_name: str = "predictive-analytics-data"

    # GCP
    gcp_project_id: str | None = None
    gcp_credentials_json: str | None = None
    gcp_bucket_name: str = "predictive-analytics-data"

    # Azure
    azure_storage_connection_string: str | None = None
    azure_container_name: str = "predictive-analytics-data"


settings = Settings()
