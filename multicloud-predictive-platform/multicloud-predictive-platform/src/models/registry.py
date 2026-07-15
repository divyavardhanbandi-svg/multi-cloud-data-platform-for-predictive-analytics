"""
Model registry: versions and persists trained model artifacts (the model
itself + the fitted FeatureEngineer + metadata) through the active
StorageClient, so a model trained on any machine can be promoted and served
from any environment regardless of which cloud backs the registry.
"""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from typing import Any

import joblib

from src.cloud import get_storage_client
from src.utils.logger import logger

REGISTRY_PREFIX = "model_registry"


class ModelRegistry:
    def __init__(self) -> None:
        self.storage = get_storage_client()

    def save(self, model: Any, feature_engineer: Any, metrics: dict, model_name: str = "predictive_model") -> str:
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_key = f"{REGISTRY_PREFIX}/{model_name}/{version}"

        model_buffer = io.BytesIO()
        joblib.dump(model, model_buffer)
        self.storage.upload_bytes(model_buffer.getvalue(), f"{base_key}/model.joblib")

        fe_buffer = io.BytesIO()
        joblib.dump(feature_engineer, fe_buffer)
        self.storage.upload_bytes(fe_buffer.getvalue(), f"{base_key}/feature_engineer.joblib")

        metadata = {
            "model_name": model_name,
            "version": version,
            "created_at": version,
            "metrics": metrics,
        }
        self.storage.upload_bytes(json.dumps(metadata, indent=2).encode(), f"{base_key}/metadata.json")

        # Update "latest" pointer
        self.storage.upload_bytes(json.dumps({"latest_version": version}).encode(),
                                   f"{REGISTRY_PREFIX}/{model_name}/latest.json")

        logger.info(f"Registered model '{model_name}' version {version} (metrics={metrics})")
        return version

    def load_latest(self, model_name: str = "predictive_model") -> tuple[Any, Any, dict]:
        pointer_key = f"{REGISTRY_PREFIX}/{model_name}/latest.json"
        pointer = json.loads(self.storage.download_bytes(pointer_key))
        return self.load_version(pointer["latest_version"], model_name)

    def load_version(self, version: str, model_name: str = "predictive_model") -> tuple[Any, Any, dict]:
        base_key = f"{REGISTRY_PREFIX}/{model_name}/{version}"
        model = joblib.load(io.BytesIO(self.storage.download_bytes(f"{base_key}/model.joblib")))
        feature_engineer = joblib.load(io.BytesIO(self.storage.download_bytes(f"{base_key}/feature_engineer.joblib")))
        metadata = json.loads(self.storage.download_bytes(f"{base_key}/metadata.json"))
        return model, feature_engineer, metadata

    def list_versions(self, model_name: str = "predictive_model") -> list[str]:
        prefix = f"{REGISTRY_PREFIX}/{model_name}/"
        keys = self.storage.list_objects(prefix)
        versions = sorted({k.split("/")[2] for k in keys if k.endswith("metadata.json")})
        return versions
