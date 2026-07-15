"""Inference-time wrapper: loads the latest registered model + feature
pipeline once, then serves predictions for new records."""
from __future__ import annotations

import pandas as pd

from src.features.engineering import FEATURE_COLUMNS
from src.models.registry import ModelRegistry
from src.utils.logger import logger


class Predictor:
    def __init__(self, model_name: str = "predictive_model", version: str | None = None):
        self.model_name = model_name
        registry = ModelRegistry()
        if version:
            self.model, self.feature_engineer, self.metadata = registry.load_version(version, model_name)
        else:
            self.model, self.feature_engineer, self.metadata = registry.load_latest(model_name)
        logger.info(f"Loaded model '{model_name}' version {self.metadata.get('version')}")

    def predict(self, records: list[dict]) -> list[dict]:
        df = pd.DataFrame(records)
        engineered = self.feature_engineer.transform(df)
        X = engineered[FEATURE_COLUMNS]

        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)[:, 1]

        return [
            {
                "prediction": int(pred),
                "risk_probability": round(float(prob), 4),
                "model_version": self.metadata.get("version"),
            }
            for pred, prob in zip(predictions, probabilities)
        ]
