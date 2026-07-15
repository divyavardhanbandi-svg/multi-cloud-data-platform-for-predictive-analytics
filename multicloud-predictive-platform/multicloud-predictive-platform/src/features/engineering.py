"""Feature engineering for the predictive-maintenance use case.

Transforms cleaned raw sensor/usage data into the model-ready feature
matrix used by both training and online inference, guaranteeing that
training and serving stay consistent (no train/serve skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "sensor_reading",
    "usage_hours",
    "temperature_c",
    "vibration_index",
    "days_since_maintenance",
    "temp_vibration_interaction",
    "usage_per_day_since_maintenance",
    "sensor_zscore",
]

TARGET_COLUMN = "target"


class FeatureEngineer:
    """Stateful transformer: fit statistics on training data, reuse at inference time."""

    def __init__(self) -> None:
        self._sensor_mean: float | None = None
        self._sensor_std: float | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        self._sensor_mean = df["sensor_reading"].mean()
        self._sensor_std = df["sensor_reading"].std() or 1.0
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._sensor_mean is None:
            raise RuntimeError("FeatureEngineer must be fit() before transform().")

        out = df.copy()
        out["temp_vibration_interaction"] = out["temperature_c"] * out["vibration_index"]
        out["usage_per_day_since_maintenance"] = out["usage_hours"] / (
            out["days_since_maintenance"].replace(0, 1)
        )
        out["sensor_zscore"] = (out["sensor_reading"] - self._sensor_mean) / self._sensor_std
        out = out.replace([np.inf, -np.inf], np.nan)
        out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].fillna(0)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def get_params(self) -> dict:
        return {"sensor_mean": self._sensor_mean, "sensor_std": self._sensor_std}

    def set_params(self, params: dict) -> "FeatureEngineer":
        self._sensor_mean = params["sensor_mean"]
        self._sensor_std = params["sensor_std"]
        return self
