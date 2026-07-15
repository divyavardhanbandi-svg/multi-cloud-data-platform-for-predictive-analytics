"""Pydantic request/response schemas for the prediction API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    sensor_reading: float = Field(..., description="Latest sensor reading")
    usage_hours: float = Field(..., ge=0, description="Cumulative usage hours")
    temperature_c: float = Field(..., description="Operating temperature in Celsius")
    vibration_index: float = Field(..., ge=0, description="Vibration index")
    days_since_maintenance: float = Field(..., ge=0, description="Days since last maintenance")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sensor_reading": 78.5,
                "usage_hours": 1450.0,
                "temperature_c": 65.2,
                "vibration_index": 3.1,
                "days_since_maintenance": 45,
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    records: list[PredictionRequest]


class PredictionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    prediction: int
    risk_probability: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class TrainingResponse(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    n_train: int
    n_test: int
    version: str


class HealthResponse(BaseModel):
    status: str
    cloud_provider: str
