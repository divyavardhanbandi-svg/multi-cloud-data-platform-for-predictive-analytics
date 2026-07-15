"""API route handlers."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from config.settings import settings
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    TrainingResponse,
)
from src.ingestion.pipeline import IngestionPipeline
from src.models.predictor import Predictor
from src.models.trainer import ModelTrainer
from src.utils.logger import logger

router = APIRouter()

_predictor_cache: Predictor | None = None


def _get_predictor() -> Predictor:
    global _predictor_cache
    if _predictor_cache is None:
        try:
            _predictor_cache = Predictor()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=f"No trained model available yet. Train one via POST /train first. ({exc})",
            ) from exc
    return _predictor_cache


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", cloud_provider=settings.cloud_provider.value)


@router.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(payload: PredictionRequest) -> PredictionResponse:
    predictor = _get_predictor()
    result = predictor.predict([payload.model_dump()])[0]
    return PredictionResponse(**result)


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    predictor = _get_predictor()
    records = [r.model_dump() for r in payload.records]
    results = predictor.predict(records)
    return BatchPredictionResponse(predictions=[PredictionResponse(**r) for r in results])


@router.post("/train", response_model=TrainingResponse, tags=["training"])
def train(dataset_name: str = "equipment_sensor_data") -> TrainingResponse:
    global _predictor_cache
    pipeline = IngestionPipeline()
    try:
        df = pipeline.load_processed(dataset_name)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=404,
            detail=f"Processed dataset '{dataset_name}' not found. Run ingestion first. ({exc})",
        ) from exc

    trainer = ModelTrainer()
    metrics = trainer.train(df)
    _predictor_cache = None  # force reload of the newly trained model on next predict
    logger.info(f"Training complete: {metrics}")
    return TrainingResponse(**metrics)
