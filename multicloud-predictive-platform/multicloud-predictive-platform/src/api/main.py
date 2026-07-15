"""FastAPI application entrypoint."""
from __future__ import annotations

from fastapi import FastAPI

from config.settings import settings
from src.api.routes import router
from src.utils.logger import logger

app = FastAPI(
    title="Multi-Cloud Data Platform for Predictive Analytics",
    description=(
        "Serves predictive-maintenance risk scores from a model trained on "
        "equipment sensor data, backed by a pluggable multi-cloud storage layer."
    ),
    version="1.0.0",
)

app.include_router(router)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info(f"Starting API with cloud provider = {settings.cloud_provider.value}")


@app.get("/", tags=["ops"])
def root() -> dict:
    return {
        "service": "multi-cloud-predictive-analytics",
        "cloud_provider": settings.cloud_provider.value,
        "docs": "/docs",
    }
