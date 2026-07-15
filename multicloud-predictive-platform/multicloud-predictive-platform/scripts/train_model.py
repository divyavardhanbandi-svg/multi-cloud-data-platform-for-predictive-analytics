"""End-to-end pipeline runner: ingest raw CSV -> validate/clean -> train ->
register model. Run: python scripts/train_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.pipeline import IngestionPipeline
from src.models.trainer import ModelTrainer
from src.utils.logger import logger

RAW_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "equipment_sensor_data.csv"
DATASET_NAME = "equipment_sensor_data"


def main() -> None:
    if not RAW_CSV.exists():
        logger.error(f"Raw dataset not found at {RAW_CSV}. Run scripts/generate_sample_data.py first.")
        sys.exit(1)

    pipeline = IngestionPipeline()
    df = pipeline.ingest_from_local_csv(RAW_CSV, dataset_name=DATASET_NAME)

    trainer = ModelTrainer()
    metrics = trainer.train(df)

    logger.info("=== Training pipeline complete ===")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value}")


if __name__ == "__main__":
    main()
