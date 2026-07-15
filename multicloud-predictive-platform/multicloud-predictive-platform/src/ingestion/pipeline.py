"""
Cloud-agnostic ingestion pipeline.

Reads raw CSV data (from local disk, or wherever it was staged), validates
it, cleans it, and persists both raw and processed copies through the active
StorageClient -- so the exact same pipeline code runs whether the target is
S3, GCS, Azure Blob, or the local filesystem.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.cloud import get_storage_client
from src.ingestion.validators import validate
from src.utils.logger import logger


class IngestionPipeline:
    def __init__(self, raw_prefix: str = "raw", processed_prefix: str = "processed"):
        self.storage = get_storage_client()
        self.raw_prefix = raw_prefix
        self.processed_prefix = processed_prefix

    def ingest_from_local_csv(self, local_csv_path: str | Path, dataset_name: str) -> pd.DataFrame:
        local_csv_path = Path(local_csv_path)
        logger.info(f"Reading raw dataset from {local_csv_path}")
        df = pd.read_csv(local_csv_path)

        raw_key = f"{self.raw_prefix}/{dataset_name}.csv"
        self.storage.upload_file(local_csv_path, raw_key)

        validate(df)
        cleaned = self._clean(df)

        processed_key = f"{self.processed_prefix}/{dataset_name}.parquet"
        self._persist_parquet(cleaned, processed_key)

        logger.info(
            f"Ingestion complete: {len(cleaned)} rows retained "
            f"(raw={raw_key}, processed={processed_key})"
        )
        return cleaned

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates()
        numeric_cols = df.select_dtypes(include="number").columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        return df.reset_index(drop=True)

    def _persist_parquet(self, df: pd.DataFrame, remote_key: str) -> str:
        import io

        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        return self.storage.upload_bytes(buffer.getvalue(), remote_key)

    def load_processed(self, dataset_name: str) -> pd.DataFrame:
        import io

        processed_key = f"{self.processed_prefix}/{dataset_name}.parquet"
        data = self.storage.download_bytes(processed_key)
        return pd.read_parquet(io.BytesIO(data))
