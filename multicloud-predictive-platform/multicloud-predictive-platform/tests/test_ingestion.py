import pandas as pd
import pytest

from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.validators import DataValidationError, validate


def test_validate_passes_on_good_dataframe(sample_dataframe):
    validate(sample_dataframe)  # should not raise


def test_validate_fails_on_missing_columns():
    df = pd.DataFrame({"sensor_reading": [1, 2, 3]})
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate(df)


def test_validate_fails_on_empty_dataframe(sample_dataframe):
    empty = sample_dataframe.iloc[0:0]
    with pytest.raises(DataValidationError, match="empty"):
        validate(empty)


def test_ingest_from_local_csv(tmp_path, sample_dataframe, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "local")
    monkeypatch.chdir(tmp_path)

    csv_path = tmp_path / "input.csv"
    sample_dataframe.to_csv(csv_path, index=False)

    pipeline = IngestionPipeline()
    cleaned = pipeline.ingest_from_local_csv(csv_path, dataset_name="test_dataset")

    assert not cleaned.empty
    assert cleaned.isna().sum().sum() == 0

    reloaded = pipeline.load_processed("test_dataset")
    assert len(reloaded) == len(cleaned)
