"""Schema and data-quality validation for incoming records."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {
    "sensor_reading",
    "usage_hours",
    "temperature_c",
    "vibration_index",
    "days_since_maintenance",
    "target",
}


class DataValidationError(Exception):
    """Raised when an ingested dataset fails schema or quality checks."""


def validate_schema(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")


def validate_quality(df: pd.DataFrame, max_null_fraction: float = 0.3) -> None:
    if df.empty:
        raise DataValidationError("Dataset is empty.")

    null_fractions = df[list(REQUIRED_COLUMNS)].isna().mean()
    bad_columns = null_fractions[null_fractions > max_null_fraction]
    if not bad_columns.empty:
        raise DataValidationError(
            f"Columns exceed max null fraction ({max_null_fraction}): {bad_columns.to_dict()}"
        )

    numeric_cols = df[list(REQUIRED_COLUMNS)].select_dtypes(include="number")
    if (numeric_cols < 0).any().any():
        raise DataValidationError("Negative values found in numeric columns that should be non-negative.")


def validate(df: pd.DataFrame) -> None:
    validate_schema(df)
    validate_quality(df)
