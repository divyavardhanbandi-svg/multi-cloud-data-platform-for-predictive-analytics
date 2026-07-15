import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("CLOUD_PROVIDER", "local")

import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame(
        {
            "sensor_reading": rng.normal(70, 15, n).clip(0, 150),
            "usage_hours": rng.exponential(800, n).clip(0, 10000),
            "temperature_c": rng.normal(55, 12, n).clip(-10, 120),
            "vibration_index": rng.exponential(2.5, n).clip(0, 20),
            "days_since_maintenance": rng.integers(0, 365, n),
        }
    )
    risk = 0.03 * df.sensor_reading + 0.6 * df.vibration_index + rng.normal(0, 2, n)
    df["target"] = (risk > np.quantile(risk, 0.75)).astype(int)
    return df


@pytest.fixture
def tmp_storage_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir(exist_ok=True)
    return tmp_path
