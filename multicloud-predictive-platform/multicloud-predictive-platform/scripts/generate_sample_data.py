"""Generates a synthetic equipment-sensor dataset for predictive maintenance.

Run: python scripts/generate_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "equipment_sensor_data.csv"
N_ROWS = 5000
SEED = 42


def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    sensor_reading = rng.normal(70, 15, n_rows).clip(0, 150)
    usage_hours = rng.exponential(800, n_rows).clip(0, 10000)
    temperature_c = rng.normal(55, 12, n_rows).clip(-10, 120)
    vibration_index = rng.exponential(2.5, n_rows).clip(0, 20)
    days_since_maintenance = rng.integers(0, 365, n_rows)

    risk_score = (
        0.03 * sensor_reading
        + 0.002 * usage_hours
        + 0.04 * temperature_c
        + 0.6 * vibration_index
        + 0.015 * days_since_maintenance
        + rng.normal(0, 2, n_rows)
    )
    threshold = np.quantile(risk_score, 0.75)
    target = (risk_score > threshold).astype(int)

    df = pd.DataFrame(
        {
            "sensor_reading": sensor_reading.round(2),
            "usage_hours": usage_hours.round(2),
            "temperature_c": temperature_c.round(2),
            "vibration_index": vibration_index.round(2),
            "days_since_maintenance": days_since_maintenance,
            "target": target,
        }
    )
    return df


if __name__ == "__main__":
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH}")
    print(f"Target distribution:\n{df['target'].value_counts(normalize=True)}")
