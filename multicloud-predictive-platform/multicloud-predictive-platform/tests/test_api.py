import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(sample_dataframe, tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "local")
    monkeypatch.chdir(tmp_path)

    from src.ingestion.pipeline import IngestionPipeline
    from src.models.trainer import ModelTrainer

    csv_path = tmp_path / "equipment_sensor_data.csv"
    sample_dataframe.to_csv(csv_path, index=False)

    pipeline = IngestionPipeline()
    df = pipeline.ingest_from_local_csv(csv_path, dataset_name="equipment_sensor_data")
    ModelTrainer().train(df)

    import src.api.routes as routes_module
    routes_module._predictor_cache = None

    from src.api.main import app
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_endpoint(client):
    payload = {
        "sensor_reading": 78.5,
        "usage_hours": 1450.0,
        "temperature_c": 65.2,
        "vibration_index": 3.1,
        "days_since_maintenance": 45,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["risk_probability"] <= 1.0


def test_predict_batch_endpoint(client):
    payload = {
        "records": [
            {
                "sensor_reading": 78.5,
                "usage_hours": 1450.0,
                "temperature_c": 65.2,
                "vibration_index": 3.1,
                "days_since_maintenance": 45,
            },
            {
                "sensor_reading": 40.0,
                "usage_hours": 100.0,
                "temperature_c": 30.0,
                "vibration_index": 0.5,
                "days_since_maintenance": 5,
            },
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_train_endpoint(client):
    response = client.post("/train", params={"dataset_name": "equipment_sensor_data"})
    assert response.status_code == 200
    assert "accuracy" in response.json()
