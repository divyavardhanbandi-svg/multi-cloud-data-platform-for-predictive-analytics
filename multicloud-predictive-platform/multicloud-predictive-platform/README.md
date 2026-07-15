# Multi-Cloud Data Platform for Predictive Analytics

A cloud-agnostic data platform that ingests equipment sensor data, engineers
features, trains a predictive-maintenance ML model, and serves risk
predictions through a REST API — all without hard-coding to a single cloud
provider. Switching between **AWS**, **GCP**, **Azure**, or a local
filesystem backend is a one-line configuration change, not a code change.

## Why "multi-cloud"

Every component that touches storage (ingestion, the model registry) talks
only to an abstract `StorageClient` interface (`src/cloud/base.py`). Concrete
adapters implement that interface for S3, GCS, Azure Blob, and local disk.
A factory (`src/cloud/factory.py`) picks the right adapter at runtime based
on the `CLOUD_PROVIDER` environment variable. No business logic anywhere
else in the codebase branches on cloud provider.

```
CLOUD_PROVIDER=aws     -> AWSStorageAdapter   (boto3 / S3)
CLOUD_PROVIDER=gcp     -> GCPStorageAdapter   (google-cloud-storage)
CLOUD_PROVIDER=azure   -> AzureStorageAdapter (azure-storage-blob)
CLOUD_PROVIDER=local   -> LocalStorageAdapter (filesystem, default for dev/tests)
```

## Architecture

```
                     ┌──────────────────────┐
                     │   Raw CSV / stream   │
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │  Ingestion Pipeline  │  validate → clean → persist
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │  Feature Engineering │  fit/transform, train-serve parity
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │    Model Trainer     │  GradientBoostingClassifier
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │   Model Registry     │  versioned artifacts + metadata
                     └──────────┬───────────┘
                                ▼
                     ┌──────────────────────┐
                     │   FastAPI Serving    │  /predict, /predict/batch, /train
                     └──────────────────────┘

        All storage reads/writes above route through:
                     ┌──────────────────────┐
                     │  StorageClient (ABC) │
                     ├─────┬─────┬─────┬────┤
                     │ AWS │ GCP │Azure│Local│
                     └─────┴─────┴─────┴────┘
```

## Project layout

```
multicloud-predictive-platform/
├── config/
│   └── settings.py          # env-driven settings (pydantic-settings)
├── src/
│   ├── cloud/                # multi-cloud storage abstraction
│   │   ├── base.py            # abstract StorageClient interface
│   │   ├── aws_adapter.py      # S3
│   │   ├── gcp_adapter.py      # Cloud Storage
│   │   ├── azure_adapter.py    # Blob Storage
│   │   ├── local_adapter.py    # filesystem (dev/tests default)
│   │   └── factory.py         # provider switch (get_storage_client)
│   ├── ingestion/
│   │   ├── validators.py      # schema + data-quality checks
│   │   └── pipeline.py        # ingest → validate → clean → persist
│   ├── features/
│   │   └── engineering.py     # fit/transform feature pipeline
│   ├── models/
│   │   ├── trainer.py         # trains + evaluates + registers a model
│   │   ├── registry.py        # versioned model artifact store
│   │   └── predictor.py       # loads latest model, serves predictions
│   ├── api/
│   │   ├── main.py            # FastAPI app
│   │   ├── routes.py          # /health /predict /predict/batch /train
│   │   └── schemas.py         # request/response models
│   └── utils/
│       └── logger.py          # structured logging (loguru)
├── scripts/
│   ├── generate_sample_data.py  # synthetic equipment-sensor dataset
│   └── train_model.py           # end-to-end ingest → train CLI
├── tests/                      # pytest suite (19 tests)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## The use case

The reference dataset models **predictive maintenance**: given equipment
telemetry (sensor readings, cumulative usage, temperature, vibration, days
since last maintenance), the model predicts whether the equipment is at
elevated risk of failure. The same architecture generalizes to any tabular
predictive-analytics workload — swap the feature set and target definition.

## Getting started

### 1. Install dependencies

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # defaults to CLOUD_PROVIDER=local, no credentials needed
```

### 2. Generate sample data and train a model

```bash
python scripts/generate_sample_data.py   # writes data/raw/equipment_sensor_data.csv
python scripts/train_model.py            # ingest -> validate -> engineer -> train -> register
```

Example output:

```
Evaluation metrics: {'accuracy': 0.856, 'precision': 0.768, 'recall': 0.608,
'f1_score': 0.679, 'roc_auc': 0.918, 'n_train': 4000, 'n_test': 1000}
```

### 3. Run the API

```bash
uvicorn src.api.main:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs
```

### 4. Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "sensor_reading": 78.5,
        "usage_hours": 1450,
        "temperature_c": 65.2,
        "vibration_index": 3.1,
        "days_since_maintenance": 45
      }'
```

```json
{"prediction": 0, "risk_probability": 0.1477, "model_version": "20260715T055940Z"}
```

## Switching cloud providers

Set `CLOUD_PROVIDER` and the matching credentials in `.env`:

| Provider | Env var | Required credentials |
|---|---|---|
| AWS S3 | `CLOUD_PROVIDER=aws` | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_BUCKET_NAME` |
| GCP Cloud Storage | `CLOUD_PROVIDER=gcp` | `GCP_PROJECT_ID`, `GCP_CREDENTIALS_JSON`, `GCP_BUCKET_NAME` |
| Azure Blob | `CLOUD_PROVIDER=azure` | `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_CONTAINER_NAME` |
| Local disk | `CLOUD_PROVIDER=local` (default) | none |

No other code changes are required — `get_storage_client()` resolves the
correct adapter automatically.

## Running with Docker

```bash
docker compose up --build
```

The container mounts `./data` and `./models_store` as volumes and exposes
the API on `http://localhost:8000`.

## Running the tests

```bash
pytest -q
```

19 tests cover the storage adapters, ingestion/validation, feature
engineering, model training/registry/inference, and the API endpoints —
all running against the local adapter so no cloud credentials are needed in
CI.

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service + active cloud provider status |
| POST | `/predict` | Single-record risk prediction |
| POST | `/predict/batch` | Batch risk predictions |
| POST | `/train?dataset_name=...` | Retrain and register a new model version from a processed dataset |

## Extending the platform

- **New data source**: add an ingestion method to `IngestionPipeline` (e.g. a
  streaming Kafka reader) — it can reuse the same validators and storage layer.
- **New cloud provider**: implement `StorageClient` and register it in
  `src/cloud/factory.py`.
- **New model**: swap the estimator in `ModelTrainer.train()`; the registry
  and predictor are model-agnostic (anything joblib-serializable works).
