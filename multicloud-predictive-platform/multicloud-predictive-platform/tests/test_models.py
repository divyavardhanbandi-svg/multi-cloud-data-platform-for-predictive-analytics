import pytest

from src.models.predictor import Predictor
from src.models.registry import ModelRegistry
from src.models.trainer import ModelTrainer


def test_train_returns_metrics(sample_dataframe, tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "local")
    monkeypatch.chdir(tmp_path)

    trainer = ModelTrainer()
    metrics = trainer.train(sample_dataframe, model_name="test_model")

    assert "accuracy" in metrics
    assert "version" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_registry_list_versions_after_training(sample_dataframe, tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "local")
    monkeypatch.chdir(tmp_path)

    trainer = ModelTrainer()
    trainer.train(sample_dataframe, model_name="test_model")

    registry = ModelRegistry()
    versions = registry.list_versions("test_model")
    assert len(versions) == 1


def test_predictor_end_to_end(sample_dataframe, tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUD_PROVIDER", "local")
    monkeypatch.chdir(tmp_path)

    trainer = ModelTrainer()
    trainer.train(sample_dataframe, model_name="test_model")

    predictor = Predictor(model_name="test_model")
    sample_record = sample_dataframe.drop(columns=["target"]).iloc[0].to_dict()
    results = predictor.predict([sample_record])

    assert len(results) == 1
    assert results[0]["prediction"] in (0, 1)
    assert 0.0 <= results[0]["risk_probability"] <= 1.0
