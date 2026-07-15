"""Training pipeline for the predictive-analytics model.

Trains a gradient-boosted classifier that predicts an operational-risk /
failure-likelihood target from equipment sensor and usage data, then
registers the model + feature pipeline through the ModelRegistry.
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.features.engineering import FEATURE_COLUMNS, TARGET_COLUMN, FeatureEngineer
from src.models.registry import ModelRegistry
from src.utils.logger import logger


class ModelTrainer:
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.registry = ModelRegistry()

    def train(self, df: pd.DataFrame, model_name: str = "predictive_model") -> dict:
        feature_engineer = FeatureEngineer()
        engineered = feature_engineer.fit_transform(df)

        X = engineered[FEATURE_COLUMNS]
        y = engineered[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        model = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=self.random_state,
        )
        logger.info(f"Training GradientBoostingClassifier on {len(X_train)} rows...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
        }
        logger.info(f"Evaluation metrics: {metrics}")

        version = self.registry.save(model, feature_engineer, metrics, model_name=model_name)
        metrics["version"] = version
        return metrics
