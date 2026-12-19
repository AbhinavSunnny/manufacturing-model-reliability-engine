"""Tests for MLflow model registration and promotion.

Uses a throwaway SQLite tracking store per test so the real ml/tracking/
store is never touched.
"""

import time

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from mlflow.tracking import MlflowClient

from ml.common import FEATURES, build_preprocessor
from ml.registry import register_models, validate_models


EXPERIMENT_NAME = "test-registry"

PASSING_METRICS = {
    "recall": 0.85,
    "precision": 0.50,
    "pr_auc": 0.80,
    "f1_score": 0.65,
}


@pytest.fixture
def client(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    return MlflowClient()


def _sample_features():
    return pd.DataFrame({
        "Type": ["L", "M", "H", "L", "M", "H", "L", "M", "H"],
        "Air temperature": [300.0] * 9,
        "Process temperature": [310.0] * 9,
        "Rotational speed": [1500.0] * 9,
        "Torque": [40.0] * 9,
        "Tool wear": [10.0] * 9,
    })


def _dummy_pipeline():
    df = _sample_features()
    y = [0, 1, 0, 1, 0, 1, 0, 1, 0]
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])
    pipeline.fit(df, y)
    return pipeline


def _log_run(model_type, metrics):
    pipeline = _dummy_pipeline()
    with mlflow.start_run() as run:
        mlflow.log_params({"model_name": model_type})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, "model")
    return run.info.run_id


def test_validate_metrics_passes():
    checks = validate_models.validate_metrics(PASSING_METRICS)
    assert all(check["passed"] for check in checks.values())


def test_validate_metrics_fails_below_thresholds():
    checks = validate_models.validate_metrics(
        {"recall": 0.50, "precision": 0.20, "pr_auc": 0.50, "f1_score": 0.30}
    )
    assert not all(check["passed"] for check in checks.values())


def test_find_latest_finished_run(client):
    _log_run("random_forest", PASSING_METRICS)
    time.sleep(0.02)
    _log_run("xgboost", PASSING_METRICS)

    run = register_models.find_latest_finished_run(
        client, "random_forest", EXPERIMENT_NAME
    )
    assert run.data.params["model_name"] == "random_forest"


def test_find_latest_finished_run_missing_raises(client):
    with pytest.raises(RuntimeError):
        register_models.find_latest_finished_run(
            client, "nonexistent", EXPERIMENT_NAME
        )


def test_register_model_is_idempotent(client):
    run_id = _log_run("random_forest", PASSING_METRICS)

    v1, created1 = register_models.register_model(
        client, "manufacturing-failure-primary", run_id
    )
    v2, created2 = register_models.register_model(
        client, "manufacturing-failure-primary", run_id
    )

    assert created1 is True
    assert created2 is False
    assert str(v1.version) == str(v2.version)


def test_set_model_alias(client):
    run_id = _log_run("random_forest", PASSING_METRICS)
    version, _ = register_models.register_model(
        client, "manufacturing-failure-primary", run_id
    )

    register_models.set_model_alias(
        client, "manufacturing-failure-primary", version.version, "production"
    )

    model = client.get_model_version_by_alias(
        "manufacturing-failure-primary", "production"
    )
    assert str(model.version) == str(version.version)


def test_register_and_promote_end_to_end(client):
    _log_run("random_forest", PASSING_METRICS)
    time.sleep(0.02)
    _log_run("xgboost", PASSING_METRICS)

    results = register_models.register_and_promote(
        client, _sample_features(), EXPERIMENT_NAME
    )

    assert len(results) == 2
    for result in results:
        assert result["validation_status"] == "passed"
        assert result["alias"] == "production"

    for model_name in (
        "manufacturing-failure-primary",
        "manufacturing-failure-backup",
    ):
        model = client.get_model_version_by_alias(model_name, "production")
        assert model is not None
