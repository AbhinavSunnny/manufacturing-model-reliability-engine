"""Tests for the drift-triggered retraining orchestrator."""

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from ml.drift.retrain_on_drift import (
    Lock,
    check_and_retrain,
    recently_retrained,
    should_retrain,
)


EXPERIMENT_NAME = "test-retrain"


def test_should_retrain_false_when_few_samples():
    assert should_retrain(99, 0.5, min_samples=100) is False


def test_should_retrain_false_when_no_significant_drift():
    assert should_retrain(200, 0.05, min_samples=100, threshold=0.2) is False


def test_should_retrain_true_when_significant():
    assert should_retrain(200, 0.5, min_samples=100, threshold=0.2) is True


def test_lock_prevents_overlap(tmp_path):
    path = str(tmp_path / "retrain.lock")

    lock = Lock(path)
    assert lock.acquire() is True

    # A second lock on the same file must fail while the first is held.
    other = Lock(path)
    assert other.acquire() is False

    lock.release()

    # After release, a new lock can be acquired.
    third = Lock(path)
    assert third.acquire() is True
    third.release()


@pytest.fixture
def client(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    return MlflowClient()


def _log_run(model_type):
    with mlflow.start_run() as run:
        mlflow.log_params({"model_name": model_type})
        mlflow.log_metrics({"recall": 0.9})
    return run.info.run_id


def test_recently_retrained_true_for_recent_run(client):
    _log_run("random_forest")
    assert recently_retrained(
        client,
        "random_forest",
        cooldown_hours=24,
        experiment_name=EXPERIMENT_NAME,
    ) is True


def test_recently_retrained_false_when_no_run(client):
    assert recently_retrained(
        client,
        "random_forest",
        cooldown_hours=24,
        experiment_name=EXPERIMENT_NAME,
    ) is False


def test_check_and_retrain_no_data_when_log_missing(tmp_path):
    result = check_and_retrain(
        str(tmp_path / "missing" / "predictions.db"),
        str(tmp_path / "missing" / "reference.json"),
        str(tmp_path / "missing" / "retrain.lock"),
    )
    assert result["status"] == "no_data"
