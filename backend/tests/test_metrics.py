"""Tests for the Prometheus metrics wiring."""

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from app.main import app
from app.monitoring.metrics import MODEL_LOADED
from app.services import model_service
from app.services.model_service import ModelManager


client = TestClient(app)

VALID_PAYLOAD = {
    "type": "M",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500.0,
    "torque": 40.0,
    "tool_wear": 10.0,
}


@pytest.fixture(autouse=True)
def _reset_state():
    yield
    mm = model_service.model_manager
    mm.primary = mm.backup = mm.active = None
    MODEL_LOADED.labels(model_name="random_forest").set(0)
    MODEL_LOADED.labels(model_name="xgboost").set(0)


def _sample(name, labels):
    value = REGISTRY.get_sample_value(name, labels)
    return 0 if value is None else value


def test_metrics_endpoint_exposes_expected_names():
    response = client.get("/metrics")

    assert response.status_code == 200
    body = response.text
    for name in (
        "mre_predictions_total",
        "mre_prediction_latency_seconds",
        "mre_prediction_errors_total",
        "mre_model_loaded",
        # The GC collector exports on every OS; the process collector only
        # emits on Linux (it reads /proc), so we assert a cross-platform one.
        "python_gc_objects_collected_total",
    ):
        assert name in body


def test_prediction_increments_counters(monkeypatch):
    monkeypatch.setattr(
        model_service.model_manager,
        "predict",
        lambda features_df: (0.82, 1, "random_forest", 0.15),
    )

    total_labels = {"model_name": "random_forest", "prediction_label": "Failure"}
    latency_labels = {"model_name": "random_forest"}

    before_total = _sample("mre_predictions_total", total_labels)
    before_latency = _sample(
        "mre_prediction_latency_seconds_count", latency_labels
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    assert _sample("mre_predictions_total", total_labels) == before_total + 1
    assert (
        _sample("mre_prediction_latency_seconds_count", latency_labels)
        == before_latency + 1
    )


def test_prediction_error_counter_on_no_model(monkeypatch):
    monkeypatch.setattr(model_service.model_manager, "active", None)

    before = _sample(
        "mre_prediction_errors_total", {"error_type": "no_model_loaded"}
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 503
    assert (
        _sample(
            "mre_prediction_errors_total", {"error_type": "no_model_loaded"}
        )
        == before + 1
    )


def test_model_loaded_gauge_reflects_load_state(monkeypatch):
    def fake_load_one(self, path, name):
        if name == "xgboost":
            return None
        return ("pipeline", name, 0.15)

    monkeypatch.setattr(ModelManager, "_load_one", fake_load_one)

    model_service.model_manager.load()

    assert _sample("mre_model_loaded", {"model_name": "random_forest"}) == 1
    assert _sample("mre_model_loaded", {"model_name": "xgboost"}) == 0
