"""Tests for the prediction endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import model_service


client = TestClient(app)

VALID_PAYLOAD = {
    "type": "M",
    "air_temperature": 300.0,
    "process_temperature": 310.0,
    "rotational_speed": 1500.0,
    "torque": 40.0,
    "tool_wear": 10.0,
}


@pytest.fixture
def mock_predict(monkeypatch):
    monkeypatch.setattr(
        model_service.model_manager,
        "predict",
        lambda features_df: (0.82, 1, "random_forest", 0.15),
    )


def test_predict_failure_class(mock_predict):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(0.82)
    assert body["prediction"] == 1
    assert body["prediction_label"] == "Failure"
    assert body["model_name"] == "random_forest"
    assert body["threshold"] == 0.15


def test_predict_normal_class(monkeypatch):
    monkeypatch.setattr(
        model_service.model_manager,
        "predict",
        lambda features_df: (0.05, 0, "xgboost", 0.30),
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 0
    assert body["prediction_label"] == "Normal"
    assert body["model_name"] == "xgboost"


def test_predict_invalid_machine_type():
    payload = {**VALID_PAYLOAD, "type": "X"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_out_of_range_value():
    payload = {**VALID_PAYLOAD, "air_temperature": 999.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_field():
    payload = {key: value for key, value in VALID_PAYLOAD.items() if key != "torque"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_no_model_loaded(monkeypatch):
    monkeypatch.setattr(model_service.model_manager, "active", None)
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 503


class _FakeModel:
    def predict_proba(self, X):
        return [[0.2, 0.8]]


def test_predict_endpoint_with_loaded_model(monkeypatch):
    # Exercises the full path (build_features -> real predict -> response),
    # not a mocked predict, to confirm the endpoint works end-to-end.
    monkeypatch.setattr(
        model_service.model_manager,
        "active",
        (_FakeModel(), "random_forest", 0.15),
    )

    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["probability"] == pytest.approx(0.8)
    assert body["prediction"] == 1
    assert body["prediction_label"] == "Failure"
    assert body["model_name"] == "random_forest"
    assert body["threshold"] == 0.15
