"""Readiness states across primary/backup model load combinations."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.monitoring.health_manager import health_manager
from app.services import model_service


client = TestClient(app)


def _set_model_state(primary_loaded, backup_loaded):
    mm = model_service.model_manager
    mm.primary = ("pipeline", "random_forest", 0.15) if primary_loaded else None
    mm.backup = ("pipeline", "xgboost", 0.30) if backup_loaded else None
    mm.active = mm.primary if mm.primary is not None else mm.backup
    health_manager.update_model_status(mm.status())


@pytest.fixture(autouse=True)
def _reset_state():
    yield
    mm = model_service.model_manager
    mm.primary = mm.backup = mm.active = None
    health_manager.dependencies.update(
        {"primary_model": "not_loaded", "backup_model": "not_loaded"}
    )


def test_ready_when_both_models_healthy():
    _set_model_state(primary_loaded=True, backup_loaded=True)
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["degraded"] is False
    assert body["dependencies"] == {
        "primary_model": "healthy",
        "backup_model": "healthy",
    }


def test_ready_when_primary_only():
    _set_model_state(primary_loaded=True, backup_loaded=False)
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["degraded"] is True
    assert body["dependencies"]["primary_model"] == "healthy"
    assert body["dependencies"]["backup_model"] == "not_loaded"


def test_ready_when_backup_only():
    _set_model_state(primary_loaded=False, backup_loaded=True)
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["degraded"] is True
    assert body["dependencies"]["primary_model"] == "not_loaded"
    assert body["dependencies"]["backup_model"] == "healthy"


def test_not_ready_when_both_models_failed():
    _set_model_state(primary_loaded=False, backup_loaded=False)
    response = client.get("/ready")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["degraded"] is False
    assert body["dependencies"]["primary_model"] == "not_loaded"
    assert body["dependencies"]["backup_model"] == "not_loaded"
