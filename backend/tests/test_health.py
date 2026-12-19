
from fastapi.testclient import TestClient

from app.main import app
from app.monitoring.health_manager import health_manager


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_liveness_endpoint():
    response = client.get("/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_readiness_endpoint():
    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_readiness_when_dependencies_are_healthy():

    original = health_manager.dependencies.copy()

    try:
        for dependency in health_manager.dependencies:
            health_manager.dependencies[dependency] = "healthy"

        response = client.get("/ready")

        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    finally:
        health_manager.dependencies.update(original)

def test_request_id_is_added_to_response():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")


def test_request_id_is_preserved():
    request_id = "manufacturing-test-001"

    response = client.get(
        "/health",
        headers={"X-Request-ID": request_id}
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id