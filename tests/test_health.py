from unittest.mock import patch

from fastapi.testclient import TestClient
from app.main import app

def test_health_check():
    with TestClient(app) as client:
        response= client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "healthy",
            "model_loaded": True
        }


def test_health_is_unready_before_startup_and_after_shutdown():
    client = TestClient(app)
    before_startup = client.get("/health")
    with TestClient(app) as ready_client:
        assert ready_client.get("/health").status_code == 200
        with patch.object(app.state, "model", None):
            unready = ready_client.get("/health")
    after_shutdown = client.get("/health")

    for response in (before_startup, unready, after_shutdown):
        assert response.status_code == 503
        assert response.json() == {"status": "unhealthy", "model_loaded": False}


def test_openapi_documents_ready_and_unready_health_responses():
    responses = app.openapi()["paths"]["/health"]["get"]["responses"]
    assert {"200", "503"} <= responses.keys()
