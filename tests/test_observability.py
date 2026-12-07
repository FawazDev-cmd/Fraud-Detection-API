import json
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.schemas import FEATURES
from app.core.operational_logging import logger
from app.main import app


@pytest.fixture
def recorded_events(caplog):
    logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


def test_request_logs_correlate_without_payloads_or_client_ids(recorded_events):
    transaction = {**dict.fromkeys(FEATURES, 0.0), "Amount": 7421.125}
    headers = {"X-Request-ID": "synthetic_client_id", "Authorization": "Bearer synthetic_auth"}
    with TestClient(app) as client:
        success = client.post("/predict?private=synthetic_query", json=transaction, headers=headers)
        invalid = client.post("/predict", json={**transaction, "extra": "synthetic_payload"})
        incomplete = {**transaction, "V1": "PLACEHOLDER"}
        del incomplete["V2"]
        nonfinite = client.post(
            "/predict", content=json.dumps(incomplete).replace('"PLACEHOLDER"', "1e309"),
            headers={"Content-Type": "application/json"},
        )
        with patch.object(app.state.model, "predict_proba", side_effect=RuntimeError("synthetic_exception")):
            failure = client.post("/predict", json=transaction)

    raw_logs = [record.getMessage() for record in recorded_events.records if record.name == logger.name]
    events = [json.loads(line) for line in raw_logs]
    assert [event["event"] for event in events] == [
        "startup_started", "model_ready", "request_completed", "request_completed",
        "request_completed", "request_completed", "shutdown_completed",
    ]
    request_ids = set()
    for event, response, status, category in zip(
        events[2:-1], (success, invalid, nonfinite, failure), (200, 422, 422, 500),
        (None, "invalid_transaction", "invalid_transaction", "internal_error"), strict=True,
    ):
        assert response.status_code == event["status"] == status
        request_id = response.headers["X-Request-ID"]
        assert request_id == event["request_id"]
        assert UUID(request_id).version == 4
        assert request_id not in request_ids
        request_ids.add(request_id)
        assert event["method"] == "POST"
        assert event["route"] == "/predict"
        assert event["latency_ms"] >= 0
        assert event["error_category"] == category
        assert event["severity"] == ("ERROR" if status == 500 else "INFO")
        if status >= 400:
            assert response.json()["error"]["request_id"] == request_id

    for content in (*raw_logs, invalid.text, nonfinite.text, failure.text):
        assert "synthetic_" not in content
        assert "7421.125" not in content
        assert "fraud_probability" not in content
    assert all(record.exc_info is None for record in recorded_events.records if record.name == logger.name)


@pytest.mark.parametrize("category", ["configuration", "model_load"])
def test_failed_startup_logs_category_without_internal_values(monkeypatch, recorded_events, category):
    if category == "configuration":
        monkeypatch.setenv("FRAUD_THRESHOLD", "synthetic_secret_threshold")
    else:
        monkeypatch.setattr("app.ml.model_loader.MODEL_PATH", Path("synthetic_secret_artifact.joblib"))

    with pytest.raises(RuntimeError, match="Application startup failed") as failure, TestClient(app):
        pytest.fail("Startup unexpectedly succeeded")

    events = [json.loads(record.getMessage()) for record in recorded_events.records if record.name == logger.name]
    assert events == [
        {"event": "startup_started", "severity": "INFO"},
        {"event": "startup_failed", "severity": "ERROR", "error_category": category},
    ]
    assert "synthetic_secret" not in "".join(traceback.format_exception(failure.value))


def test_configured_uvicorn_path_does_not_log_query_strings():
    root = Path(__file__).resolve().parents[1]
    command = next(line[4:] for line in (root / "Dockerfile").read_text().splitlines() if line.startswith("CMD "))
    script = textwrap.dedent('''
        import asyncio
        import json
        import sys

        import httpx
        import uvicorn

        from app.api.schemas import FEATURES

        async def probe():
            command = json.loads(sys.argv[1])
            config = uvicorn.Config(command[1], host="127.0.0.1", port=0,
                                    access_log="--no-access-log" not in command)
            server = uvicorn.Server(config)
            task = asyncio.create_task(server.serve())
            try:
                for _ in range(200):
                    if server.started or task.done():
                        break
                    await asyncio.sleep(0.025)
                assert server.started
                port = server.servers[0].sockets[0].getsockname()[1]
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                    response = await client.post("/predict?private=synthetic_query", json=dict.fromkeys(FEATURES, 0.0))
                    assert response.status_code == 200
            finally:
                server.should_exit = True
                await task

        asyncio.run(probe())
    ''')
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, command], cwd=root,
        capture_output=True, text=True, timeout=30, check=True,
    )
    output = result.stdout + result.stderr
    assert "synthetic_query" not in output
    assert result.stdout == ""
    request_logs = [json.loads(line) for line in output.splitlines() if line.startswith('{"event": "request_completed"')]
    assert len(request_logs) == 1
    assert request_logs[0]["route"] == "/predict"
    assert request_logs[0]["status"] == 200
