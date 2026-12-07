import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.api.schemas import FEATURES
from app.main import app


JSON_HEADERS = {"Content-Type": "application/json"}


def assert_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["message"]
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert set(error) <= {"code", "message", "request_id", "fields"}
    return error


def test_missing_feature_returns_422():
    transaction = {feature: 0.0 for feature in FEATURES}
    transaction.pop("V1")
    transaction["Amount"] = 7421.125

    with TestClient(app) as client:
        response = client.post("/predict", json=transaction)
    error = assert_error(response, 422, "invalid_transaction")
    assert error["fields"] == [["body", "V1"]]
    assert "7421.125" not in response.text

def test_extra_field_returns_422():
    transaction = {feature: 0.0 for feature in FEATURES}
    transaction["synthetic_secret_name"] = "synthetic_secret_value"

    with TestClient(app) as client:
        response = client.post("/predict", json=transaction)
    error = assert_error(response, 422, "invalid_transaction")
    assert error["fields"] == [["body"]]
    assert "synthetic_secret" not in response.text

def test_negative_amount_returns_422():
    transaction = {feature: 0.0 for feature in FEATURES}
    transaction["Amount"] = -1.0

    with TestClient(app) as client:
        response = client.post("/predict", json=transaction)
    assert assert_error(response, 422, "invalid_transaction")["fields"] == [["body", "Amount"]]


@pytest.mark.parametrize("media_type", [
    "application/json", "application/json; charset=UTF-8", "application/vnd.example+json",
    'Application/Vnd.Example+Json; charset="UTF-8"; profile="a;b"',
])
def test_supported_json_media_types_preserve_coercion(media_type):
    transaction = {**dict.fromkeys(FEATURES, 0.0), "V1": "1.25", "V2": True, "Amount": False}
    equivalent = {**transaction, "V1": 1.25, "V2": 1.0, "Amount": 0.0}

    with TestClient(app) as client:
        response = client.post("/predict", content=json.dumps(transaction), headers={"Content-Type": media_type})
        expected = client.post("/predict", json=equivalent)

    assert response.status_code == expected.status_code == 200
    assert response.json() == expected.json()


@pytest.mark.parametrize(("content", "status", "code"), [
    (b"{", 400, "invalid_json"),
    (b'{"V1":"\xff"}', 400, "invalid_json"),
    (b"", 422, "invalid_transaction"),
    (b"null", 422, "invalid_transaction"),
    (b"[1]", 422, "invalid_transaction"),
    (b'"synthetic_secret_value"', 422, "invalid_transaction"),
    (b'{"V1":"synthetic_secret_value"}', 422, "invalid_transaction"),
])
def test_invalid_json_and_body_shapes(content, status, code):
    with TestClient(app) as client:
        response = client.post("/predict", content=content, headers=JSON_HEADERS)

    assert_error(response, status, code)
    assert "synthetic_secret_value" not in response.text


@pytest.mark.parametrize("media_type", [
    None, "text/plain", "application/octet-stream", "application/+json",
    "application/invalid type+json", "application/foo(bar)+json",
    "application/json; charset=", 'application/json; charset="utf-8',
])
def test_nonempty_prediction_rejects_unsupported_media_type(media_type):
    headers = {"Content-Type": media_type} if media_type else {}
    content = json.dumps({**dict.fromkeys(FEATURES, 0.0), "Amount": 7421.125})
    with TestClient(app) as client:
        response = client.post("/predict", content=content, headers=headers)
        empty = client.post("/predict", content=b"", headers=headers)

    assert_error(response, 415, "unsupported_media_type")
    assert "7421.125" not in response.text
    assert_error(empty, 422, "invalid_transaction")


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity", "1e309", "-1e309", '"NaN"'])
def test_nonfinite_input_returns_safe_validation_error(token):
    transaction = {**dict.fromkeys(FEATURES, 0.0), "V1": "PLACEHOLDER", "Amount": 7421.125}
    content = json.dumps(transaction).replace('"PLACEHOLDER"', token)

    with TestClient(app) as client:
        response = client.post("/predict", content=content, headers=JSON_HEADERS)

    assert assert_error(response, 422, "invalid_transaction")["fields"] == [["body", "V1"]]
    assert "7421.125" not in response.text


@pytest.mark.parametrize("value", [1e308, -1e308])
def test_finite_input_that_overflows_scaling_returns_422(value):
    with TestClient(app) as client:
        response = client.post("/predict", json={**dict.fromkeys(FEATURES, 0.0), "V28": value})

    assert_error(response, 422, "numeric_overflow")
    assert str(value) not in response.text


def test_prediction_without_ready_model_returns_503():
    with TestClient(app) as client, patch.object(app.state, "model", None):
        response = client.post("/predict", json=dict.fromkeys(FEATURES, 0.0))

    assert_error(response, 503, "model_unavailable")

