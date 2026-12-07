from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.schemas import FEATURES
from app.main import app
from app.services.prediction_service import predict_transaction


@pytest.mark.parametrize(("transaction", "expected_probability"), [
    (dict.fromkeys(FEATURES, 0.0), 0.015188991881560884),
    ({
        "Time": 3600.0,
        **{f"V{i}": (-1.0) ** i * i / 10 for i in range(1, 29)},
        "Amount": 42.75,
    }, 0.0002426897261109476),
])
def test_shipped_artifact_prediction_parity(monkeypatch, transaction, expected_probability):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.delenv("FRAUD_THRESHOLD", raising=False)

    with TestClient(app) as client:
        response = client.post("/predict", json=transaction)

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": pytest.approx(expected_probability, abs=1e-12),
        "is_fraud": False,
        "threshold": 0.5,
    }

@pytest.mark.parametrize("failure", [RuntimeError, FloatingPointError])
def test_prediction_failure_returns_500(failure):
    transaction = {feature: 0.0 for feature in FEATURES}
    with TestClient(app) as client:
        with patch.object(app.state.model, "predict_proba", side_effect=failure("Synthetic internal error")):
            response = client.post("/predict", json=transaction)

    assert response.status_code == 500
    assert response.json() == {"error": {
        "code": "internal_error",
        "message": "An internal error occurred.",
        "request_id": response.headers["X-Request-ID"],
    }}
    assert "Synthetic internal error" not in response.text


@pytest.mark.parametrize("failure", [ValueError, FloatingPointError])
def test_unrelated_backend_failure_on_extreme_input_remains_500(failure):
    transaction = {**dict.fromkeys(FEATURES, 0.0), "V28": 1e308}
    with TestClient(app) as client:
        with patch.object(app.state.model, "predict_proba", side_effect=failure("Synthetic backend failure")):
            response = client.post("/predict", json=transaction)

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "Synthetic backend failure" not in response.text


def test_invalid_probability_is_rejected():
    transaction = {feature: 0.0 for feature in FEATURES}
    mock_model = Mock(classes_=[0, 1])
    mock_model.predict_proba.return_value = [[0.9, 1.5]]

    with TestClient(app, raise_server_exceptions=False) as client:
        with patch.object(app.state, "model", mock_model):
            response = client.post("/predict", json=transaction)
    assert response.status_code == 500


@pytest.mark.parametrize("probabilities", [
    [[0.5, 1.5]], [[-0.1, 0.9]], [[0.5, float("nan")]],
    [[0.5, float("inf")]], [[float("-inf"), 0.5]], [[0.5, 0.4]],
    [[0.5]], [[0.5, 0.5], [0.5, 0.5]], [0.5, 0.5], [["0.5", "0.5"]],
])
def test_invalid_probability_output_raises_error(probabilities):
    mock_model = Mock(classes_=[0, 1])
    mock_model.predict_proba.return_value = probabilities

    features = [0.0] * len(FEATURES)

    with pytest.raises(ValueError, match="invalid probability output"):
        predict_transaction(mock_model, features, 0.5)


def test_reversed_class_order_is_accepted_and_uses_class_one(monkeypatch, fitted_estimator):
    monkeypatch.setattr(fitted_estimator, "classes_", [1, 0])
    monkeypatch.setattr(fitted_estimator, "predict_proba", lambda X: [[0.8, 0.2]])

    with patch("app.ml.model_loader.joblib.load", return_value=fitted_estimator), TestClient(app) as client:
        response = client.post("/predict", json=dict.fromkeys(FEATURES, 0.0))

    assert response.status_code == 200
    assert response.json() == {"fraud_probability": 0.8, "is_fraud": True, "threshold": 0.5}

@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.49, False),
        (0.50, True),
        (0.51, True),
    ],
)
def test_fraud_classification_uses_threshold(probability, expected):
    mock_model = Mock(classes_=[0, 1])
    mock_model.predict_proba.return_value = [
        [1 - probability, probability]
    ]

    features = [0.0] * len(FEATURES)

    result = predict_transaction(mock_model, features, 0.5)

    assert result["is_fraud"] is expected
    assert result["fraud_probability"] == probability
    assert result["threshold"] == 0.5
