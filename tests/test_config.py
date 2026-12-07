from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.api.schemas import FEATURES
from app.core.config import load_fraud_threshold
from app.main import app


@pytest.mark.parametrize(("setting", "threshold", "is_fraud"), [
    (None, 0.5, False),
    ("0.01", 0.01, True),
    ("0", 0.0, True),
    ("1", 1.0, False),
])
def test_startup_threshold_reaches_prediction(monkeypatch, setting, threshold, is_fraud):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    if setting is None:
        monkeypatch.delenv("FRAUD_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("FRAUD_THRESHOLD", setting)

    with TestClient(app) as client:
        response = client.post("/predict", json=dict.fromkeys(FEATURES, 0.0))

    assert response.status_code == 200
    assert response.json()["threshold"] == threshold
    assert response.json()["is_fraud"] is is_fraud


@pytest.mark.parametrize("setting", ["", "  ", "invalid", "nan", "inf", "-inf", "-0.01", "1.01"])
def test_invalid_threshold_prevents_startup(monkeypatch, setting):
    monkeypatch.setenv("FRAUD_THRESHOLD", setting)

    with pytest.raises(ValueError, match="FRAUD_THRESHOLD must be a finite number"):
        load_fraud_threshold()
    with patch("app.main.load_model") as load_model:
        with pytest.raises(RuntimeError, match=r"Application startup failed \(configuration\)"), TestClient(app):
            pytest.fail("Startup succeeded with an invalid threshold")
        load_model.assert_not_called()

    assert TestClient(app).get("/health").status_code == 503
