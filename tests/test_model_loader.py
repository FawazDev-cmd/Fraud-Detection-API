import warnings
from unittest.mock import patch

import joblib
import pytest
import sklearn
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator
from sklearn.exceptions import InconsistentVersionWarning, NotFittedError
from sklearn.linear_model import LogisticRegression

from app.api.schemas import FEATURES
from app.main import app


class ColdFallbackEstimator(BaseEstimator):
    feature_names_in_ = FEATURES
    classes_ = [0, 1]

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "fitted_")

    def predict_proba(self, X):
        return [[0.2, 0.8]]


@pytest.mark.parametrize(("case", "error", "message"), [
    ("missing", FileNotFoundError, "Model not found"),
    ("corrupt", EOFError, None),
    ("wrong-type", ValueError, "callable predict_proba"),
    ("unfitted", NotFittedError, "is not fitted yet"),
])
def test_unusable_artifact_prevents_startup(tmp_path, monkeypatch, case, error, message):
    path = tmp_path / "pipeline.joblib"
    if case == "corrupt":
        path.write_bytes(b"")
    elif case == "wrong-type":
        joblib.dump({"model": "not callable"}, path)
    elif case == "unfitted":
        joblib.dump(LogisticRegression(), path)

    monkeypatch.setattr("app.ml.model_loader.MODEL_PATH", path)
    with pytest.raises(error, match=message), TestClient(app):
        pytest.fail("Startup succeeded with an unusable artifact")
    assert TestClient(app).get("/health").status_code == 503


def test_unfitted_artifact_with_fallback_probabilities_prevents_startup(tmp_path, monkeypatch):
    path = tmp_path / "pipeline.joblib"
    joblib.dump(ColdFallbackEstimator(), path)
    monkeypatch.setattr("app.ml.model_loader.MODEL_PATH", path)

    with pytest.raises(NotFittedError, match="ColdFallbackEstimator"), TestClient(app):
        pytest.fail("Startup succeeded with an unfitted estimator returning fallback probabilities")
    assert TestClient(app).get("/health").status_code == 503


@pytest.mark.parametrize(("overrides", "message"), [
    ({"feature_names_in_": list(reversed(FEATURES))}, "expected feature names in order"),
    ({"feature_names_in_": [*FEATURES[:-1], "Other"]}, "expected feature names in order"),
    ({"classes_": None}, "binary integer class labels"),
    ({"classes_": [0]}, "binary integer class labels"),
    ({"classes_": [0, 2]}, "binary integer class labels"),
    ({"classes_": [1, 1]}, "binary integer class labels"),
    ({"predict_proba": lambda X: [[0.7, 0.4]]}, "invalid probability output"),
])
def test_incompatible_contract_prevents_startup(monkeypatch, fitted_estimator, overrides, message):
    for attribute, value in overrides.items():
        monkeypatch.setattr(fitted_estimator, attribute, value)

    with patch("app.ml.model_loader.joblib.load", return_value=fitted_estimator):
        with pytest.raises(ValueError, match=message), TestClient(app):
            pytest.fail("Startup succeeded with an incompatible model contract")
    assert TestClient(app).get("/health").status_code == 503


def test_incompatible_sklearn_version_warning_prevents_startup():
    def load_with_warning(path):
        warnings.warn(InconsistentVersionWarning(
            estimator_name="Pipeline",
            current_sklearn_version=sklearn.__version__,
            original_sklearn_version="0.0",
        ))

    with patch("app.ml.model_loader.joblib.load", side_effect=load_with_warning):
        with pytest.raises(InconsistentVersionWarning), TestClient(app):
            pytest.fail("Startup succeeded after a model version warning")
    assert TestClient(app).get("/health").status_code == 503
