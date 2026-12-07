import warnings
from hashlib import sha256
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
from app.ml import model_loader
from app.ml.model_loader import load_model


APPROVED_SHA256 = "d84b33b209b44b812aea74848971aabd018f70009589b5265be84e5ab9a35998"


@pytest.fixture
def modified_artifact(tmp_path, monkeypatch):
    # Trailing bytes change the digest without preventing joblib from loading the pipeline.
    path = tmp_path / "pipeline.joblib"
    path.write_bytes(model_loader.MODEL_PATH.read_bytes() + b"\x00")
    monkeypatch.setattr(model_loader, "MODEL_PATH", path)
    return path


def test_approved_artifact_loads():
    model = load_model()
    assert list(model.feature_names_in_) == FEATURES
    assert list(model.classes_) == [0, 1]


def test_approved_digest_is_pinned_independently_of_artifact_path(modified_artifact):
    assert getattr(model_loader, "EXPECTED_MODEL_SHA256", None) == APPROVED_SHA256


def test_byte_modified_artifact_prevents_startup(modified_artifact):
    with pytest.raises(RuntimeError, match=r"Application startup failed \(model_load\)"), TestClient(app):
        pytest.fail("Startup accepted a modified model artifact")
    assert TestClient(app).get("/health").status_code == 503


def test_mismatch_refuses_deserialization_without_fallback(modified_artifact):
    with patch(
        "app.ml.model_loader.joblib.load",
        side_effect=AssertionError("Unverified artifact reached deserialization"),
    ) as deserialize:
        with pytest.raises(ValueError, match="integrity verification failed"):
            load_model()
        deserialize.assert_not_called()


def test_deserialization_uses_the_verified_bytes(tmp_path, monkeypatch):
    approved = model_loader.MODEL_PATH.read_bytes()
    path = tmp_path / "pipeline.joblib"
    path.write_bytes(approved)
    monkeypatch.setattr(model_loader, "MODEL_PATH", path)
    deserialize = joblib.load

    def replace_file_then_deserialize(source):
        path.write_bytes(b"File replaced after integrity verification")
        assert hasattr(source, "read"), "Deserialization must use the verified bytes without reopening the path"
        return deserialize(source)

    with patch("app.ml.model_loader.joblib.load", side_effect=replace_file_then_deserialize):
        model = load_model()
    assert list(model.classes_) == [0, 1]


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


def assert_model_startup_fails(error, message=None):
    with pytest.raises(error, match=message):
        load_model()
    with pytest.raises(RuntimeError, match=r"Application startup failed \(model_load\)"), TestClient(app):
        pytest.fail("Startup succeeded with an unusable artifact")
    assert TestClient(app).get("/health").status_code == 503


def use_test_artifact(monkeypatch, path):
    monkeypatch.setattr(model_loader, "MODEL_PATH", path)
    # Approve only fixtures that exercise loader checks after integrity verification.
    if path.is_file():
        monkeypatch.setattr(model_loader, "EXPECTED_MODEL_SHA256", sha256(path.read_bytes()).hexdigest())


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

    use_test_artifact(monkeypatch, path)
    assert_model_startup_fails(error, message)


def test_unfitted_artifact_with_fallback_probabilities_prevents_startup(tmp_path, monkeypatch):
    path = tmp_path / "pipeline.joblib"
    joblib.dump(ColdFallbackEstimator(), path)
    use_test_artifact(monkeypatch, path)

    assert_model_startup_fails(NotFittedError, "ColdFallbackEstimator")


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
        assert_model_startup_fails(ValueError, message)


def test_incompatible_sklearn_version_warning_prevents_startup():
    def load_with_warning(path):
        warnings.warn(InconsistentVersionWarning(
            estimator_name="Pipeline",
            current_sklearn_version=sklearn.__version__,
            original_sklearn_version="0.0",
        ))

    with patch("app.ml.model_loader.joblib.load", side_effect=load_with_warning):
        assert_model_startup_fails(InconsistentVersionWarning)
