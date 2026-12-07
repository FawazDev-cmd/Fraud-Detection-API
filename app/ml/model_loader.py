import warnings
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning

from app.ml.model_contract import validate_model_contract

MODEL_PATH= (
    Path(__file__).resolve().parents[2] / "artifacts" / "fraud_pipeline.joblib"
)

def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(MODEL_PATH)
        validate_model_contract(model)
    return model
