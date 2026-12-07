import warnings
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
from sklearn.exceptions import InconsistentVersionWarning

from app.ml.model_contract import validate_model_contract

MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "artifacts" / "fraud_pipeline.joblib"
)
EXPECTED_MODEL_SHA256 = "d84b33b209b44b812aea74848971aabd018f70009589b5265be84e5ab9a35998"

def load_model():
    try:
        artifact = MODEL_PATH.read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError("Model not found") from None

    if sha256(artifact).hexdigest() != EXPECTED_MODEL_SHA256:
        raise ValueError("Model artifact integrity verification failed")

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        # Load the exact verified snapshot, even if the file at MODEL_PATH changes afterward.
        model = joblib.load(BytesIO(artifact))
        validate_model_contract(model)
    return model
