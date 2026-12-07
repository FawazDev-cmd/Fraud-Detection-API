import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from app.api.schemas import FEATURES


def predict_fraud_probability(model, features):
    classes = np.asarray(getattr(model, "classes_", None))
    if classes.shape != (2,) or classes.dtype.kind not in "iu" or set(classes) != {0, 1}:
        raise ValueError("Model must expose binary integer class labels 0 and 1")

    transaction = pd.DataFrame([features], columns=FEATURES)
    probabilities = np.asarray(model.predict_proba(transaction))
    if (
        probabilities.shape != (1, 2)
        or probabilities.dtype.kind not in "fiu"
        or not np.isfinite(probabilities).all()
        or not ((0 <= probabilities) & (probabilities <= 1)).all()
        or not np.isclose(probabilities.sum(), 1.0, rtol=0.0, atol=1e-6)
    ):
        raise ValueError("Model returned an invalid probability output")

    fraud_column = np.flatnonzero(classes == 1).item()
    return float(probabilities[0, fraud_column])


def validate_model_contract(model):
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Model must expose a callable predict_proba method")
    check_is_fitted(model)
    if not np.array_equal(getattr(model, "feature_names_in_", None), FEATURES):
        raise ValueError("Model must be fitted with the expected feature names in order")

    predict_fraud_probability(model, [0.0] * len(FEATURES))
