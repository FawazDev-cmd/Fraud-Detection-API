import sys
from inspect import unwrap

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from app.api.schemas import FEATURES


class InputNumericalOverflow(ValueError):
    pass


def _fitted_scaler(model):
    preprocessor = model.named_steps.get("preprocessor") if isinstance(model, Pipeline) else None
    if not isinstance(preprocessor, ColumnTransformer):
        return None
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numeric" and isinstance(transformer, Pipeline) and np.array_equal(columns, FEATURES):
            scaler = transformer.named_steps.get("scaler")
            if type(scaler) is StandardScaler:
                return scaler
    return None


def _predict_probabilities(model, transaction):
    scaler = _fitted_scaler(model)
    if scaler is None:
        with np.errstate(over="ignore"):
            return model.predict_proba(transaction)

    transform_code = unwrap(StandardScaler.transform).__code__
    previous_callback = np.geterrcall()

    def handle_ufunc_error(error, flags):
        if error != "overflow":
            if previous_callback is not None:
                previous_callback(error, flags)
            return

        # NumPy calls this from the overflowing operation, before an estimator exception can obscure it.
        caller = sys._getframe(1)
        if (
            caller.f_code is transform_code
            and caller.f_locals.get("self") is scaler
            and np.isfinite(transaction.to_numpy()).all()
            and scaler.scale_ is not None
            and np.isfinite(scaler.scale_).all()
            and (scaler.scale_ > 0).all()
            and (not scaler.with_mean or np.isfinite(scaler.mean_).all())
        ):
            raise InputNumericalOverflow("Numeric input overflowed model scaling")

    with np.errstate(over="call", call=handle_ufunc_error):
        return model.predict_proba(transaction)


def predict_fraud_probability(model, features):
    classes = np.asarray(getattr(model, "classes_", None))
    if classes.shape != (2,) or classes.dtype.kind not in "iu" or set(classes) != {0, 1}:
        raise ValueError("Model must expose binary integer class labels 0 and 1")

    transaction = pd.DataFrame([features], columns=FEATURES)
    probabilities = np.asarray(_predict_probabilities(model, transaction))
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
