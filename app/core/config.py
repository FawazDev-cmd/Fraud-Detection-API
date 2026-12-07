import math
import os

from dotenv import load_dotenv

DEFAULT_FRAUD_THRESHOLD = 0.5


def load_fraud_threshold():
    load_dotenv()
    try:
        threshold = float(os.getenv("FRAUD_THRESHOLD", str(DEFAULT_FRAUD_THRESHOLD)))
    except ValueError as exc:
        raise ValueError("FRAUD_THRESHOLD must be a finite number between 0 and 1") from exc

    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("FRAUD_THRESHOLD must be a finite number between 0 and 1")
    return threshold
