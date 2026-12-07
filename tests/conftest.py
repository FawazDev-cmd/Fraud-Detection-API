import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from app.api.schemas import FEATURES


@pytest.fixture(autouse=True)
def isolate_serving_environment(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("FRAUD_THRESHOLD", "0.5")


@pytest.fixture
def fitted_estimator():
    features = pd.DataFrame([[0.0] * len(FEATURES), [1.0] * len(FEATURES)], columns=FEATURES)
    return DecisionTreeClassifier(random_state=0).fit(features, [0, 1])
