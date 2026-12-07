import json

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.prepare_dataset import FEATURES, LABEL, sha256_file
from scripts.train_evaluate import evaluate_scores, fit_and_select, run_benchmark, select_threshold


def test_threshold_keeps_score_ties_and_prefers_fewer_alerts_for_equal_recall():
    scores = np.r_[0.99, 0.98, 0.01, np.zeros(197)]
    labels = np.r_[1, 0, 1, np.zeros(197, dtype=int)]
    assert select_threshold(labels, scores) == 0.99

    labels[1] = 1
    assert select_threshold(labels, scores) == 0.98

    scores[:3] = 1.0
    assert select_threshold(labels, scores) is None


def test_threshold_uses_integer_alert_budget_and_supports_no_alerts():
    labels = np.r_[1, np.zeros(98, dtype=int)]
    scores = np.r_[1.0, np.zeros(98)]
    threshold = select_threshold(labels, scores)
    assert threshold is None
    assert evaluate_scores(labels, scores, threshold)["selected"]["alert_count"] == 0


def test_metrics_and_constant_prevalence_baseline():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.5, 0.4, 0.9])
    report = evaluate_scores(labels, scores, 0.9)
    assert report["roc_auc"] == pytest.approx(0.75)
    assert report["average_precision"] == pytest.approx(5 / 6)
    assert report["positive_support"] == 2
    assert report["fraud_prevalence"] == 0.5
    assert report["default_0_5"] == {
        "threshold": 0.5, "tp": 1, "fp": 1, "tn": 1, "fn": 1,
        "precision": 0.5, "recall": 0.5, "f1": 0.5, "alert_count": 2, "alert_rate": 0.5,
    }
    assert report["selected"]["alert_count"] == 1
    baseline = evaluate_scores(labels, np.full(4, 0.1), 0.9)
    assert baseline["roc_auc"] == baseline["average_precision"] == 0.5


def synthetic_partition(start):
    rows = 200
    features = np.zeros((rows, len(FEATURES)))
    features[:, 0] = np.arange(start, start + rows)
    order = np.arange(rows) * 37 % rows
    features[:, 1] = order + start / 1000
    frame = pd.DataFrame(features, columns=FEATURES)
    frame[LABEL] = (order >= 190).astype(int)
    return frame


def test_fitting_and_threshold_use_only_their_respective_partitions():
    train, validation = synthetic_partition(0), synthetic_partition(200)
    pipeline, selection = fit_and_select(train, validation)
    preprocessor = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
    assert preprocessor.named_steps["scaler"].n_samples_seen_ == len(train)
    assert preprocessor.named_steps["scaler"].mean_[0] == 99.5
    assert list(pipeline.feature_names_in_) == list(FEATURES)
    assert pipeline.named_steps["model"].class_weight == "balanced"
    assert selection["validation"]["selected"]["tp"] == selection["maximum_alerts"] == 2
    scores = pipeline.predict_proba(validation.loc[:, list(FEATURES)])[:, 1]
    assert selection["threshold"] == pytest.approx(sorted(scores)[-2])


def test_run_outputs_are_reproducible_and_linked(tmp_path):
    partitions = {name: synthetic_partition(start) for name, start in (
        ("train", 0), ("validation", 200), ("test", 400)
    )}
    # Test rows that match earlier features at different timestamps are excluded only from sensitivity.
    partitions["test"].loc[0, "V1"] = partitions["train"].loc[0, "V1"]
    partitions["test"].loc[1, "V1"] = partitions["validation"].loc[0, "V1"]
    first, second = tmp_path / "first", tmp_path / "second"
    provenance = {"dataset": {"sha256": "synthetic"}}
    run_benchmark(partitions, first, provenance)
    run_benchmark(partitions, second, provenance)
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()

    manifest = json.loads((first / "manifest.json").read_text())
    for name, checksum in manifest["files_sha256"].items():
        assert sha256_file(first / name) == checksum
    report = json.loads((first / "evaluation.json").read_text())
    assert report["test"]["rows"] == 200
    assert report["test_unseen_features"]["rows"] == 198
    assert report["test_unseen_features"]["positive_support"] == 10
    assert report["test"]["prevalence_baseline"]["constant_score"] == 0.05
    assert manifest["validation_selected_threshold"] == report["threshold_selection"]["threshold"]
    assert (first / "precision_recall.csv").read_text().startswith("cohort,threshold,precision,recall\n")
    markdown = (first / "evaluation.md").read_text(encoding="utf-8")
    assert "two-day observation window" in markdown
    assert "upstream PCA fit scope is unknown" in markdown
    assert "Positive-class support is small, with 10 validation fraud cases and 10 test fraud cases" in markdown
    assert "45,686 chronological test rows, including 63 fraud cases" in markdown
    assert "appeared in the original notebook's first training partition" in markdown
    assert "This retrospective benchmark provides internal evaluation" in markdown
    assert "Independent external validation requires fresh data" in markdown
    model = joblib.load(first / "benchmark_pipeline.joblib")
    assert list(model.feature_names_in_) == list(FEATURES)
    with pytest.raises(FileExistsError):
        run_benchmark(partitions, first, provenance)
