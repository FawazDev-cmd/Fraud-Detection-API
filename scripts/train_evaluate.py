"""Train and evaluate the frozen chronological fraud benchmark offline."""

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.prepare_dataset import FEATURES, LABEL, SOURCE_CLASS_COUNTS, SOURCE_SHA256, read_dataset, sha256_file


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = 0.5
ALERT_CAP_PERCENT = 1
FROZEN_MEMBERSHIP = {
    "train": (170_888, 360, "fff4dfb03746ce03ee0b36a53467eb06d25932c74c834742710e0d50c700c57b"),
    "validation": (56_957, 57, "fc67b68b0a0f96a52e168fc0504b7cc6e32a9f5df962f4297053cbe86dc9d27c"),
    "test": (56_962, 75, "801e796f424769a12ee48fc094d588c6544f53f43acbfd29ac28a2d7d7171289"),
}


def load_frozen_split(frame, directory, dataset_sha256):
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["dataset"]["sha256"] != dataset_sha256:
        raise ValueError("Phase 1 manifest refers to a different dataset")

    partitions = {}
    membership = {}
    for name, (rows, fraud, expected_hash) in FROZEN_MEMBERSHIP.items():
        filename = f"{name}.csv"
        member_bytes = (directory / filename).read_bytes()
        digest = hashlib.sha256(member_bytes).hexdigest()
        if digest != expected_hash or digest != manifest["partitions"][name]["membership_sha256"]:
            raise ValueError(f"{name} membership differs from the approved split")
        row_ids = pd.read_csv(io.BytesIO(member_bytes), dtype={"row_id": "int64"})["row_id"]
        partition = frame.loc[row_ids]
        if len(partition) != rows or partition[LABEL].sum() != fraud:
            raise ValueError(f"{name} row and fraud counts differ from the approved split")
        partitions[name] = partition
        membership[name] = {"file": filename, "sha256": digest, "rows": rows, "fraud": fraud}

    return partitions, {
        "phase1_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "membership": membership,
    }


def select_threshold(labels, scores):
    """Maximize true positives within capacity, then prefer fewer alerts."""
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    # Candidate cutoffs must include the entire group of tied scores.
    tied_group_ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
    alert_budget = len(scores) * ALERT_CAP_PERCENT // 100
    feasible = tied_group_ends[tied_group_ends < alert_budget]
    true_positives = np.cumsum(labels[order])[feasible]
    if not np.any(true_positives):
        return None  # Explicit zero-alert policy when no feasible cutoff catches fraud.
    best = feasible[true_positives.argmax()]
    return float(sorted_scores[best])


def operating_metrics(labels, scores, threshold):
    flagged = np.zeros(len(scores), dtype=bool) if threshold is None else scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(labels, flagged, labels=[0, 1]).ravel())
    alerts = tp + fp
    return {
        "threshold": threshold,
        "precision": tp / alerts if alerts else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "alert_count": alerts,
        "alert_rate": alerts / len(labels),
    }


def evaluate_scores(labels, scores, selected_threshold):
    return {
        "rows": len(labels),
        "positive_support": int(labels.sum()),
        "fraud_prevalence": float(labels.mean()),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "selected": operating_metrics(labels, scores, selected_threshold),
        "default_0_5": operating_metrics(labels, scores, DEFAULT_THRESHOLD),
    }


def fit_and_select(train, validation):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    pipeline = Pipeline([
        ("preprocessor", ColumnTransformer([("numeric", numeric, list(FEATURES))])),
        ("model", LogisticRegression(class_weight="balanced", solver="lbfgs", random_state=42)),
    ])
    with threadpool_limits(limits=1):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(train.loc[:, list(FEATURES)], train[LABEL])
        scores = pipeline.predict_proba(validation.loc[:, list(FEATURES)])[:, 1]
    labels = validation[LABEL].to_numpy()
    threshold = select_threshold(labels, scores)
    return pipeline, {
        "threshold": threshold,
        "alert_rate_ceiling": ALERT_CAP_PERCENT / 100,
        "maximum_alerts": len(labels) * ALERT_CAP_PERCENT // 100,
        "policy": (
            "Illustrative review capacity. Score >= threshold. Consider distinct validation scores, "
            "keeping ties together, plus a zero-alert policy. Maximize true positives within budget, "
            "then minimize alerts, then use the highest candidate cutoff. Null means zero alerts."
        ),
        "validation": evaluate_scores(labels, scores, threshold),
    }


def evaluate_test(pipeline, train, validation, test, threshold):
    columns = list(FEATURES[1:])
    earlier = pd.concat([train[columns], validation[columns]]).drop_duplicates()
    unseen = ~pd.MultiIndex.from_frame(test[columns]).isin(pd.MultiIndex.from_frame(earlier))
    with threadpool_limits(limits=1):
        scores = pipeline.predict_proba(test.loc[:, list(FEATURES)])[:, 1]
    labels = test[LABEL].to_numpy()
    cohorts = {
        "test": (labels, scores),
        "test_unseen_features": (labels[unseen], scores[unseen]),
    }
    train_prevalence = float(train[LABEL].mean())
    results = {}
    for name, (cohort_labels, cohort_scores) in cohorts.items():
        metrics = evaluate_scores(cohort_labels, cohort_scores, threshold)
        metrics["prevalence_baseline"] = {
            "constant_score": train_prevalence,
            **evaluate_scores(cohort_labels, np.full(len(cohort_labels), train_prevalence), threshold),
        }
        results[name] = metrics
    return results, cohorts


def model_parameters(pipeline):
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric = preprocessor.named_transformers_["numeric"].named_steps
    return {
        "feature_order": list(FEATURES),
        "column_transformer": {
            key: value for key, value in preprocessor.get_params(deep=False).items()
            if key != "transformers"
        },
        "simple_imputer": {**numeric["imputer"].get_params(deep=False), "missing_values": "NaN"},
        "standard_scaler": numeric["scaler"].get_params(deep=False),
        "logistic_regression": pipeline.named_steps["model"].get_params(deep=False),
        "iterations": pipeline.named_steps["model"].n_iter_.tolist(),
        "numeric_threads": 1,
    }


def write_curves(path, cohorts):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "threshold", "precision", "recall"])
        for name, (labels, scores) in cohorts.items():
            precision, recall, thresholds = precision_recall_curve(labels, scores)
            writer.writerows(
                (name, threshold, p, r)
                for threshold, p, r in zip([*thresholds, ""], precision, recall, strict=True)
            )


def markdown_report(report):
    selection = report["threshold_selection"]
    threshold = selection["threshold"]
    cutoff = repr(threshold) if threshold is not None else "zero alerts"
    cohorts = {"Validation": selection["validation"]}
    for label, key in [("Test", "test"), ("Test, unseen features", "test_unseen_features")]:
        cohorts[label] = report[key]
        cohorts[f"{label}, constant baseline"] = report[key]["prevalence_baseline"]
    rows = [
        "# Chronological logistic regression benchmark", "",
        f"Selected validation cutoff **{cutoff}** with a budget of **{selection['maximum_alerts']}** alerts.",
        "The 1% validation cap is an illustrative review-capacity assumption.", "",
        "| Cohort | Rows | Fraud | Prevalence | ROC-AUC | Average precision |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in cohorts.items():
        rows.append(
            f"| {name} | {metrics['rows']:,} | {metrics['positive_support']} | "
            f"{metrics['fraud_prevalence']:.3%} | {metrics['roc_auc']:.6f} | "
            f"{metrics['average_precision']:.6f} |"
        )
    rows.extend([
        "", "| Cohort | Cutoff | Precision | Recall | F1 | TP | FP | TN | FN | Alerts | Alert rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, metrics in cohorts.items():
        for label, key in [("Selected", "selected"), ("0.5", "default_0_5")]:
            m = metrics[key]
            rows.append(
                f"| {name} | {label} | {m['precision']:.3%} | {m['recall']:.3%} | {m['f1']:.6f} | "
                f"{m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} | {m['alert_count']} | {m['alert_rate']:.3%} |"
            )
    val_support = selection["validation"]["positive_support"]
    test_support = report["test"]["positive_support"]
    baseline = report["test"]["prevalence_baseline"]["constant_score"]
    rows.extend([
        "", "[Precision–recall curve coordinates](precision_recall.csv) include the full test and unseen-feature test cohorts.",
        f"The constant baseline assigns every row the training fraud prevalence ({baseline:.6%}).",
        "The sensitivity cohort excludes test feature combinations observed in train or validation.",
        "", "## Limitations", "",
        "The dataset covers a two-day observation window. The upstream PCA fit scope is unknown.",
        f"Positive-class support is small, with {val_support} validation fraud cases and {test_support} test fraud cases. "
        f"One case changes recall by {100 / val_support:.2f} percentage points on validation and "
        f"{100 / test_support:.2f} percentage points on test.",
        "For the approved dataset, 45,686 chronological test rows, including 63 fraud cases, appeared in the "
        "original notebook's first training partition. Its published metrics describe a separate model fit "
        "and stratified random test split.",
        "This retrospective benchmark provides internal evaluation. Independent external validation requires fresh data.",
        "",
    ])
    return "\n".join(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def code_and_environment():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    return {
        "git_head": git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(git("status", "--porcelain")),
        "file_sha256": {
            name: sha256_file(ROOT / name)
            for name in ("scripts/prepare_dataset.py", "scripts/train_evaluate.py", "pyproject.toml", "uv.lock")
        },
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            **{package: version(package) for package in (
                "numpy", "pandas", "scikit-learn", "scipy", "joblib", "threadpoolctl"
            )},
        },
    }


def run_benchmark(partitions, output, provenance):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use a new run directory.")

    train, validation, test = (partitions[name] for name in ("train", "validation", "test"))
    pipeline, frozen_selection = fit_and_select(train, validation)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "benchmark"
        staged.mkdir()
        model_path = staged / "benchmark_pipeline.joblib"
        joblib.dump(pipeline, model_path, compress=0, protocol=5)
        write_json(staged / "threshold_selection.json", frozen_selection)
        results, cohorts = evaluate_test(pipeline, train, validation, test, frozen_selection["threshold"])
        report = {"threshold_selection": frozen_selection, **results}
        write_json(staged / "evaluation.json", report)
        (staged / "evaluation.md").write_text(markdown_report(report), encoding="utf-8", newline="\n")
        write_curves(staged / "precision_recall.csv", cohorts)
        manifest = {
            "schema_version": 1,
            **provenance,
            "model_parameters": model_parameters(pipeline),
            "validation_selected_threshold": frozen_selection["threshold"],
            "files_sha256": {path.name: sha256_file(path) for path in sorted(staged.iterdir())},
        }
        write_json(staged / "manifest.json", manifest)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/creditcard.csv"))
    parser.add_argument("--split", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("data/benchmark"))
    args = parser.parse_args()
    try:
        frame, checksum = read_dataset(args.input, SOURCE_SHA256, SOURCE_CLASS_COUNTS)
        partitions, split = load_frozen_split(frame, args.split, checksum)
        run_benchmark(partitions, args.output, {
            "dataset": {"file": args.input.name, "sha256": checksum, "rows": len(frame)},
            "split": split,
            "code": code_and_environment(),
        })
    except (OSError, ValueError, KeyError, ConvergenceWarning, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")
    print(f"Wrote the offline benchmark to {args.output}")


if __name__ == "__main__":
    main()
