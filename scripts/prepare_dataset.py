"""Validate the recovered CSV and record chronological split membership."""

import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


FEATURES = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
LABEL = "Class"
SOURCE_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
SOURCE_CLASS_COUNTS = {0: 284_315, 1: 492}
PARTITIONS = ("train", "validation", "test")


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_csv_layout(source):
    text = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
    try:
        rows = csv.reader(text, strict=True)
        header = next(rows, [])
        expected_columns = {*FEATURES, LABEL}
        if len(header) != len(expected_columns) or set(header) != expected_columns:
            raise ValueError("CSV must contain Time, V1–V28, Amount and Class exactly once")
        for row_number, row in enumerate(rows, start=1):
            if len(row) != len(expected_columns):
                raise ValueError(f"CSV data row {row_number} must have {len(expected_columns)} fields")
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV: {exc}") from exc
    finally:
        text.detach()


def read_dataset(path, expected_sha256, expected_class_counts):
    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != expected_sha256:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {checksum}")

        source.seek(0)
        validate_csv_layout(source)
        source.seek(0)
        try:
            frame = pd.read_csv(source, dtype="float64", float_precision="round_trip")
        except ValueError as exc:
            raise ValueError(f"CSV must contain well-formed numeric rows: {exc}") from exc

    expected_rows = sum(expected_class_counts.values())
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(frame)}")
    if frame.isna().any().any():
        raise ValueError("CSV contains missing values")
    if frame.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError("CSV contains infinite values")
    if not frame[LABEL].isin([0, 1]).all():
        raise ValueError("Class labels must be 0 or 1")
    if frame[LABEL].value_counts().to_dict() != expected_class_counts:
        raise ValueError("Class counts do not match the expected dataset")

    frame[LABEL] = frame[LABEL].astype("int8")
    return frame, checksum


def chronological_split(frame, train_percent, validation_percent):
    if min(train_percent, validation_percent, 100 - train_percent - validation_percent) <= 0:
        raise ValueError("Train, validation and test percentages must each be positive")

    # A stable sort preserves the zero-based source row order within each timestamp.
    ordered = frame.sort_values("Time", kind="stable")
    times = ordered["Time"].to_numpy()
    cumulative_percentages = (train_percent, train_percent + validation_percent)
    nominal = [len(frame) * percent // 100 for percent in cumulative_percentages]
    if not 0 < nominal[0] < nominal[1] < len(frame):
        raise ValueError("Nominal cut positions must leave rows in every partition")

    # If a cut falls inside a timestamp, keep that entire timestamp in the earlier partition.
    train_end, validation_end = (
        int(times.searchsorted(times[cut - 1], side="right")) for cut in nominal
    )
    if not 0 < train_end < validation_end < len(frame):
        raise ValueError("Keeping timestamp ties together leaves an empty partition")

    boundaries = (0, train_end, validation_end, len(frame))
    splits = {
        name: ordered.iloc[start:stop]
        for name, start, stop in zip(PARTITIONS, boundaries[:-1], boundaries[1:], strict=True)
    }
    row_ids = pd.concat(splits.values()).index
    if not row_ids.is_unique or not row_ids.sort_values().equals(frame.index):
        raise ValueError("Source rows must appear exactly once across the splits")
    for name, split in splits.items():
        if split[LABEL].nunique() != 2:
            raise ValueError(f"The {name} partition must contain both classes")

    return splits, nominal, boundaries


def duplicate_summary(frame, columns):
    repeated = frame.loc[frame.duplicated(subset=columns, keep=False)]
    groups = repeated.groupby(columns, sort=False).agg(
        rows=(LABEL, "size"),
        distinct_labels=(LABEL, "nunique"),
        partitions=("partition", "nunique"),
    )
    cross_partition = groups["partitions"] > 1
    return {
        "duplicate_groups": len(groups),
        "rows_in_duplicate_groups": len(repeated),
        "conflicting_label_groups": int((groups["distinct_labels"] > 1).sum()),
        "cross_partition_groups": int(cross_partition.sum()),
        "rows_in_cross_partition_groups": int(groups.loc[cross_partition, "rows"].sum()),
    }


def prepare_dataset(source, output, train_percent, validation_percent):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Use a new directory for each run.")

    frame, checksum = read_dataset(source, SOURCE_SHA256, SOURCE_CLASS_COUNTS)
    splits, nominal, boundaries = chronological_split(frame, train_percent, validation_percent)
    combined = pd.concat([split.assign(partition=name) for name, split in splits.items()])
    percentages = (train_percent, validation_percent, 100 - train_percent - validation_percent)
    manifest = {
        "schema_version": 1,
        "dataset": {
            "filename": source.name,
            "sha256": checksum,
            "rows": len(frame),
            "column_order": frame.columns.tolist(),
            "class_counts": SOURCE_CLASS_COUNTS,
            "label_mapping": {"0": "legitimate", "1": "fraud"},
        },
        "split": {
            "method": "chronological, ordered by Time then zero-based source row position",
            "timestamp_ties": "assign a tied boundary timestamp in full to the earlier partition",
            "requested_percentages": dict(zip(PARTITIONS, percentages, strict=True)),
            "nominal_cut_positions": nominal,
            "row_id_definition": "zero-based CSV data row position, excluding the header",
            "disjoint_and_complete": True,
        },
        "duplicate_checks": {
            "all_features": duplicate_summary(combined, list(FEATURES)),
            "excluding_time": duplicate_summary(combined, list(FEATURES[1:])),
        },
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": version("numpy"),
            "script_sha256": sha256_file(Path(__file__)),
        },
        "partitions": {},
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "split"
        staged.mkdir()
        for position, (name, split) in enumerate(splits.items()):
            member_file = staged / f"{name}.csv"
            split.index.to_series(name="row_id").to_csv(
                member_file, index=False, lineterminator="\n"
            )
            manifest["partitions"][name] = {
                "rows": len(split),
                "class_counts": {
                    label: int(count) for label, count in split[LABEL].value_counts().items()
                },
                "fraud_rate": float(split[LABEL].mean()),
                "time_min": float(split["Time"].iloc[0]),
                "time_max": float(split["Time"].iloc[-1]),
                "sorted_start_inclusive": boundaries[position],
                "sorted_stop_exclusive": boundaries[position + 1],
                "membership_file": member_file.name,
                "membership_sha256": sha256_file(member_file),
            }
        with (staged / "manifest.json").open("w", encoding="utf-8", newline="\n") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
            file.write("\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/creditcard.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--train-percent", type=int, required=True)
    parser.add_argument("--validation-percent", type=int, required=True)
    args = parser.parse_args()
    try:
        prepare_dataset(args.input, args.output, args.train_percent, args.validation_percent)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")
    print(f"Wrote split membership and manifest to {args.output}")


if __name__ == "__main__":
    main()
