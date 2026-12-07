import csv
import json

import pandas as pd
import pytest

from scripts import prepare_dataset as preparation


@pytest.fixture
def source_rows():
    transactions = [
        (4, 0, 9), (2, 1, 7), (7, 0, 3), (0, 0, 9), (2, 0, 7), (5, 1, 4),
        (3, 1, 2), (1, 1, 5), (4, 0, 6), (2, 1, 7), (8, 0, 10), (6, 1, 1),
    ]
    return [[time, marker, *([0] * 28), label] for time, label, marker in transactions]


def write_source(path, rows, header=(*preparation.FEATURES, preparation.LABEL)):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_checksum_rejected_before_parsing(tmp_path):
    source = tmp_path / "creditcard.csv"
    source.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        preparation.read_dataset(source, "0" * 64, {0: 1, 1: 1})


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        (1, "not-a-number", "numeric rows"),
        (1, "", "missing values"),
        (0, "inf", "infinite values"),
        (-1, 0.5, "labels must be 0 or 1"),
        (-1, 1, "Class counts do not match"),
    ],
)
def test_rejects_invalid_values(tmp_path, source_rows, column, value, message):
    source_rows[0][column] = value
    source = write_source(tmp_path / "creditcard.csv", source_rows)
    with pytest.raises(ValueError, match=message):
        preparation.read_dataset(source, preparation.sha256_file(source), {0: 6, 1: 6})


def test_rejects_missing_column_and_wrong_row_count(tmp_path, source_rows):
    source = tmp_path / "creditcard.csv"
    write_source(source, source_rows, header=preparation.FEATURES)
    with pytest.raises(ValueError, match="exactly once"):
        preparation.read_dataset(source, preparation.sha256_file(source), {0: 6, 1: 6})

    write_source(source, source_rows[:-1])
    with pytest.raises(ValueError, match="Expected 12 rows, got 11"):
        preparation.read_dataset(source, preparation.sha256_file(source), {0: 6, 1: 6})


def test_rejects_extra_field_even_if_empty(tmp_path, source_rows):
    source_rows[0].append("")
    source = write_source(tmp_path / "creditcard.csv", source_rows)
    with pytest.raises(ValueError, match="data row 1 must have 31 fields"):
        preparation.read_dataset(source, preparation.sha256_file(source), {0: 6, 1: 6})


def test_rejects_unusable_partitions():
    single_timestamp = pd.DataFrame({"Time": [0] * 6, "Class": [0, 1] * 3})
    with pytest.raises(ValueError, match="empty partition"):
        preparation.chronological_split(single_timestamp, 34, 33)

    single_class_train = pd.DataFrame({"Time": range(6), "Class": [0, 0, 0, 1, 0, 1]})
    with pytest.raises(ValueError, match="train partition must contain both classes"):
        preparation.chronological_split(single_class_train, 34, 33)
    with pytest.raises(ValueError, match="must each be positive"):
        preparation.chronological_split(single_class_train, 75, 25)


def test_ties_disjointness_duplicates_and_reproducibility(tmp_path, source_rows, monkeypatch):
    source = write_source(tmp_path / "creditcard.csv", source_rows)
    checksum = preparation.sha256_file(source)
    monkeypatch.setattr(preparation, "SOURCE_SHA256", checksum)
    monkeypatch.setattr(preparation, "SOURCE_CLASS_COUNTS", {0: 6, 1: 6})

    output = tmp_path / "split"
    rerun = tmp_path / "rerun"
    preparation.prepare_dataset(source, output, 34, 25)
    preparation.prepare_dataset(source, rerun, 34, 25)
    for file in output.iterdir():
        assert file.read_bytes() == (rerun / file.name).read_bytes()
    with pytest.raises(FileExistsError):
        preparation.prepare_dataset(source, output, 34, 25)

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["sha256"] == checksum
    assert manifest["split"]["nominal_cut_positions"] == [4, 7]
    expected_membership = {"train": [3, 7, 1, 4, 9], "validation": [6, 0, 8], "test": [5, 11, 2, 10]}
    all_ids = []
    for name, expected in expected_membership.items():
        partition = manifest["partitions"][name]
        member_file = output / partition["membership_file"]
        assert preparation.sha256_file(member_file) == partition["membership_sha256"]
        ids = pd.read_csv(member_file)["row_id"].tolist()
        assert ids == expected
        fraud = sum(source_rows[index][-1] for index in ids)
        assert partition["class_counts"] == {"0": len(ids) - fraud, "1": fraud}
        all_ids.extend(ids)
    assert sorted(all_ids) == list(range(len(source_rows)))
    assert manifest["partitions"]["train"]["time_max"] < manifest["partitions"]["validation"]["time_min"]
    assert manifest["partitions"]["validation"]["time_max"] < manifest["partitions"]["test"]["time_min"]
    assert manifest["duplicate_checks"]["all_features"]["conflicting_label_groups"] == 1
    assert manifest["duplicate_checks"]["all_features"]["cross_partition_groups"] == 0
    assert manifest["duplicate_checks"]["excluding_time"]["cross_partition_groups"] == 1
