from __future__ import annotations

import copy
import uuid
from pathlib import Path

from src.constants import SUBJECT_LEVEL_WARNING
from src.data.dataset import analyze_dataset
from src.data.split import build_splits

from tests.conftest import write_image


def test_dataset_analysis_reports_quality_issues(tiny_dataset):
    report = analyze_dataset(tiny_dataset)

    assert report["total_images"] == 8
    assert report["class_counts"] == {"Normal": 4, "Parkinson": 4}
    assert len(report["unsupported_files"]) == 1
    assert len(report["corrupted_files"]) == 1
    assert report["subject_level_warning"] == SUBJECT_LEVEL_WARNING
    assert report["validation_scope"] == "IMAGE-LEVEL VALIDATION"


def test_split_generation_preserves_all_records(tiny_dataset):
    report = analyze_dataset(tiny_dataset)
    splits, split_report = build_splits(tiny_dataset, report)

    assert sum(len(rows) for rows in splits.values()) == report["total_images"]
    assert set(splits.keys()) == {"train", "validation", "test"}
    assert split_report["validation_scope"] == "IMAGE-LEVEL VALIDATION"
    assert SUBJECT_LEVEL_WARNING in split_report["warnings"]


def test_subject_level_split_has_no_subject_overlap(base_config):
    dataset = Path("work") / "testdata" / uuid.uuid4().hex / "subject_dataset"
    for subject_index in range(6):
        class_name = "Normal" if subject_index < 3 else "Parkinson"
        shade = 80 if class_name == "Normal" else 160
        write_image(dataset / class_name / f"sub-{subject_index:03d}_a.png", shade=shade)
        write_image(dataset / class_name / f"sub-{subject_index:03d}_b.png", shade=shade + 1)

    config = copy.deepcopy(base_config)
    config["dataset"]["path"] = str(dataset)
    config["dataset"]["subject_id_regex"] = r"sub-(\d+)"
    report = analyze_dataset(config)
    splits, split_report = build_splits(config, report)

    assert split_report["validation_scope"] == "SUBJECT-LEVEL VALIDATION"
    subject_to_split = {}
    for split_name, records in splits.items():
        for record in records:
            previous = subject_to_split.setdefault(record.subject_id, split_name)
            assert previous == split_name
