"""Reproducible image-level and subject-level dataset splitting."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

from src.constants import SUBJECT_LEVEL_WARNING
from src.data.dataset import ImageRecord, analyze_dataset, hamming_distance
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)
T = TypeVar("T")


def _ratio_tuple(config: dict[str, Any]) -> tuple[float, float, float]:
    split_config = config["split"]
    train = float(split_config.get("train", 0.70))
    validation = float(split_config.get("validation", 0.15))
    test = float(split_config.get("test", 0.15))
    total = train + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")
    return train, validation, test


def _split_counts(n_items: int, train_ratio: float, validation_ratio: float) -> tuple[int, int, int]:
    if n_items == 0:
        return 0, 0, 0
    train_count = int(round(n_items * train_ratio))
    validation_count = int(round(n_items * validation_ratio))
    if train_count + validation_count > n_items:
        validation_count = max(0, n_items - train_count)
    test_count = n_items - train_count - validation_count
    if n_items >= 3:
        counts = [train_count, validation_count, test_count]
        for idx, count in enumerate(counts):
            if count == 0:
                largest = max(range(3), key=lambda index: counts[index])
                if counts[largest] > 1:
                    counts[largest] -= 1
                    counts[idx] += 1
        train_count, validation_count, test_count = counts
    return train_count, validation_count, test_count


def stratified_split(
    items: Sequence[T],
    label_fn: Callable[[T], int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[T]]:
    """Split items by label while preserving distribution where practical."""
    train_ratio, validation_ratio, _ = ratios
    randomizer = random.Random(seed)
    by_label: dict[int, list[T]] = defaultdict(list)
    for item in items:
        by_label[label_fn(item)].append(item)

    splits: dict[str, list[T]] = {"train": [], "validation": [], "test": []}
    for label, label_items in by_label.items():
        shuffled = list(label_items)
        randomizer.shuffle(shuffled)
        train_count, validation_count, _ = _split_counts(
            len(shuffled), train_ratio, validation_ratio
        )
        splits["train"].extend(shuffled[:train_count])
        splits["validation"].extend(shuffled[train_count : train_count + validation_count])
        splits["test"].extend(shuffled[train_count + validation_count :])
        LOGGER.debug("Split label %s into %s/%s/%s", label, train_count, validation_count, len(splits["test"]))

    for split_items in splits.values():
        randomizer.shuffle(split_items)
    return splits


def _records_from_report(report: dict[str, Any]) -> list[ImageRecord]:
    return [ImageRecord(**record) for record in report.get("records", [])]


def _subject_groups(records: Iterable[ImageRecord]) -> list[dict[str, Any]]:
    grouped: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        if record.subject_id is None:
            continue
        grouped[record.subject_id].append(record)

    groups = []
    for subject_id, subject_records in grouped.items():
        labels = Counter(record.label for record in subject_records)
        groups.append(
            {
                "subject_id": subject_id,
                "records": subject_records,
                "label": labels.most_common(1)[0][0],
                "label_conflict": len(labels) > 1,
            }
        )
    return groups


def build_splits(config: dict[str, Any], report: dict[str, Any] | None = None) -> tuple[dict[str, list[ImageRecord]], dict[str, Any]]:
    """Build reproducible splits and return records plus a split report."""
    dataset_report = report if report is not None else analyze_dataset(config)
    records = _records_from_report(dataset_report)
    ratios = _ratio_tuple(config)
    seed = int(config["split"].get("random_seed", 42))
    requested_subject_level = str(config["split"].get("subject_level", "auto")).lower()
    subject_level_available = bool(dataset_report.get("subject_level_available"))
    use_subject_level = subject_level_available and requested_subject_level in {"auto", "true", "yes", "1"}

    warnings: list[str] = []
    if not use_subject_level:
        warnings.append(SUBJECT_LEVEL_WARNING)

    if use_subject_level:
        groups = _subject_groups(records)
        group_splits = stratified_split(groups, lambda item: int(item["label"]), ratios, seed)
        splits = {
            name: [record for group in groups_for_split for record in group["records"]]
            for name, groups_for_split in group_splits.items()
        }
        if any(group["label_conflict"] for group in groups):
            warnings.append("Some subject groups contain records from multiple labels.")
        validation_scope = "SUBJECT-LEVEL VALIDATION"
    else:
        splits = stratified_split(records, lambda item: item.label, ratios, seed)
        validation_scope = "IMAGE-LEVEL VALIDATION"

    leakage = detect_split_leakage(splits, int(config["dataset"].get("near_duplicate_hamming_threshold", 6)))
    split_report = {
        "validation_scope": validation_scope,
        "warnings": warnings,
        "split_counts": {name: len(items) for name, items in splits.items()},
        "class_counts": {
            name: dict(Counter(record.class_name for record in items))
            for name, items in splits.items()
        },
        "leakage_checks": leakage,
    }
    return splits, split_report


def detect_split_leakage(splits: dict[str, list[ImageRecord]], near_duplicate_threshold: int = 6) -> dict[str, Any]:
    """Check for duplicate or subject overlap across splits."""
    subject_to_splits: dict[str, set[str]] = defaultdict(set)
    md5_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_items: list[tuple[str, ImageRecord]] = []

    for split_name, records in splits.items():
        for record in records:
            if record.subject_id:
                subject_to_splits[record.subject_id].add(split_name)
            md5_to_splits[record.md5].add(split_name)
            hash_items.append((split_name, record))

    subject_overlap = {
        subject: sorted(names)
        for subject, names in subject_to_splits.items()
        if len(names) > 1
    }
    exact_duplicate_overlap = {
        md5: sorted(names)
        for md5, names in md5_to_splits.items()
        if len(names) > 1
    }

    near_duplicate_overlap: list[dict[str, Any]] = []
    for index, (left_split, left) in enumerate(hash_items):
        for right_split, right in hash_items[index + 1 :]:
            if left_split == right_split:
                continue
            if left.md5 == right.md5:
                continue
            distance = hamming_distance(left.average_hash, right.average_hash)
            if distance <= near_duplicate_threshold:
                near_duplicate_overlap.append(
                    {
                        "left": left.path,
                        "right": right.path,
                        "left_split": left_split,
                        "right_split": right_split,
                        "hamming_distance": distance,
                    }
                )
                if len(near_duplicate_overlap) >= 100:
                    break
        if len(near_duplicate_overlap) >= 100:
            break

    return {
        "subject_overlap": subject_overlap,
        "exact_duplicate_overlap": exact_duplicate_overlap,
        "near_duplicate_overlap": near_duplicate_overlap,
    }


def save_splits(
    splits: dict[str, list[ImageRecord]],
    split_report: dict[str, Any],
    output_dir: str | Path = "data/splits",
) -> dict[str, Path]:
    """Save split manifests and report."""
    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for split_name, records in splits.items():
        output_path = directory / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "path",
                    "class_name",
                    "label",
                    "subject_id",
                    "width",
                    "height",
                    "md5",
                    "average_hash",
                    "split",
                ],
            )
            writer.writeheader()
            for record in records:
                writer.writerow(
                    {
                        "path": record.path,
                        "class_name": record.class_name,
                        "label": record.label,
                        "subject_id": record.subject_id or "",
                        "width": record.width,
                        "height": record.height,
                        "md5": record.md5,
                        "average_hash": record.average_hash,
                        "split": split_name,
                    }
                )
        outputs[split_name] = output_path

    report_path = directory / "split_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(split_report, handle, indent=2)
    outputs["report"] = report_path
    return outputs


def load_split_csv(path: str | Path) -> list[dict[str, str]]:
    """Load a split manifest without requiring pandas."""
    split_path = resolve_path(path)
    with split_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/validation/test splits.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default="data/splits")
    args = parser.parse_args()

    config = load_config(args.config)
    report = analyze_dataset(config)
    splits, split_report = build_splits(config, report)
    outputs = save_splits(splits, split_report, args.output_dir)
    print(json.dumps(split_report, indent=2))
    print("Saved split files:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
