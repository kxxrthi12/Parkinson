"""Dataset discovery and data-quality analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.constants import (
    CLASS_TO_INDEX,
    SUBJECT_LEVEL_WARNING,
    SUPPORTED_EXTENSIONS,
)
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class ImageRecord:
    """A validated image in the dataset."""

    path: str
    class_name: str
    label: int
    extension: str
    width: int
    height: int
    md5: str
    average_hash: str
    subject_id: str | None = None


def file_md5(path: Path) -> str:
    """Hash file bytes for exact duplicate detection."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, hash_size: int = 8) -> str:
    """Compute a compact perceptual hash for near-duplicate screening."""
    with Image.open(path) as image:
        gray = ImageOps.grayscale(image).resize((hash_size, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float32)
    threshold = float(pixels.mean())
    bits = pixels >= threshold
    return "".join("1" if value else "0" for value in bits.ravel())


def hamming_distance(left: str, right: str) -> int:
    """Return Hamming distance for equal-length hash strings."""
    if len(left) != len(right):
        raise ValueError("Hash lengths differ.")
    return sum(1 for a, b in zip(left, right) if a != b)


def extract_subject_id(path: Path, regex: str | None) -> str | None:
    """Extract a subject identifier from a path when a regex is configured."""
    if not regex:
        return None
    match = re.search(regex, str(path))
    if not match:
        return None
    if "subject" in match.groupdict():
        return match.group("subject")
    if match.groups():
        return match.group(1)
    return match.group(0)


def _expected_classes(config: dict[str, Any]) -> dict[str, str]:
    return dict(config["dataset"].get("class_dirs", {}))


def _supported_extensions(config: dict[str, Any]) -> set[str]:
    configured = config["dataset"].get("supported_extensions") or SUPPORTED_EXTENSIONS
    return {str(item).lower() for item in configured}


def _validate_image(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return image.size


def discover_images(config: dict[str, Any]) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Discover and validate dataset images.

    Returns validated image records and a dictionary of quality issues.
    """
    dataset_path = resolve_path(config["dataset"].get("path", "data/raw"))
    class_dirs = _expected_classes(config)
    supported_extensions = _supported_extensions(config)
    subject_regex = config["dataset"].get("subject_id_regex")
    min_width = int(config["dataset"].get("min_width", 64))
    min_height = int(config["dataset"].get("min_height", 64))

    records: list[ImageRecord] = []
    corrupted_files: list[str] = []
    unsupported_files: list[str] = []
    missing_class_dirs: list[str] = []
    incorrect_class_dirs: list[str] = []
    small_images: list[str] = []

    if not dataset_path.exists():
        LOGGER.warning("Dataset path does not exist: %s", dataset_path)
        return [], {
            "dataset_path": str(dataset_path),
            "missing_dataset_path": True,
            "missing_class_dirs": list(class_dirs.values()),
            "incorrect_class_dirs": [],
            "unsupported_files": [],
            "corrupted_files": [],
            "small_images": [],
        }

    existing_dirs = {path.name for path in dataset_path.iterdir() if path.is_dir()}
    expected_dirs = set(class_dirs.values())
    incorrect_class_dirs = sorted(existing_dirs - expected_dirs)

    for class_name, directory_name in class_dirs.items():
        class_path = dataset_path / directory_name
        if not class_path.exists():
            missing_class_dirs.append(str(class_path))
            continue

        for path in class_path.rglob("*"):
            if not path.is_file():
                continue
            extension = path.suffix.lower()
            if extension not in supported_extensions:
                unsupported_files.append(str(path))
                continue
            try:
                width, height = _validate_image(path)
                if width < min_width or height < min_height:
                    small_images.append(str(path))
                records.append(
                    ImageRecord(
                        path=str(path.resolve()),
                        class_name=class_name,
                        label=CLASS_TO_INDEX[class_name],
                        extension=extension,
                        width=width,
                        height=height,
                        md5=file_md5(path),
                        average_hash=average_hash(path),
                        subject_id=extract_subject_id(path, subject_regex),
                    )
                )
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                LOGGER.warning("Ignoring corrupted image %s: %s", path, exc)
                corrupted_files.append(str(path))

    issues = {
        "dataset_path": str(dataset_path),
        "missing_dataset_path": False,
        "missing_class_dirs": missing_class_dirs,
        "incorrect_class_dirs": incorrect_class_dirs,
        "unsupported_files": unsupported_files,
        "corrupted_files": corrupted_files,
        "small_images": small_images,
    }
    return records, issues


def _dimension_summary(records: Iterable[ImageRecord]) -> dict[str, Any]:
    items = list(records)
    if not items:
        return {
            "unique_dimensions": {},
            "width": {},
            "height": {},
            "unusual_dimensions": [],
        }

    widths = [record.width for record in items]
    heights = [record.height for record in items]
    dimension_counts = Counter(f"{record.width}x{record.height}" for record in items)
    median_width = median(widths)
    median_height = median(heights)

    unusual = []
    for record in items:
        width_far = abs(record.width - median_width) > max(32, median_width * 0.50)
        height_far = abs(record.height - median_height) > max(32, median_height * 0.50)
        rare_dimension = dimension_counts[f"{record.width}x{record.height}"] == 1
        if (width_far or height_far) and rare_dimension:
            unusual.append(record.path)

    return {
        "unique_dimensions": dict(sorted(dimension_counts.items())),
        "width": {
            "min": int(min(widths)),
            "median": float(median_width),
            "max": int(max(widths)),
        },
        "height": {
            "min": int(min(heights)),
            "median": float(median_height),
            "max": int(max(heights)),
        },
        "unusual_dimensions": unusual,
    }


def _duplicate_groups(records: Iterable[ImageRecord]) -> list[dict[str, Any]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        groups[record.md5].append(record.path)
    return [
        {"md5": md5, "files": sorted(paths)}
        for md5, paths in groups.items()
        if len(paths) > 1
    ]


def _near_duplicates(records: list[ImageRecord], threshold: int, limit: int = 200) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            distance = hamming_distance(left.average_hash, right.average_hash)
            if distance <= threshold and left.md5 != right.md5:
                candidates.append(
                    {
                        "left": left.path,
                        "right": right.path,
                        "left_class": left.class_name,
                        "right_class": right.class_name,
                        "hamming_distance": distance,
                    }
                )
                if len(candidates) >= limit:
                    return candidates
    return candidates


def analyze_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Analyze dataset quality and return a serializable report."""
    LOGGER.info("Starting dataset analysis")
    records, issues = discover_images(config)
    class_counts = Counter(record.class_name for record in records)
    total_images = len(records)
    percentages = {
        class_name: (count / total_images * 100.0 if total_images else 0.0)
        for class_name, count in sorted(class_counts.items())
    }

    imbalance = None
    if class_counts:
        counts = list(class_counts.values())
        minority_fraction = min(counts) / sum(counts)
        ratio = max(counts) / max(1, min(counts))
        threshold = float(config["dataset"].get("imbalance_warning_threshold", 0.20))
        imbalance = {
            "minority_fraction": minority_fraction,
            "majority_to_minority_ratio": ratio,
            "warning": minority_fraction < threshold or ratio >= 1.5,
        }

    exact_duplicates = _duplicate_groups(records)
    near_duplicate_threshold = int(config["dataset"].get("near_duplicate_hamming_threshold", 6))
    near_duplicates = _near_duplicates(records, near_duplicate_threshold)
    subject_ids = [record.subject_id for record in records if record.subject_id]
    subject_level_available = len(subject_ids) == len(records) and bool(records)

    samples: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if len(samples[record.class_name]) < 6:
            samples[record.class_name].append(record.path)

    report: dict[str, Any] = {
        "dataset_path": issues["dataset_path"],
        "total_images": total_images,
        "records": [asdict(record) for record in records],
        "class_counts": dict(sorted(class_counts.items())),
        "class_percentages": percentages,
        "file_formats": dict(sorted(Counter(record.extension for record in records).items())),
        "dimensions": _dimension_summary(records),
        "missing_dataset_path": issues["missing_dataset_path"],
        "missing_class_dirs": issues["missing_class_dirs"],
        "incorrect_class_dirs": issues["incorrect_class_dirs"],
        "unsupported_files": issues["unsupported_files"],
        "corrupted_files": issues["corrupted_files"],
        "small_images": issues["small_images"],
        "duplicate_files": exact_duplicates,
        "near_duplicate_candidates": near_duplicates,
        "class_imbalance": imbalance,
        "subject_level_available": subject_level_available,
        "validation_scope": "SUBJECT-LEVEL VALIDATION"
        if subject_level_available
        else "IMAGE-LEVEL VALIDATION",
        "subject_level_warning": None if subject_level_available else SUBJECT_LEVEL_WARNING,
        "potential_leakage_indicators": {
            "exact_duplicate_groups": len(exact_duplicates),
            "near_duplicate_candidates": len(near_duplicates),
            "subject_ids_available": subject_level_available,
        },
        "sample_images": dict(samples),
    }
    LOGGER.info("Dataset analysis complete", extra={"structured": {"total_images": total_images}})
    return report


def save_dataset_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write a dataset report to JSON."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the Parkinson's MRI dataset.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="reports/evaluation/dataset_report.json")
    args = parser.parse_args()

    config = load_config(args.config)
    report = analyze_dataset(config)
    output_path = save_dataset_report(report, args.output)
    print(json.dumps({key: report[key] for key in ["total_images", "class_counts", "validation_scope"]}, indent=2))
    print(f"Dataset report saved to {output_path}")


if __name__ == "__main__":
    main()
