"""Research experiment matrix for original/expanded dataset comparisons."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

from src.constants import DISCLAIMER
from src.data.dataset import analyze_dataset
from src.utils.config import load_config, resolve_path


EXPERIMENTS: list[dict[str, str]] = [
    {
        "id": "original_dataset_cnn",
        "stage": "Original Dataset + CNN",
        "dataset": "original",
        "model": "custom_cnn",
        "config": "configs/config.yaml",
        "model_file": "models/best_model.pt",
        "metrics_file": "reports/evaluation/best_model_test_metrics.json",
    },
    {
        "id": "expanded_dataset_cnn",
        "stage": "Expanded Dataset + CNN",
        "dataset": "expanded",
        "model": "custom_cnn",
        "config": "configs/expanded_cnn.yaml",
        "model_file": "models/expanded_dataset_cnn_best_model.pt",
        "metrics_file": "reports/evaluation/expanded_dataset_cnn_test_metrics.json",
    },
    {
        "id": "expanded_dataset_transformer",
        "stage": "Expanded Dataset + Transformer",
        "dataset": "expanded",
        "model": "vit_transformer",
        "config": "configs/transformer.yaml",
        "model_file": "models/transformer_best_model.pt",
        "metrics_file": "reports/evaluation/expanded_dataset_transformer_test_metrics.json",
    },
    {
        "id": "expanded_dataset_hybrid",
        "stage": "Expanded Dataset + Hybrid CNN + Transformer",
        "dataset": "expanded",
        "model": "hybrid_cnn_transformer",
        "config": "configs/hybrid_cnn_transformer.yaml",
        "model_file": "models/hybrid_cnn_transformer_best_model.pt",
        "metrics_file": "reports/evaluation/expanded_dataset_hybrid_test_metrics.json",
    },
]


def _read_json(path: str | Path) -> dict[str, Any] | None:
    resolved = resolve_path(path)
    if not resolved.exists():
        return None
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dataset_config(config: dict[str, Any], dataset_kind: str) -> dict[str, Any]:
    adjusted = copy.deepcopy(config)
    if dataset_kind == "expanded":
        expanded_path = adjusted.get("dataset", {}).get("expanded_path")
        if expanded_path:
            adjusted["dataset"]["path"] = expanded_path
    elif dataset_kind == "additional":
        additional_path = adjusted.get("dataset", {}).get("additional_path")
        if additional_path:
            adjusted["dataset"]["path"] = additional_path
    return adjusted


def _combine_class_counts(*summaries: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for summary in summaries:
        for class_name, count in (summary.get("class_counts") or {}).items():
            counts[class_name] = counts.get(class_name, 0) + int(count)
    return dict(sorted(counts.items()))


def _dataset_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_path": report.get("dataset_path"),
        "total_images": report.get("total_images", 0),
        "class_counts": report.get("class_counts", {}),
        "corrupted_file_count": len(report.get("corrupted_files", [])),
        "duplicate_group_count": len(report.get("duplicate_files", [])),
        "near_duplicate_candidate_count": len(report.get("near_duplicate_candidates", [])),
        "validation_scope": report.get("validation_scope"),
        "subject_level_warning": report.get("subject_level_warning"),
    }


def _dataset_expansion_summary(dataset_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    original = dataset_summaries["original"]
    additional = dataset_summaries["additional"]
    expanded = dataset_summaries["expanded"]

    previous_total = int(original.get("total_images") or 0)
    additional_total = int(additional.get("total_images") or 0)
    expanded_total = int(expanded.get("total_images") or 0)

    inferred_additional_total = max(0, expanded_total - previous_total)
    new_images_total = additional_total or inferred_additional_total

    if expanded_total > 0:
        final_total = expanded_total
        final_class_counts = expanded.get("class_counts") or {}
        source_note = (
            "Final totals come from dataset.expanded_path, the training folder used by "
            "expanded CNN, Transformer, and Hybrid experiments."
        )
    else:
        final_total = previous_total + additional_total
        final_class_counts = _combine_class_counts(original, additional)
        source_note = (
            "dataset.expanded_path currently has no validated images. Final totals are "
            "therefore calculated from the previous dataset plus any images staged under "
            "dataset.additional_path. Copy or collect the full expanded dataset under "
            "dataset.expanded_path before training expanded experiments."
        )

    return {
        "previous_dataset_images": previous_total,
        "previous_class_counts": original.get("class_counts") or {},
        "additional_images_collected": new_images_total,
        "additional_class_counts": additional.get("class_counts") or {},
        "final_total_images": final_total,
        "final_class_counts": final_class_counts,
        "expanded_training_dataset_images": expanded_total,
        "expanded_training_dataset_ready": expanded_total > 0,
        "source_note": source_note,
    }


def _metrics_summary(report: dict[str, Any] | None) -> dict[str, Any]:
    if report is None:
        return {
            "status": "not_run",
            "note": "No metrics file exists for this experiment. Do not claim performance until it is trained and evaluated.",
        }
    metrics = report.get("metrics", {})
    return {
        "status": "completed",
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "sensitivity": metrics.get("sensitivity"),
        "specificity": metrics.get("specificity"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "confusion_matrix": metrics.get("confusion_matrix"),
        "metrics_file": report.get("metrics_path"),
    }


def build_research_matrix(config: dict[str, Any]) -> dict[str, Any]:
    """Build an honest experiment matrix from actual dataset reports and metrics files."""
    dataset_reports = {
        "original": analyze_dataset(_dataset_config(config, "original")),
        "additional": analyze_dataset(_dataset_config(config, "additional")),
        "expanded": analyze_dataset(_dataset_config(config, "expanded")),
    }
    dataset_summaries = {
        name: _dataset_summary(report)
        for name, report in dataset_reports.items()
    }
    dataset_expansion = _dataset_expansion_summary(dataset_summaries)

    experiments = []
    for experiment in EXPERIMENTS:
        metrics_report = _read_json(experiment["metrics_file"])
        dataset_summary = dataset_summaries[experiment["dataset"]]
        experiment_config = experiment["config"]
        experiment_id = experiment["id"]
        model_file = experiment["model_file"]
        experiments.append(
            {
                **experiment,
                "dataset_summary": dataset_summary,
                "dataset_ready": dataset_summary.get("total_images", 0) > 0,
                "performance": _metrics_summary(metrics_report),
                "train_command": f"python -m src.training.train --config {experiment_config}",
                "evaluate_command": (
                    "python -m src.evaluation.evaluate "
                    f"--config {experiment_config} "
                    f"--model {model_file} "
                    f"--output-prefix {experiment_id}_"
                ),
            }
        )

    return {
        "pipeline": [
            "MRI Dataset",
            "Blur/Image Quality Detection",
            "Enhanced Preprocessing",
            "CNN Feature Extraction + Transformer Feature Learning",
            "Feature Fusion",
            "Classification",
            "Confidence Score",
            "Grad-CAM / Transformer Attention XAI",
            "GenAI Explanation",
            "Final Report",
        ],
        "research_structure": [
            "Baseline",
            "Improved Preprocessing",
            "Expanded Dataset",
            "CNN",
            "Transformer",
            "Hybrid CNN + Transformer",
            "XAI + GenAI",
        ],
        "dataset_summaries": dataset_summaries,
        "dataset_expansion": dataset_expansion,
        "experiments": experiments,
        "no_fabricated_results_policy": (
            "Accuracy and dataset numbers are loaded only from generated reports. "
            "Missing metrics are marked not_run."
        ),
        "disclaimer": DISCLAIMER,
    }


def save_research_matrix(matrix: dict[str, Any], output_path: str | Path, csv_path: str | Path) -> dict[str, str]:
    """Save the matrix as JSON and a compact CSV table."""
    output = resolve_path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(matrix, indent=2, default=str), encoding="utf-8")

    csv_output = resolve_path(csv_path)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    expansion = matrix.get("dataset_expansion", {})
    for experiment in matrix["experiments"]:
        dataset = experiment["dataset_summary"]
        performance = experiment["performance"]
        rows.append(
            {
                "experiment_id": experiment["id"],
                "stage": experiment["stage"],
                "dataset": experiment["dataset"],
                "model": experiment["model"],
                "total_images": dataset.get("total_images"),
                "dataset_ready": experiment.get("dataset_ready"),
                "previous_dataset_images": expansion.get("previous_dataset_images"),
                "additional_images_collected": expansion.get("additional_images_collected"),
                "final_total_images": expansion.get("final_total_images"),
                "class_counts": json.dumps(dataset.get("class_counts", {}), sort_keys=True),
                "performance_status": performance.get("status"),
                "accuracy": performance.get("accuracy"),
                "precision": performance.get("precision"),
                "recall": performance.get("recall"),
                "f1": performance.get("f1"),
                "sensitivity": performance.get("sensitivity"),
                "specificity": performance.get("specificity"),
                "roc_auc": performance.get("roc_auc"),
            }
        )

    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    return {"json": str(output), "csv": str(csv_output)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the research experiment matrix.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="experiments/research_matrix.json")
    parser.add_argument("--csv", default="experiments/research_matrix.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    matrix = build_research_matrix(config)
    paths = save_research_matrix(matrix, args.output, args.csv)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
