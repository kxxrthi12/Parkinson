"""Model comparison using a shared dataset split."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any

from src.data.dataset import analyze_dataset, save_dataset_report
from src.data.split import build_splits, save_splits
from src.evaluation.evaluate import evaluate_model
from src.training.train import train_model
from src.utils.config import load_config, resolve_path


def compare_models(config: dict[str, Any], model_names: list[str]) -> dict[str, Any]:
    """Train/evaluate multiple models on the same split."""
    dataset_report = analyze_dataset(config)
    save_dataset_report(dataset_report, "reports/evaluation/dataset_report.json")
    splits, split_report = build_splits(config, dataset_report)
    save_splits(splits, split_report, "data/splits")

    results = []
    for model_name in model_names:
        model_config = copy.deepcopy(config)
        model_config["model"]["name"] = model_name
        model_config.setdefault("training", {})["checkpoint_prefix"] = f"{model_name}_"
        started = time.perf_counter()
        try:
            training_result = train_model(model_config)
            evaluation_result = evaluate_model(
                model_config,
                model_path=training_result["best_model"],
                output_prefix=f"{model_name}_",
            )
            metadata = training_result["metadata"]
            results.append(
                {
                    "model": model_name,
                    "status": "completed",
                    "accuracy": evaluation_result["metrics"].get("accuracy"),
                    "precision": evaluation_result["metrics"].get("precision"),
                    "recall": evaluation_result["metrics"].get("recall"),
                    "f1": evaluation_result["metrics"].get("f1"),
                    "roc_auc": evaluation_result["metrics"].get("roc_auc"),
                    "specificity": evaluation_result["metrics"].get("specificity"),
                    "sensitivity": evaluation_result["metrics"].get("sensitivity"),
                    "parameter_count": metadata.get("parameter_count"),
                    "training_time_seconds": metadata.get("training_duration_seconds"),
                    "wall_time_seconds": time.perf_counter() - started,
                    "best_model": training_result.get("best_model"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "model": model_name,
                    "status": "failed",
                    "error": str(exc),
                    "wall_time_seconds": time.perf_counter() - started,
                }
            )

    output_dir = resolve_path("experiments")
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "model_comparison.json"
    csv_path = output_dir / "model_comparison.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"split_report": split_report, "results": results}, handle, indent=2, default=str)

    fieldnames = sorted({key for row in results for key in row.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    return {
        "split_report": split_report,
        "results": results,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CNN architectures.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["custom_cnn", "proposed_attention_cnn", "resnet18", "mobilenet_v2"],
    )
    args = parser.parse_args()
    config = load_config(args.config)
    result = compare_models(config, args.models)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
