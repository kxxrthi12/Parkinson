"""Held-out test evaluation workflow."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.constants import CLASS_NORMAL, CLASS_PARKINSON, DISCLAIMER
from src.data.split import load_split_csv
from src.evaluation.metrics import classification_metrics
from src.evaluation.plots import (
    save_confusion_matrix,
    save_precision_recall_curve,
    save_roc_curve,
)
from src.inference.predictor import load_model_bundle, predict_image
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def _outcome(true_label: int, predicted_label: int) -> str:
    if true_label == 1 and predicted_label == 1:
        return "true_positive"
    if true_label == 0 and predicted_label == 0:
        return "true_negative"
    if true_label == 0 and predicted_label == 1:
        return "false_positive"
    return "false_negative"


def evaluate_model(
    config: dict[str, Any],
    split_path: str | Path = "data/splits/test.csv",
    model_path: str | Path | None = None,
    output_prefix: str = "",
) -> dict[str, Any]:
    """Evaluate a saved model on the held-out test split only."""
    rows = load_split_csv(split_path)
    if not rows:
        raise ValueError("The test split is empty. Prepare dataset splits before evaluation.")

    bundle = load_model_bundle(config, model_path)
    y_true: list[int] = []
    scores: list[float] = []
    predictions: list[dict[str, Any]] = []

    for row in rows:
        result = predict_image(bundle, row["path"], include_gradcam=False)
        true_label = int(row["label"])
        predicted_label = 1 if result["parkinson_probability"] >= float(config["inference"].get("threshold", 0.5)) else 0
        y_true.append(true_label)
        scores.append(float(result["parkinson_probability"]))
        predictions.append(
            {
                "path": row["path"],
                "true_label": true_label,
                "true_class": row["class_name"],
                "predicted_label": predicted_label,
                "predicted_class": CLASS_PARKINSON if predicted_label == 1 else CLASS_NORMAL,
                "normal_probability": result["normal_probability"],
                "parkinson_probability": result["parkinson_probability"],
                "confidence": result["confidence"],
                "uncertain": result["uncertain"],
                "outcome": _outcome(true_label, predicted_label),
            }
        )

    metrics = classification_metrics(
        np.asarray(y_true),
        np.asarray(scores),
        threshold=float(config["inference"].get("threshold", 0.5)),
    )

    evaluation_dir = resolve_path(config["reports"].get("evaluation_dir", "reports/evaluation"))
    figures_dir = resolve_path(config["reports"].get("figures_dir", "reports/figures"))
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    clean_prefix = "".join(
        character for character in str(output_prefix).strip() if character.isalnum() or character in {"_", "-"}
    )
    predictions_path = evaluation_dir / f"{clean_prefix}test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0].keys()))
        writer.writeheader()
        writer.writerows(predictions)

    metrics_path = evaluation_dir / f"{clean_prefix}test_metrics.json"
    error_analysis = {
        category: [row for row in predictions if row["outcome"] == category]
        for category in ["true_positive", "true_negative", "false_positive", "false_negative"]
    }
    report = {
        "evaluation_split": str(resolve_path(split_path)),
        "model_path": str(bundle.model_path),
        "model_paths": [str(member.model_path) for member in bundle.ensemble_members or []] or [str(bundle.model_path)],
        "model_name": "custom_cnn_ensemble"
        if bundle.ensemble_members
        else bundle.checkpoint.get("metadata", {}).get("model_name"),
        "model_version": bundle.checkpoint.get("metadata", {}).get("model_version"),
        "validation_scope": "HELD-OUT TEST EVALUATION",
        "metrics": metrics,
        "prediction_count": len(predictions),
        "error_analysis_counts": {key: len(value) for key, value in error_analysis.items()},
        "output_prefix": clean_prefix,
        "disclaimer": DISCLAIMER,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with (evaluation_dir / f"{clean_prefix}error_analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(error_analysis, handle, indent=2)

    figure_outputs = {
        "confusion_matrix": str(save_confusion_matrix(metrics, figures_dir / f"{clean_prefix}confusion_matrix.png")),
        "roc_curve": str(
            save_roc_curve(np.asarray(y_true), np.asarray(scores), metrics["roc_auc"], figures_dir / f"{clean_prefix}roc_curve.png")
        ),
        "precision_recall_curve": str(
            save_precision_recall_curve(
                np.asarray(y_true),
                np.asarray(scores),
                metrics["average_precision"],
                figures_dir / f"{clean_prefix}precision_recall_curve.png",
            )
        ),
    }

    LOGGER.info("Evaluation complete", extra={"structured": {"prediction_count": len(predictions)}})
    return {
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "predictions_path": str(predictions_path),
        "figures": figure_outputs,
        "error_analysis_counts": report["error_analysis_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on held-out test data.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", default="data/splits/test.csv")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-prefix", default="")
    args = parser.parse_args()
    config = load_config(args.config)
    result = evaluate_model(config, args.split, args.model, output_prefix=args.output_prefix)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
