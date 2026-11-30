"""Plot generation with graceful fallbacks when matplotlib is unavailable."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.metrics import precision_recall_curve_points, roc_curve_points
from src.utils.config import resolve_path
from src.utils.dependencies import optional_import


def _write_json_fallback(payload: dict[str, Any], output_path: str | Path) -> Path:
    path = resolve_path(output_path).with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return path


def save_training_curves(history: dict[str, list[float]], output_dir: str | Path) -> list[Path]:
    """Save accuracy/loss/LR curves or JSON fallback data."""
    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    plt = optional_import("matplotlib.pyplot")
    if plt is None:
        return [_write_json_fallback({"history": history}, directory / "training_curves.json")]

    outputs: list[Path] = []
    curves = [
        ("accuracy", "train_accuracy", "validation_accuracy"),
        ("loss", "train_loss", "validation_loss"),
    ]
    for name, train_key, validation_key in curves:
        if train_key not in history or validation_key not in history:
            continue
        fig = plt.figure(figsize=(7, 5))
        plt.plot(history[train_key], label="Training")
        plt.plot(history[validation_key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(name.title())
        plt.title(f"Training vs Validation {name.title()}")
        plt.legend()
        plt.tight_layout()
        output = directory / f"{name}_curve.png"
        fig.savefig(output, dpi=160)
        plt.close(fig)
        outputs.append(output)

    if "learning_rate" in history:
        fig = plt.figure(figsize=(7, 5))
        plt.plot(history["learning_rate"])
        plt.xlabel("Epoch")
        plt.ylabel("Learning rate")
        plt.title("Learning-Rate Schedule")
        plt.tight_layout()
        output = directory / "learning_rate_curve.png"
        fig.savefig(output, dpi=160)
        plt.close(fig)
        outputs.append(output)

    return outputs


def save_confusion_matrix(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Save a confusion matrix figure or JSON fallback."""
    plt = optional_import("matplotlib.pyplot")
    if plt is None:
        return _write_json_fallback({"confusion_matrix": metrics.get("confusion_matrix")}, output_path)

    matrix = np.asarray(metrics["confusion_matrix"])
    fig = plt.figure(figsize=(6, 5))
    axis = fig.add_subplot(111)
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set_xticks([0, 1], labels=["Normal", "Parkinson"])
    axis.set_yticks([0, 1], labels=["Normal", "Parkinson"])
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Held-Out Test Confusion Matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, int(matrix[row, column]), ha="center", va="center")
    fig.tight_layout()
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_roc_curve(y_true: np.ndarray, scores: np.ndarray, auc: float | None, output_path: str | Path) -> Path:
    """Save ROC figure or JSON fallback."""
    fpr, tpr, thresholds = roc_curve_points(y_true, scores)
    plt = optional_import("matplotlib.pyplot")
    if plt is None:
        return _write_json_fallback(
            {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist(), "auc": auc},
            output_path,
        )

    fig = plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}" if auc is not None else "AUC unavailable")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Held-Out Test ROC Curve")
    plt.legend()
    plt.tight_layout()
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_precision_recall_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    average_precision: float | None,
    output_path: str | Path,
) -> Path:
    """Save precision-recall figure or JSON fallback."""
    precision, recall, thresholds = precision_recall_curve_points(y_true, scores)
    plt = optional_import("matplotlib.pyplot")
    if plt is None:
        return _write_json_fallback(
            {
                "precision": precision.tolist(),
                "recall": recall.tolist(),
                "thresholds": thresholds.tolist(),
                "average_precision": average_precision,
            },
            output_path,
        )

    fig = plt.figure(figsize=(6, 5))
    label = (
        f"Average precision = {average_precision:.3f}"
        if average_precision is not None
        else "Average precision unavailable"
    )
    plt.plot(recall, precision, label=label)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Held-Out Test Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
