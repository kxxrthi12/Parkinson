"""Binary classification metrics implemented with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConfusionCounts:
    """Confusion matrix counts with Parkinson as the positive class."""

    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int

    @property
    def matrix(self) -> list[list[int]]:
        return [
            [self.true_negative, self.false_positive],
            [self.false_negative, self.true_positive],
        ]


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> ConfusionCounts:
    """Return binary confusion counts for labels 0 and 1."""
    truth = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    return ConfusionCounts(
        true_negative=int(np.sum((truth == 0) & (pred == 0))),
        false_positive=int(np.sum((truth == 0) & (pred == 1))),
        false_negative=int(np.sum((truth == 1) & (pred == 0))),
        true_positive=int(np.sum((truth == 1) & (pred == 1))),
    )


def roc_curve_points(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve points for binary labels without scikit-learn."""
    truth = np.asarray(y_true).astype(int)
    score = np.asarray(y_score, dtype=float)
    thresholds = np.r_[np.inf, np.sort(np.unique(score))[::-1], -np.inf]
    tpr_values = []
    fpr_values = []

    positives = max(1, int(np.sum(truth == 1)))
    negatives = max(1, int(np.sum(truth == 0)))

    for threshold in thresholds:
        pred = score >= threshold
        tp = int(np.sum((truth == 1) & pred))
        fp = int(np.sum((truth == 0) & pred))
        tpr_values.append(tp / positives)
        fpr_values.append(fp / negatives)
    return np.asarray(fpr_values), np.asarray(tpr_values), thresholds


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC-AUC; return None when only one class is present."""
    truth = np.asarray(y_true).astype(int)
    if len(np.unique(truth)) < 2:
        return None
    fpr, tpr, _ = roc_curve_points(truth, y_score)
    return _integrate(tpr, fpr)


def precision_recall_curve_points(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision-recall curve points for binary labels."""
    truth = np.asarray(y_true).astype(int)
    score = np.asarray(y_score, dtype=float)
    thresholds = np.sort(np.unique(score))[::-1]
    precision_values = []
    recall_values = []

    positives = max(1, int(np.sum(truth == 1)))
    for threshold in thresholds:
        pred = score >= threshold
        tp = int(np.sum((truth == 1) & pred))
        fp = int(np.sum((truth == 0) & pred))
        precision_values.append(tp / max(1, tp + fp))
        recall_values.append(tp / positives)

    precision_values.append(1.0)
    recall_values.append(0.0)
    return np.asarray(precision_values), np.asarray(recall_values), thresholds


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute average precision; return None when no positives are present."""
    truth = np.asarray(y_true).astype(int)
    if int(np.sum(truth == 1)) == 0:
        return None
    precision, recall, _ = precision_recall_curve_points(truth, y_score)
    order = np.argsort(recall)
    recall_sorted = recall[order]
    precision_sorted = precision[order]
    return _integrate(precision_sorted, recall_sorted)


def _integrate(y_values: np.ndarray, x_values: np.ndarray) -> float:
    """Integrate with NumPy 1.x and 2.x compatibility."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y_values, x_values))
    return float(np.trapz(y_values, x_values))


def classification_metrics(
    y_true: np.ndarray,
    parkinson_scores: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate classification metrics for the held-out test set."""
    truth = np.asarray(y_true).astype(int)
    scores = np.asarray(parkinson_scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    counts = confusion_counts(truth, pred)

    tp = counts.true_positive
    tn = counts.true_negative
    fp = counts.false_positive
    fn = counts.false_negative
    total = max(1, len(truth))

    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": roc_auc_score(truth, scores),
        "average_precision": average_precision_score(truth, scores),
        "threshold": float(threshold),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "confusion_matrix": counts.matrix,
    }


def uncertainty_status(normal_probability: float, parkinson_probability: float, margin: float) -> bool:
    """Return whether the top probability is close enough to be considered uncertain."""
    return abs(float(parkinson_probability) - float(normal_probability)) <= float(margin)
