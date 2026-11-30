from __future__ import annotations

import numpy as np

from src.evaluation.metrics import classification_metrics, uncertainty_status


def test_classification_metrics_include_confusion_counts():
    metrics = classification_metrics(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.7, 0.8, 0.2]),
        threshold=0.5,
    )

    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["f1"] == 0.5


def test_uncertainty_threshold_flags_close_probabilities():
    assert uncertainty_status(0.52, 0.48, margin=0.10)
    assert not uncertainty_status(0.80, 0.20, margin=0.10)
