from __future__ import annotations

from src.inference.predictor import model_status
from src.inference.predictor import confidence_level
from src.utils.dependencies import has_dependency


def test_model_status_is_available_without_torch(base_config):
    status = model_status(base_config)

    assert "model_available" in status
    assert "disclaimer" in status


def test_dependency_probe_returns_boolean():
    assert isinstance(has_dependency("torch"), bool)


def test_confidence_level_is_cautious():
    assert confidence_level(0.95, 0.95, 0.05, uncertain=False) == "High"
    assert confidence_level(0.74, 0.74, 0.26, uncertain=False) == "Moderate"
    assert confidence_level(0.55, 0.55, 0.45, uncertain=True) == "Low"
