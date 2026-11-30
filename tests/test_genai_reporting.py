from __future__ import annotations

from src.reports.genai import generate_prediction_explanation


def test_genai_explanation_is_grounded_in_prediction_fields(base_config):
    prediction = {
        "prediction": "Normal",
        "normal_probability": 0.82,
        "parkinson_probability": 0.18,
        "confidence": 0.82,
        "confidence_level": "Moderate",
        "uncertain": False,
        "model_name": "custom_cnn_ensemble",
        "quality_assessment": {"status": "Good", "score": 88.0},
        "gradcam": {"available": True},
    }

    explanation = generate_prediction_explanation(prediction, base_config, filename="scan.png")

    assert explanation["role"] == "post-classification explanation and report generation"
    assert "custom_cnn_ensemble" in explanation["summary"]
    assert "Normal" in explanation["summary"]
    assert any("Grad-CAM" in item for item in explanation["grounding"])
    assert "not used as the MRI classifier" in explanation["notice"]
