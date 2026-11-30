"""Grounded AI explanation helpers for prediction reports."""

from __future__ import annotations

from typing import Any

from src.constants import DISCLAIMER, GENAI_NOTICE


def _percent(value: Any) -> str:
    try:
        return f"{float(value) * 100.0:.2f}%"
    except (TypeError, ValueError):
        return "not available"


def generate_prediction_explanation(
    prediction: dict[str, Any],
    config: dict[str, Any],
    filename: str | None = None,
) -> dict[str, Any]:
    """Generate a grounded natural-language explanation from actual outputs only."""
    genai_config = config.get("genai", {})
    provider = str(genai_config.get("provider", "local_template"))
    model_name = prediction.get("model_name", "configured model")
    predicted_class = prediction.get("prediction", "not available")
    quality = prediction.get("quality_assessment", {})
    quality_status = quality.get("status", "not available")
    quality_score = quality.get("score", "not available")
    normal_probability = _percent(prediction.get("normal_probability"))
    parkinson_probability = _percent(prediction.get("parkinson_probability"))
    confidence = _percent(prediction.get("confidence"))
    uncertain = "yes" if prediction.get("uncertain") else "no"
    filename_text = filename or "the uploaded MRI image"

    evidence = [
        f"Model output: {predicted_class}",
        f"Normal probability: {normal_probability}",
        f"Parkinson probability: {parkinson_probability}",
        f"Confidence: {confidence}",
        f"Uncertain prediction: {uncertain}",
        f"Image quality: {quality_status} ({quality_score}/100)",
    ]
    if prediction.get("gradcam", {}).get("available"):
        evidence.append("Grad-CAM heatmap and overlay were generated.")
    if prediction.get("transformer_attention", {}).get("available"):
        evidence.append("Transformer attention heatmap and overlay were generated.")

    summary = (
        f"For {filename_text}, the {model_name} pipeline classified the MRI image as "
        f"{predicted_class} with confidence {confidence}. The model estimated Normal at "
        f"{normal_probability} and Parkinson at {parkinson_probability}. Image-quality "
        f"screening was rated {quality_status} with a score of {quality_score}/100."
    )
    if prediction.get("uncertain"):
        summary += " Because the result is marked uncertain, it should be treated as a low-confidence research output."

    report = "\n".join(
        [
            "AI Result Explanation",
            summary,
            "",
            "Grounded evidence:",
            *[f"- {item}" for item in evidence],
            "",
            GENAI_NOTICE,
            DISCLAIMER,
        ]
    )

    return {
        "provider": provider,
        "enabled": bool(genai_config.get("enabled", True)),
        "role": "post-classification explanation and report generation",
        "summary": summary,
        "report": report,
        "grounding": evidence,
        "notice": GENAI_NOTICE,
        "disclaimer": DISCLAIMER,
    }
