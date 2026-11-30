"""Model loading and single-image prediction."""

from __future__ import annotations

import json
from io import BytesIO
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.constants import (
    CLASS_NORMAL,
    CLASS_PARKINSON,
    CONFIDENCE_NOTICE,
    DISCLAIMER,
    GRADCAM_NOTICE,
    INDEX_TO_CLASS,
)
from src.evaluation.metrics import uncertainty_status
from src.models.cnn import build_model
from src.preprocessing.image import (
    assess_image_quality,
    compare_preprocessing_quality,
    load_pil_image,
    preprocess_pil_image,
    preprocessing_preview_image,
    preprocessing_summary,
)
from src.utils.config import load_config, resolve_path
from src.utils.dependencies import require_dependency
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)


def image_to_data_uri(image: Any, image_format: str = "PNG") -> str:
    """Serialize a PIL image as a browser-renderable data URI."""
    import base64

    buffer = BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{image_format.lower()};base64,{encoded}"


def confidence_level(confidence: float, normal_probability: float, parkinson_probability: float, uncertain: bool) -> str:
    """Convert model probability into a cautious user-facing confidence band."""
    if uncertain:
        return "Low"
    margin = abs(float(normal_probability) - float(parkinson_probability))
    if confidence >= 0.85 and margin >= 0.50:
        return "High"
    if confidence >= 0.70 and margin >= 0.25:
        return "Moderate"
    return "Low"


def analyzer_label(model_name: str, model: Any) -> str:
    """Return a concise label for the active prediction architecture."""
    lowered = model_name.lower()
    if "hybrid" in lowered:
        return "Hybrid CNN + Transformer"
    if "transformer" in lowered or "vit" in lowered:
        return "Transformer"
    if "ensemble" in lowered:
        return "CNN ensemble"
    if hasattr(model, "attention_map"):
        return "Transformer-capable model"
    return "CNN"


@dataclass
class EnsembleMember:
    """One model participating in an inference-time ensemble."""

    model: Any
    checkpoint: dict[str, Any]
    model_path: Path
    weight: float


@dataclass
class ModelBundle:
    """Loaded model and associated metadata."""

    model: Any
    config: dict[str, Any]
    checkpoint: dict[str, Any]
    device: Any
    model_path: Path
    ensemble_members: list[EnsembleMember] | None = None


def _torch_load(path: Path, device: Any) -> dict[str, Any]:
    torch = require_dependency("torch", "model loading")
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _runtime_config_for(checkpoint_config: dict[str, Any], active_config: dict[str, Any]) -> dict[str, Any]:
    runtime_config = deepcopy(checkpoint_config)
    for section in ["inference", "gradcam"]:
        runtime_config[section] = {
            **checkpoint_config.get(section, {}),
            **active_config.get(section, {}),
        }
    return runtime_config


def _configured_ensemble_paths(config: dict[str, Any]) -> list[str]:
    paths = config.get("inference", {}).get("ensemble_model_paths", [])
    return [str(path) for path in paths if str(path).strip()]


def model_status(config: dict[str, Any] | None = None, model_path: str | Path | None = None) -> dict[str, Any]:
    """Return model availability without importing torch."""
    active_config = config if config is not None else load_config()
    ensemble_paths = [] if model_path is not None else _configured_ensemble_paths(active_config)
    if ensemble_paths:
        resolved_paths = [resolve_path(path) for path in ensemble_paths]
        metadata_path = resolved_paths[0].parent / "model_metadata.json"
        metadata: dict[str, Any] = {}
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        return {
            "model_available": all(path.exists() for path in resolved_paths),
            "model_path": "ensemble",
            "model_paths": [str(path) for path in resolved_paths],
            "metadata": metadata,
            "disclaimer": DISCLAIMER,
        }

    path = resolve_path(model_path or active_config["inference"].get("model_path", "models/best_model.pt"))
    metadata_path = path.parent / "model_metadata.json"
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
    return {
        "model_available": path.exists(),
        "model_path": str(path),
        "model_paths": [str(path)],
        "metadata": metadata,
        "disclaimer": DISCLAIMER,
    }


def load_model_bundle(config: dict[str, Any] | None = None, model_path: str | Path | None = None) -> ModelBundle:
    """Load a saved PyTorch model checkpoint."""
    torch = require_dependency("torch", "model loading")
    active_config = config if config is not None else load_config()
    ensemble_paths = [] if model_path is not None else _configured_ensemble_paths(active_config)
    paths = ensemble_paths or [str(model_path or active_config["inference"].get("model_path", "models/best_model.pt"))]
    resolved_paths = [resolve_path(path) for path in paths]
    path = resolved_paths[0]
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model was found at {path}. Train a model before inference."
        )

    requested_device = str(active_config.get("training", {}).get("device", "auto"))
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)

    weights = active_config.get("inference", {}).get("ensemble_model_weights", [])
    if len(weights) != len(resolved_paths):
        weights = [1.0] * len(resolved_paths)
    weights = [float(weight) for weight in weights]
    total_weight = sum(weights) or 1.0
    weights = [weight / total_weight for weight in weights]

    members: list[EnsembleMember] = []
    for member_path, weight in zip(resolved_paths, weights):
        if not member_path.exists():
            raise FileNotFoundError(
                f"No trained model was found at {member_path}. Train a model before inference."
            )
        checkpoint = _torch_load(member_path, device)
        checkpoint_config = checkpoint.get("config") or active_config
        model = build_model(checkpoint_config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        members.append(
            EnsembleMember(
                model=model,
                checkpoint=checkpoint,
                model_path=member_path,
                weight=weight,
            )
        )

    checkpoint = members[0].checkpoint
    checkpoint_config = checkpoint.get("config") or active_config
    runtime_config = _runtime_config_for(checkpoint_config, active_config)
    model = members[0].model
    return ModelBundle(
        model=model,
        config=runtime_config,
        checkpoint=checkpoint,
        device=device,
        model_path=path,
        ensemble_members=members if len(members) > 1 else None,
    )


def predict_image(
    bundle: ModelBundle,
    source: str | Path | bytes,
    include_gradcam: bool = False,
) -> dict[str, Any]:
    """Run preprocessing, prediction, and optional Grad-CAM for one MRI."""
    torch = require_dependency("torch", "prediction")
    image = load_pil_image(source)
    quality_assessment = assess_image_quality(image, bundle.config)
    quality_comparison = compare_preprocessing_quality(image, bundle.config)
    preview = preprocessing_preview_image(image, bundle.config)
    array = preprocess_pil_image(image, bundle.config)
    tensor = torch.from_numpy(array).unsqueeze(0).to(bundle.device)

    with torch.no_grad():
        if bundle.ensemble_members:
            probability_tensor = None
            for member in bundle.ensemble_members:
                logits = member.model(tensor)
                member_probabilities = torch.softmax(logits, dim=1) * float(member.weight)
                probability_tensor = (
                    member_probabilities
                    if probability_tensor is None
                    else probability_tensor + member_probabilities
                )
            probabilities = probability_tensor.detach().cpu().numpy()[0]
        else:
            logits = bundle.model(tensor)
            probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]

    normal_probability = float(probabilities[0])
    parkinson_probability = float(probabilities[1])
    threshold = float(bundle.config["inference"].get("threshold", 0.5))
    predicted_index = 1 if parkinson_probability >= threshold else 0
    confidence = parkinson_probability if predicted_index == 1 else normal_probability
    margin = float(bundle.config["inference"].get("uncertainty_margin", 0.10))
    uncertain = uncertainty_status(normal_probability, parkinson_probability, margin)
    level = confidence_level(
        confidence,
        normal_probability,
        parkinson_probability,
        uncertain,
    )

    metadata = bundle.checkpoint.get("metadata", {})
    ensemble_paths = [str(member.model_path) for member in bundle.ensemble_members or []]
    model_name = (
        "custom_cnn_ensemble"
        if ensemble_paths
        else metadata.get("model_name", bundle.config["model"].get("name", "custom_cnn"))
    )
    active_analyzer = analyzer_label(model_name, bundle.model)
    result: dict[str, Any] = {
        "prediction": INDEX_TO_CLASS[predicted_index],
        "normal_probability": normal_probability,
        "parkinson_probability": parkinson_probability,
        "confidence": confidence,
        "confidence_level": level,
        "decision_threshold": threshold,
        "uncertain": bool(uncertain),
        "model_version": metadata.get("model_version", bundle.config["project"].get("version", "0.1.0")),
        "model_name": model_name,
        "model_path": str(bundle.model_path),
        "ensemble_model_paths": ensemble_paths,
        "class_probabilities": {
            CLASS_NORMAL: normal_probability,
            CLASS_PARKINSON: parkinson_probability,
        },
        "processing": {
            "grayscale": bool(bundle.config.get("preprocessing", {}).get("grayscale", True)),
            "image_size": bundle.config.get("preprocessing", {}).get("image_size", [128, 128]),
            "analyzer": active_analyzer,
            "preprocessing_steps": preprocessing_summary(bundle.config),
        },
        "methodology": {
            "active_classifier": active_analyzer,
            "proposed_pipeline": [
                "Preprocessing",
                "CNN + Transformer/Hybrid model path",
                "Prediction",
                "Performance evaluation",
            ],
            "genai_role": "post-classification explanation and report generation",
        },
        "quality_assessment": quality_assessment,
        "quality_comparison": quality_comparison,
        "preprocessing_preview_image": image_to_data_uri(preview),
        "confidence_notice": CONFIDENCE_NOTICE,
        "disclaimer": DISCLAIMER,
    }

    if include_gradcam:
        xai_methods = []
        from src.explainability.gradcam import gradcam_for_tensor
        from src.explainability.transformer_attention import transformer_attention_for_tensor

        try:
            gradcam = gradcam_for_tensor(
                bundle.model,
                tensor,
                original_image=image,
                config=bundle.config,
                target_class=predicted_index,
            )
            result["gradcam"] = {
                "available": True,
                "heatmap_image": image_to_data_uri(gradcam["heatmap_image"]),
                "overlay_image": image_to_data_uri(gradcam["overlay_image"]),
                "notice": gradcam.get("notice", GRADCAM_NOTICE),
            }
            result["gradcam_notice"] = GRADCAM_NOTICE
            xai_methods.append("Grad-CAM")
        except ValueError as exc:
            result["gradcam"] = {
                "available": False,
                "notice": str(exc),
            }

        attention = transformer_attention_for_tensor(
            bundle.model,
            tensor,
            original_image=image,
            config=bundle.config,
        )
        if attention.get("available"):
            result["transformer_attention"] = {
                "available": True,
                "heatmap_image": image_to_data_uri(attention["heatmap_image"]),
                "overlay_image": image_to_data_uri(attention["overlay_image"]),
                "notice": attention.get("notice"),
            }
            xai_methods.append("Transformer attention")
        else:
            result["transformer_attention"] = {
                "available": False,
                "notice": attention.get("notice"),
            }
        result["xai_methods"] = xai_methods

    if bundle.config.get("genai", {}).get("enabled", True):
        from src.reports.genai import generate_prediction_explanation

        result["ai_explanation"] = generate_prediction_explanation(result, bundle.config)
    return result
