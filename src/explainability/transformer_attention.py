"""Transformer attention visualization helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from src.constants import TRANSFORMER_ATTENTION_NOTICE
from src.explainability.gradcam import heatmap_to_image, overlay_heatmap
from src.utils.dependencies import require_dependency


def _normalize_attention(attention: Any) -> np.ndarray:
    values = attention.detach().cpu().numpy() if hasattr(attention, "detach") else np.asarray(attention)
    values = values.astype(np.float32)
    values = values - float(values.min())
    max_value = float(values.max())
    if max_value > 0:
        values = values / max_value
    return values


def transformer_attention_for_tensor(
    model: Any,
    tensor: Any,
    original_image: Image.Image,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Generate a token-attention heatmap when the model exposes one."""
    torch = require_dependency("torch", "Transformer attention visualization")
    if not hasattr(model, "attention_map"):
        return {
            "available": False,
            "notice": "Transformer attention is available only for Transformer or hybrid models.",
        }

    model.eval()
    with torch.no_grad():
        model(tensor)
    attention = model.attention_map()
    if attention is None:
        return {
            "available": False,
            "notice": "Transformer attention weights were not captured for this model.",
        }

    heatmap = _normalize_attention(attention)
    heatmap_image = heatmap_to_image(
        heatmap,
        original_image.size,
        colormap=config.get("gradcam", {}).get("colormap", "JET"),
    )
    overlay = overlay_heatmap(
        original_image,
        heatmap_image,
        alpha=float(config.get("gradcam", {}).get("alpha", 0.45)),
    )
    return {
        "available": True,
        "heatmap": heatmap,
        "heatmap_image": heatmap_image,
        "overlay_image": overlay,
        "notice": TRANSFORMER_ATTENTION_NOTICE,
    }
