"""Grad-CAM generation for PyTorch CNN models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.constants import GRADCAM_NOTICE
from src.data.split import load_split_csv
from src.inference.predictor import load_model_bundle, predict_image
from src.models.cnn import find_last_conv_layer, get_module_by_name
from src.preprocessing.image import load_pil_image, preprocess_pil_image
from src.utils.config import load_config, resolve_path
from src.utils.dependencies import optional_import, require_dependency


def make_gradcam_heatmap(
    model: Any,
    input_tensor: Any,
    target_class: int | None = None,
    layer_name: str | None = None,
) -> np.ndarray:
    """Create a normalized Grad-CAM heatmap for a single input tensor."""
    torch = require_dependency("torch", "Grad-CAM generation")
    model.eval()
    if layer_name and layer_name != "auto":
        target_layer = get_module_by_name(model, layer_name)
    else:
        _, target_layer = find_last_conv_layer(model)

    activations = None
    gradients = None

    def forward_hook(_module, _inputs, output):  # type: ignore[no-untyped-def]
        nonlocal activations
        activations = output.detach()

    def backward_hook(_module, _grad_input, grad_output):  # type: ignore[no-untyped-def]
        nonlocal gradients
        gradients = grad_output[0].detach()

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        class_index = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
        score = logits[:, class_index].sum()
        score.backward()

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * activations).sum(dim=1)).squeeze(0)
        heatmap = heatmap.detach().cpu().numpy()
        max_value = float(np.max(heatmap))
        if max_value > 0:
            heatmap = heatmap / max_value
        return heatmap.astype(np.float32)
    finally:
        forward_handle.remove()
        backward_handle.remove()


def heatmap_to_image(heatmap: np.ndarray, size: tuple[int, int], colormap: str = "JET") -> Image.Image:
    """Convert a normalized heatmap into a colored PIL image."""
    resized = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(
        size, Image.Resampling.BILINEAR
    )
    heatmap_uint8 = np.asarray(resized, dtype=np.uint8)
    cv2 = optional_import("cv2")
    if cv2 is not None:
        cv_map = getattr(cv2, f"COLORMAP_{colormap}", cv2.COLORMAP_JET)
        colored = cv2.applyColorMap(heatmap_uint8, cv_map)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        return Image.fromarray(colored)

    red = heatmap_uint8
    blue = 255 - heatmap_uint8
    green = np.uint8(255 * (1 - np.abs(heatmap_uint8.astype(np.float32) / 127.5 - 1)))
    return Image.fromarray(np.stack([red, green, blue], axis=-1).astype(np.uint8))


def overlay_heatmap(original_image: Image.Image, heatmap_image: Image.Image, alpha: float = 0.45) -> Image.Image:
    """Overlay a colored heatmap on the original MRI."""
    base = original_image.convert("RGB")
    heat = heatmap_image.convert("RGB").resize(base.size, Image.Resampling.BILINEAR)
    return Image.blend(base, heat, alpha=float(alpha))


def gradcam_for_tensor(
    model: Any,
    tensor: Any,
    original_image: Image.Image,
    config: dict[str, Any],
    target_class: int | None = None,
) -> dict[str, Any]:
    """Generate Grad-CAM outputs for an already-preprocessed tensor."""
    layer_name = config.get("gradcam", {}).get("layer_name", "auto")
    heatmap = make_gradcam_heatmap(model, tensor, target_class=target_class, layer_name=layer_name)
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
        "heatmap": heatmap,
        "heatmap_image": heatmap_image,
        "overlay_image": overlay,
        "notice": GRADCAM_NOTICE,
    }


def gradcam_for_image(bundle: Any, source: str | Path | bytes) -> dict[str, Any]:
    """Run prediction and Grad-CAM for a single image."""
    torch = require_dependency("torch", "Grad-CAM generation")
    image = load_pil_image(source)
    array = preprocess_pil_image(image, bundle.config)
    tensor = torch.from_numpy(array).unsqueeze(0).to(bundle.device)
    return gradcam_for_tensor(bundle.model, tensor, image, bundle.config)


def save_gradcam_outputs(
    original_image: Image.Image,
    gradcam: dict[str, Any],
    output_dir: str | Path,
    stem: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Save original, heatmap, overlay, and metadata files."""
    directory = resolve_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in stem)[:80]

    paths = {
        "original": directory / f"{safe_stem}_original.png",
        "heatmap": directory / f"{safe_stem}_heatmap.png",
        "overlay": directory / f"{safe_stem}_overlay.png",
        "metadata": directory / f"{safe_stem}_metadata.json",
    }
    original_image.save(paths["original"])
    gradcam["heatmap_image"].save(paths["heatmap"])
    gradcam["overlay_image"].save(paths["overlay"])
    with paths["metadata"].open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata or {}, "notice": GRADCAM_NOTICE}, handle, indent=2, default=str)
    return {name: str(path) for name, path in paths.items()}


def batch_gradcam(
    config: dict[str, Any],
    split_path: str | Path,
    limit: int = 12,
    output_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Generate Grad-CAM outputs for several split records."""
    bundle = load_model_bundle(config)
    rows = load_split_csv(split_path)[:limit]
    output = output_dir or config["reports"].get("gradcam_dir", "reports/gradcam")
    results = []
    for row in rows:
        image = load_pil_image(row["path"])
        prediction = predict_image(bundle, row["path"], include_gradcam=False)
        gradcam = gradcam_for_image(bundle, row["path"])
        paths = save_gradcam_outputs(
            image,
            gradcam,
            output,
            Path(row["path"]).stem,
            metadata={**row, **prediction},
        )
        results.append({"row": row, "prediction": prediction, "outputs": paths})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM outputs.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--image", default=None)
    parser.add_argument("--split", default="data/splits/test.csv")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.image:
        bundle = load_model_bundle(config)
        image = load_pil_image(args.image)
        prediction = predict_image(bundle, args.image, include_gradcam=False)
        gradcam = gradcam_for_image(bundle, args.image)
        outputs = save_gradcam_outputs(
            image,
            gradcam,
            args.output_dir or config["reports"].get("gradcam_dir", "reports/gradcam"),
            Path(args.image).stem,
            metadata=prediction,
        )
        print(json.dumps({"prediction": prediction, "outputs": outputs}, indent=2, default=str))
    else:
        results = batch_gradcam(config, args.split, args.limit, args.output_dir)
        print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
