"""MRI image preprocessing utilities."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from src.utils.config import resolve_path


def load_pil_image(source: str | Path | bytes) -> Image.Image:
    """Load an image from a path or raw bytes and detach it from the file handle."""
    try:
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as image:
                return image.copy()
        with Image.open(resolve_path(source)) as image:
            return image.copy()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Input is not a supported readable image.") from exc


def _settings(preprocessing: dict[str, Any], key: str) -> dict[str, Any]:
    value = preprocessing.get(key, {})
    if isinstance(value, dict):
        return value
    return {"enabled": bool(value)}


def _enabled(preprocessing: dict[str, Any], key: str, default: bool = False) -> bool:
    settings = _settings(preprocessing, key)
    return bool(settings.get("enabled", default))


def _foreground_crop(image: Image.Image, threshold: int, padding: int) -> Image.Image:
    gray = np.asarray(ImageOps.grayscale(image), dtype=np.uint8)
    mask = gray > int(threshold)
    if not mask.any():
        return image

    y_indices, x_indices = np.where(mask)
    left = max(0, int(x_indices.min()) - int(padding))
    top = max(0, int(y_indices.min()) - int(padding))
    right = min(image.width, int(x_indices.max()) + int(padding) + 1)
    bottom = min(image.height, int(y_indices.max()) + int(padding) + 1)
    if right <= left or bottom <= top:
        return image
    return image.crop((left, top, right, bottom))


def _apply_quality_enhancement(image: Image.Image, preprocessing: dict[str, Any]) -> Image.Image:
    processed = image

    if _enabled(preprocessing, "background_crop"):
        crop_settings = _settings(preprocessing, "background_crop")
        processed = _foreground_crop(
            processed,
            threshold=int(crop_settings.get("threshold", 8)),
            padding=int(crop_settings.get("padding", 6)),
        )

    if _enabled(preprocessing, "denoise"):
        denoise_settings = _settings(preprocessing, "denoise")
        method = str(denoise_settings.get("method", "median")).lower()
        if method == "median":
            size = max(3, int(denoise_settings.get("size", 3)))
            if size % 2 == 0:
                size += 1
            processed = processed.filter(ImageFilter.MedianFilter(size=size))
        elif method == "gaussian":
            radius = float(denoise_settings.get("radius", 0.6))
            processed = processed.filter(ImageFilter.GaussianBlur(radius=radius))
        elif method not in {"none", "off"}:
            raise ValueError(f"Unsupported denoise method: {method}")

    if _enabled(preprocessing, "contrast"):
        contrast_settings = _settings(preprocessing, "contrast")
        method = str(contrast_settings.get("method", "autocontrast")).lower()
        if method == "autocontrast":
            cutoff = float(contrast_settings.get("cutoff", 1))
            processed = ImageOps.autocontrast(processed, cutoff=cutoff)
        elif method == "equalize":
            processed = ImageOps.equalize(processed)
        elif method not in {"none", "off"}:
            raise ValueError(f"Unsupported contrast method: {method}")

    if _enabled(preprocessing, "gamma_correction"):
        gamma_settings = _settings(preprocessing, "gamma_correction")
        gamma = max(1e-6, float(gamma_settings.get("gamma", 1.0)))
        inverse_gamma = 1.0 / gamma
        lookup = [int(((value / 255.0) ** inverse_gamma) * 255.0) for value in range(256)]
        processed = processed.point(lookup)

    if _enabled(preprocessing, "sharpen"):
        sharpen_settings = _settings(preprocessing, "sharpen")
        processed = processed.filter(
            ImageFilter.UnsharpMask(
                radius=float(sharpen_settings.get("radius", 1.0)),
                percent=int(sharpen_settings.get("percent", 120)),
                threshold=int(sharpen_settings.get("threshold", 3)),
            )
        )

    return processed


def preprocessing_preview_image(image: Image.Image, config: dict[str, Any]) -> Image.Image:
    """Return the PIL image that is fed to the CNN before numeric normalization."""
    preprocessing = config.get("preprocessing", {})
    width, height = preprocessing.get("image_size", [128, 128])
    grayscale = bool(preprocessing.get("grayscale", True))

    processed = ImageOps.exif_transpose(image)
    processed = ImageOps.grayscale(processed) if grayscale else processed.convert("RGB")
    processed = _apply_quality_enhancement(processed, preprocessing)
    return processed.resize((int(width), int(height)), Image.Resampling.BILINEAR)


def _laplacian_variance(array: np.ndarray) -> float:
    if array.shape[0] < 3 or array.shape[1] < 3:
        return 0.0
    center = array[1:-1, 1:-1] * -4.0
    laplacian = (
        center
        + array[:-2, 1:-1]
        + array[2:, 1:-1]
        + array[1:-1, :-2]
        + array[1:-1, 2:]
    )
    return float(laplacian.var())


def assess_image_quality(image: Image.Image, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Estimate basic MRI image quality and suggest preprocessing actions."""
    preprocessing = (config or {}).get("preprocessing", {})
    threshold = int(_settings(preprocessing, "background_crop").get("threshold", 8))

    grayscale = ImageOps.grayscale(ImageOps.exif_transpose(image))
    array = np.asarray(grayscale, dtype=np.float32) / 255.0
    brightness = float(array.mean())
    contrast = float(array.std())
    foreground_coverage = float((np.asarray(grayscale, dtype=np.uint8) > threshold).mean())
    blur_score = _laplacian_variance(array)

    warnings: list[str] = []
    suggestions: list[str] = []
    score = 100.0

    if min(grayscale.size) < 128:
        score -= 15
        warnings.append("Image resolution is below the configured CNN input size.")
        suggestions.append("Use a higher-resolution MRI slice when available.")
    if contrast < 0.06:
        score -= 25
        warnings.append("Very low contrast detected.")
        suggestions.append("Apply contrast enhancement such as auto-contrast, histogram equalization, or CLAHE.")
    elif contrast < 0.10:
        score -= 10
        warnings.append("Moderate low contrast detected.")
        suggestions.append("Use mild contrast enhancement before classification.")
    if blur_score < 0.0004:
        score -= 25
        warnings.append("Possible blur or loss of edge detail detected.")
        suggestions.append("Use a clearer slice, run blur-quality screening, or apply cautious sharpening.")
    elif blur_score < 0.0012:
        score -= 10
        warnings.append("Slight blur detected.")
        suggestions.append("Use cautious unsharp-mask sharpening or request a clearer image.")
    if brightness < 0.08 or brightness > 0.92:
        score -= 20
        warnings.append("Brightness is outside the expected range.")
        suggestions.append("Use intensity normalization or gamma correction.")
    elif brightness < 0.15 or brightness > 0.85:
        score -= 10
        warnings.append("Brightness is near the edge of the expected range.")
        suggestions.append("Review intensity normalization settings.")
    if foreground_coverage < 0.08:
        score -= 15
        warnings.append("The brain/foreground area appears very small.")
        suggestions.append("Apply foreground cropping or choose a less empty slice.")

    score = max(0.0, min(100.0, score))
    if score >= 75:
        status = "Good"
    elif score >= 50:
        status = "Review recommended"
    else:
        status = "Poor quality"

    return {
        "status": status,
        "score": round(score, 1),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "blur_score": round(blur_score, 6),
        "foreground_coverage": round(foreground_coverage, 3),
        "warnings": warnings,
        "suggestions": sorted(set(suggestions)),
    }


def compare_preprocessing_quality(image: Image.Image, config: dict[str, Any]) -> dict[str, Any]:
    """Compare quality estimates before and after configured preprocessing."""
    before = assess_image_quality(image, config)
    after_image = preprocessing_preview_image(image, config)
    after = assess_image_quality(after_image, config)
    return {
        "before": before,
        "after": after,
        "score_delta": round(float(after["score"]) - float(before["score"]), 1),
        "contrast_delta": round(float(after["contrast"]) - float(before["contrast"]), 3),
        "blur_score_delta": round(float(after["blur_score"]) - float(before["blur_score"]), 6),
    }


def preprocessing_summary(config: dict[str, Any]) -> list[str]:
    """Return user-facing preprocessing steps configured for this run."""
    preprocessing = config.get("preprocessing", {})
    width, height = preprocessing.get("image_size", [128, 128])
    normalize = preprocessing.get("normalize", "minmax")
    steps = ["EXIF orientation correction"]
    steps.append("grayscale conversion" if preprocessing.get("grayscale", True) else "RGB conversion")
    if _enabled(preprocessing, "background_crop"):
        steps.append("foreground/background cropping")
    if _enabled(preprocessing, "denoise"):
        steps.append(f"{_settings(preprocessing, 'denoise').get('method', 'median')} denoising")
    if _enabled(preprocessing, "contrast"):
        steps.append(f"{_settings(preprocessing, 'contrast').get('method', 'autocontrast')} contrast enhancement")
    if _enabled(preprocessing, "gamma_correction"):
        steps.append("gamma correction")
    if _enabled(preprocessing, "sharpen"):
        steps.append("unsharp-mask sharpening")
    steps.append(f"resize to {int(width)} x {int(height)}")
    steps.append(f"{normalize} normalization")
    return steps


def preprocess_pil_image(image: Image.Image, config: dict[str, Any]) -> np.ndarray:
    """Apply the configured preprocessing pipeline and return a CHW tensor array."""
    preprocessing = config.get("preprocessing", {})
    width, height = preprocessing.get("image_size", [128, 128])
    grayscale = bool(preprocessing.get("grayscale", True))
    normalize = preprocessing.get("normalize", "minmax")
    channel_order = preprocessing.get("channel_order", "chw")

    processed = preprocessing_preview_image(image, config)

    array = np.asarray(processed, dtype=np.float32)
    if normalize == "minmax":
        array = array / 255.0
    elif normalize == "standard":
        std = float(array.std())
        array = (array - float(array.mean())) / (std if std > 1e-6 else 1.0)
    else:
        raise ValueError(f"Unsupported normalization mode: {normalize}")

    if grayscale:
        array = array[..., np.newaxis]

    if channel_order == "chw":
        array = np.transpose(array, (2, 0, 1))
    elif channel_order != "hwc":
        raise ValueError(f"Unsupported channel order: {channel_order}")

    return array.astype(np.float32)


def preprocess_image(source: str | Path | bytes, config: dict[str, Any]) -> np.ndarray:
    """Load and preprocess an MRI image from path or bytes."""
    return preprocess_pil_image(load_pil_image(source), config)


def save_preprocessing_config(config: dict[str, Any], output_path: str | Path) -> Path:
    """Save preprocessing settings beside a trained model."""
    from src.utils.config import save_config

    path = resolve_path(output_path)
    save_config({"preprocessing": config.get("preprocessing", {})}, path)
    return path
