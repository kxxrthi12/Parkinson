from __future__ import annotations

import numpy as np
from PIL import Image

from src.preprocessing.image import assess_image_quality, preprocess_pil_image, preprocessing_preview_image, preprocessing_summary


def test_preprocessing_returns_configured_chw_tensor(base_config):
    image = Image.new("RGB", (160, 100), color=(100, 120, 140))
    array = preprocess_pil_image(image, base_config)

    assert array.shape == (1, 128, 128)
    assert array.dtype == np.float32
    assert 0.0 <= float(array.min()) <= float(array.max()) <= 1.0


def test_enhanced_preprocessing_handles_low_contrast_bordered_image(base_config):
    image = Image.new("L", (180, 180), color=0)
    for x in range(45, 135):
        for y in range(45, 135):
            image.putpixel((x, y), 92 + ((x + y) % 5))

    config = dict(base_config)
    config["preprocessing"] = {
        **base_config["preprocessing"],
        "background_crop": {"enabled": True, "threshold": 8, "padding": 4},
        "denoise": {"enabled": True, "method": "median", "size": 3},
        "contrast": {"enabled": True, "method": "autocontrast", "cutoff": 1},
        "gamma_correction": {"enabled": True, "gamma": 1.05},
        "sharpen": {"enabled": True, "radius": 1.0, "percent": 120, "threshold": 2},
    }

    array = preprocess_pil_image(image, config)

    assert array.shape == (1, 128, 128)
    assert array.dtype == np.float32
    assert np.isfinite(array).all()


def test_preprocessing_summary_reports_enhancement_steps(base_config):
    steps = preprocessing_summary(base_config)

    assert "grayscale conversion" in steps
    assert any("contrast enhancement" in step for step in steps)


def test_preprocessing_preview_image_matches_configured_input_size(base_config):
    image = Image.new("RGB", (200, 140), color=(90, 100, 110))

    preview = preprocessing_preview_image(image, base_config)

    assert preview.size == (128, 128)
    assert preview.mode == "L"


def test_image_quality_flags_blank_low_detail_image(base_config):
    image = Image.new("L", (128, 128), color=3)

    quality = assess_image_quality(image, base_config)

    assert quality["status"] in {"Review recommended", "Poor quality"}
    assert quality["score"] < 75
    assert quality["warnings"]
    assert quality["suggestions"]
