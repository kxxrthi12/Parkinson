"""Command-line single-image inference helper.

This module is intentionally small so API servers running in a different
Python environment can delegate prediction to the environment that contains
PyTorch.
"""

from __future__ import annotations

import argparse
import json

from src.inference.predictor import load_model_bundle, predict_image
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one MRI prediction.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--image", required=True)
    parser.add_argument("--include-gradcam", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    bundle = load_model_bundle(config, args.model)
    result = predict_image(bundle, args.image, include_gradcam=args.include_gradcam)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
