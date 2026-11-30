from __future__ import annotations

import copy
import uuid
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from src.utils.config import load_config


@pytest.fixture()
def base_config() -> dict[str, Any]:
    return load_config("configs/config.yaml")


def write_image(path: Path, shade: int = 120, size: tuple[int, int] = (96, 96)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", size, color=shade)
    image.save(path)


@pytest.fixture()
def tiny_dataset(base_config: dict[str, Any]) -> dict[str, Any]:
    dataset = Path("work") / "testdata" / uuid.uuid4().hex / "dataset"
    for idx in range(4):
        write_image(dataset / "Normal" / f"normal_{idx}.png", shade=90 + idx)
    for idx in range(4):
        write_image(dataset / "Parkinson" / f"parkinson_{idx}.png", shade=130 + idx)
    (dataset / "Normal" / "notes.txt").write_text("unsupported", encoding="utf-8")
    (dataset / "Parkinson" / "corrupted.jpg").write_bytes(b"not an image")

    config = copy.deepcopy(base_config)
    config["dataset"]["path"] = str(dataset)
    config["dataset"]["min_width"] = 32
    config["dataset"]["min_height"] = 32
    return config
