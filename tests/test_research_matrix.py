from __future__ import annotations

import copy
import uuid
from pathlib import Path

from PIL import Image

from src.experiments import research_matrix


def _write_image(path: Path, shade: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (128, 128), color=shade).save(path)


def test_research_matrix_compares_original_and_expanded_without_fabricating_metrics(
    base_config,
    monkeypatch,
):
    workspace = Path("work") / "testdata" / uuid.uuid4().hex
    original = workspace / "original"
    additional = workspace / "additional"
    expanded = workspace / "expanded"
    for root in [original, expanded]:
        _write_image(root / "normal" / "n.png", 80)
        _write_image(root / "parkinson" / "p.png", 150)
    _write_image(additional / "normal" / "n2.png", 90)
    _write_image(expanded / "normal" / "n2.png", 90)

    config = copy.deepcopy(base_config)
    config["dataset"]["path"] = str(original)
    config["dataset"]["additional_path"] = str(additional)
    config["dataset"]["expanded_path"] = str(expanded)
    monkeypatch.setattr(
        research_matrix,
        "EXPERIMENTS",
        [
            {
                "id": "original_dataset_cnn",
                "stage": "Original Dataset + CNN",
                "dataset": "original",
                "model": "custom_cnn",
                "config": "configs/config.yaml",
                "model_file": "models/best_model.pt",
                "metrics_file": str(workspace / "missing_metrics.json"),
            }
        ],
    )

    matrix = research_matrix.build_research_matrix(config)

    assert matrix["dataset_summaries"]["original"]["total_images"] == 2
    assert matrix["dataset_summaries"]["additional"]["total_images"] == 1
    assert matrix["dataset_summaries"]["expanded"]["total_images"] == 3
    assert matrix["dataset_expansion"]["previous_dataset_images"] == 2
    assert matrix["dataset_expansion"]["additional_images_collected"] == 1
    assert matrix["dataset_expansion"]["final_total_images"] == 3
    assert matrix["dataset_expansion"]["expanded_training_dataset_ready"] is True
    assert matrix["experiments"][0]["performance"]["status"] == "not_run"
    assert "Do not claim performance" in matrix["experiments"][0]["performance"]["note"]
