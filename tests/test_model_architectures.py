from __future__ import annotations

import copy

import pytest


torch = pytest.importorskip("torch")

from src.models.cnn import build_model  # noqa: E402


def test_vit_transformer_outputs_binary_logits(base_config):
    config = copy.deepcopy(base_config)
    config["model"]["name"] = "vit_transformer"
    config["model"]["dropout"] = 0.05
    config["model"]["transformer"] = {
        "patch_size": 16,
        "embed_dim": 32,
        "depth": 1,
        "num_heads": 4,
        "mlp_ratio": 2.0,
    }

    model = build_model(config)
    logits = model(torch.zeros(2, 1, 128, 128))

    assert logits.shape == (2, 2)
    assert model.attention_map() is not None


def test_hybrid_cnn_transformer_outputs_binary_logits(base_config):
    config = copy.deepcopy(base_config)
    config["model"]["name"] = "hybrid_cnn_transformer"
    config["model"]["dropout"] = 0.05
    config["model"]["hybrid"] = {
        "conv_channels": [8, 16],
        "embed_dim": 32,
        "depth": 1,
        "num_heads": 4,
        "mlp_ratio": 2.0,
    }

    model = build_model(config)
    logits = model(torch.zeros(2, 1, 128, 128))

    assert logits.shape == (2, 2)
    assert model.attention_map() is not None
