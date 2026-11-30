"""Configuration loading and path helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a recursive merge of two dictionaries."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def save_config(config: dict[str, Any], path: str | Path) -> None:
    """Save YAML configuration to disk."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Resolve project-relative paths without requiring callers to know cwd."""
    raw = Path(path)
    if raw.is_absolute():
        return raw
    root = Path(base) if base else PROJECT_ROOT
    return (root / raw).resolve()


def ensure_directories(config: dict[str, Any]) -> None:
    """Create standard output directories declared in the config."""
    paths = [
        config["dataset"].get("path", "data/raw"),
        "data/processed",
        "data/splits",
        "models",
        config["reports"].get("figures_dir", "reports/figures"),
        config["reports"].get("gradcam_dir", "reports/gradcam"),
        config["reports"].get("evaluation_dir", "reports/evaluation"),
        config["reports"].get("experiments_dir", "experiments"),
        "logs",
    ]
    for path in paths:
        resolve_path(path).mkdir(parents=True, exist_ok=True)
