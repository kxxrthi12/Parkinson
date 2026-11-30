"""Structured logging setup."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import resolve_path


class JsonFormatter(logging.Formatter):
    """Small JSON log formatter for machine-readable project logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in getattr(record, "structured", {}).items():
            payload[key] = value
        return json.dumps(payload, default=str)


def configure_logging(log_dir: str | Path = "logs", level: int = logging.INFO) -> None:
    """Configure console and JSON-file logging once."""
    root = logging.getLogger()
    if root.handlers:
        return

    output_dir = resolve_path(log_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))

    file_handler = logging.FileHandler(output_dir / "parkinsons_mri_ai.log", encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())

    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger."""
    configure_logging()
    return logging.getLogger(name)
