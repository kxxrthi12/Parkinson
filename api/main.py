"""FastAPI inference API for the MRI research prototype."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from src.constants import DISCLAIMER, SUPPORTED_EXTENSIONS
from src.inference.predictor import load_model_bundle, model_status, predict_image
from src.preprocessing.image import load_pil_image
from src.utils.config import load_config
from src.utils.dependencies import MissingDependencyError, has_dependency
from src.utils.logging import get_logger

LOGGER = get_logger(__name__)
CONFIG = load_config()
ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(
    title="Parkinson's MRI AI Research Prototype API",
    version=CONFIG["project"].get("version", "0.1.0"),
    description=DISCLAIMER,
)


@app.get("/")
def root() -> RedirectResponse:
    """Send browser users to the upload UI."""
    return RedirectResponse("http://127.0.0.1:8501", status_code=307)


@app.get("/predict")
def predict_help() -> dict[str, Any]:
    """Help users who open the prediction route in a browser."""
    return {
        "message": "Prediction requires uploading image bytes with POST. For normal use, open the web app.",
        "web_app": "http://127.0.0.1:8501",
        "api_docs": "http://127.0.0.1:8000/docs",
        "disclaimer": DISCLAIMER,
    }


def _validate_filename(filename: str | None) -> None:
    if not filename:
        return
    extension = Path(filename).suffix.lower()
    if extension and extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Unsupported image file type.")


def _validate_image_bytes(payload: bytes, filename: str | None) -> None:
    limit_mb = float(CONFIG["security"].get("upload_size_limit_mb", 10))
    limit_bytes = int(limit_mb * 1024 * 1024)
    if not payload:
        raise HTTPException(status_code=400, detail="No image bytes were provided.")
    if len(payload) > limit_bytes:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the configured size limit.")
    _validate_filename(filename)
    try:
        load_pil_image(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable MRI image.") from exc


def _predict_via_subprocess(payload: bytes, filename: str | None, include_gradcam: bool = True) -> dict[str, Any]:
    """Delegate prediction to a configured Python environment with PyTorch."""
    configured_python = os.environ.get("PARKINSONS_PYTHON")
    python_executable = configured_python or sys.executable
    extra_pythonpath = os.environ.get("PARKINSONS_PYTHONPATH")
    bundled_runtime = ROOT / "work" / "py312-runtime"
    if not extra_pythonpath and bundled_runtime.exists() and sys.version_info[:2] == (3, 12):
        extra_pythonpath = str(bundled_runtime)
    if not configured_python and not extra_pythonpath:
        raise MissingDependencyError(
            "torch/PyTorch is unavailable in this Python environment. Run run_project.bat "
            "or configure PARKINSONS_PYTHON to a Python environment with PyTorch."
        )

    upload_dir = Path(CONFIG["security"].get("upload_dir", "data/processed/uploads"))
    if not upload_dir.is_absolute():
        upload_dir = Path.cwd() / upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "upload.png").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        suffix = ".png"
    temp_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    temp_path.write_bytes(payload)

    env = os.environ.copy()
    paths = [str(ROOT)]
    if extra_pythonpath:
        paths.insert(0, extra_pythonpath)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)

    try:
        command = [
            python_executable,
            "-m",
            "src.inference.cli",
            "--config",
            "configs/config.yaml",
            "--image",
            str(temp_path),
        ]
        if not CONFIG["inference"].get("ensemble_model_paths"):
            command.extend(["--model", CONFIG["inference"].get("model_path", "models/final_model.pt")])
        if include_gradcam:
            command.append("--include-gradcam")
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
        return json.loads(completed.stdout)
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            LOGGER.warning("Could not delete temporary upload file: %s", temp_path.name)


@app.get("/health")
def health() -> dict[str, Any]:
    """Health endpoint that does not require a loaded model."""
    status = model_status(CONFIG)
    return {
        "status": "ok",
        "model_available": status["model_available"],
        "torch_available": has_dependency("torch"),
        "disclaimer": DISCLAIMER,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return model metadata if a trained checkpoint is available."""
    return model_status(CONFIG)


@app.post("/predict")
async def predict(
    request: Request,
    filename: str | None = Query(default=None, description="Optional original filename for extension validation."),
    include_gradcam: bool = Query(default=True, description="Include Grad-CAM heatmap and overlay images."),
) -> dict[str, Any]:
    """Predict from raw image bytes in the request body."""
    payload = await request.body()
    _validate_image_bytes(payload, filename)
    try:
        bundle = load_model_bundle(CONFIG)
        return predict_image(bundle, payload, include_gradcam=include_gradcam)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except MissingDependencyError as exc:
        try:
            return _predict_via_subprocess(payload, filename, include_gradcam=include_gradcam)
        except MissingDependencyError as fallback_exc:
            raise HTTPException(status_code=503, detail=str(fallback_exc)) from fallback_exc
        except Exception as fallback_exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(fallback_exc)) from fallback_exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Prediction request failed")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc
