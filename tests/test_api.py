from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image


fastapi_testclient = pytest.importorskip("fastapi.testclient")

from api.main import app  # noqa: E402


def _png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("L", (96, 96), color=120).save(buffer, format="PNG")
    return buffer.getvalue()


def test_api_health_endpoint():
    client = fastapi_testclient.TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "disclaimer" in response.json()


def test_api_root_points_to_web_app():
    client = fastapi_testclient.TestClient(app)
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "http://127.0.0.1:8501"


def test_api_rejects_invalid_image_bytes():
    client = fastapi_testclient.TestClient(app)
    response = client.post("/predict?filename=test.png", content=b"not an image")

    assert response.status_code == 400


def test_api_rejects_unsupported_extension():
    client = fastapi_testclient.TestClient(app)
    response = client.post("/predict?filename=test.exe", content=_png_bytes())

    assert response.status_code == 415


def test_api_reports_missing_model_for_valid_image():
    client = fastapi_testclient.TestClient(app)
    response = client.post("/predict?filename=test.png", content=_png_bytes())

    assert response.status_code in {503, 200}
    if response.status_code == 503:
        assert "No trained model" in response.json()["detail"] or "torch" in response.json()["detail"]
