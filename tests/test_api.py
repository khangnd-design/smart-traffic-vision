"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

import cv2
from fastapi.testclient import TestClient

from app.api import create_app
from smart_traffic.config import load_settings


def test_health_and_models_endpoints() -> None:
    client = TestClient(create_app())
    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert isinstance(body["available_models"], list)

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert "models" in r_models.json()


def test_detect_image_and_error_handling() -> None:
    settings = load_settings()
    available = [k for k, spec in settings.models.items() if spec.exists]
    assert available, "Expected at least one available model checkpoint"
    model_key = "yolo11s_pt" if "yolo11s_pt" in available else available[0]

    client = TestClient(create_app(settings))
    test_imgs = sorted((settings.dataset_root / "test" / "images").glob("*.jpg"))
    assert test_imgs, "Expected test images in data_chinhthuc/test/images"

    img_bytes = test_imgs[0].read_bytes()
    resp = client.post(
        "/detect/image",
        files={"file": (test_imgs[0].name, img_bytes, "image/jpeg")},
        data={"model_key": model_key, "conf": "0.25", "iou": "0.45", "return_image_base64": "true"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "summary" in data
    assert "detections" in data
    assert "image_base64" in data

    # Invalid image bytes -> 400
    bad_resp = client.post(
        "/detect/image",
        files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
        data={"model_key": model_key},
    )
    assert bad_resp.status_code == 400

    # Nonexistent job -> 404
    job_resp = client.get("/jobs/nonexistent_id")
    assert job_resp.status_code == 404

    # Verify cv2 can decode a valid image
    assert cv2.imread(str(test_imgs[0])) is not None
