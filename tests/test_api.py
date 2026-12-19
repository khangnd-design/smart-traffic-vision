"""Integration tests for FastAPI endpoints."""

from __future__ import annotations

import cv2
import pytest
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
    if not available:
        pytest.skip("No model checkpoint available in this environment")
    model_key = "yolo11s_pt" if "yolo11s_pt" in available else available[0]

    client = TestClient(create_app(settings))
    test_imgs = sorted((settings.dataset_root / "test" / "images").glob("*.jpg"))
    if not test_imgs:
        pytest.skip("No test images available in data_chinhthuc/test/images")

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


def test_web_ui_and_sample_endpoints() -> None:
    client = TestClient(create_app())

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Smart Traffic Vision" in r_root.text

    r_bench = client.get("/benchmarks")
    assert r_bench.status_code == 200
    assert "models" in r_bench.json()

    r_imgs = client.get("/samples/images")
    assert r_imgs.status_code == 200
    imgs = r_imgs.json()["images"]
    assert isinstance(imgs, list)
    if imgs:
        r_one = client.get(f"/samples/images/{imgs[0]}")
        assert r_one.status_code == 200

    # Path traversal protection
    r_trav = client.get("/samples/images/..%2F..%2Fpyproject.toml")
    assert r_trav.status_code in (400, 404)

    r_vframe = client.get("/samples/video/frame")
    if r_vframe.status_code == 200:
        assert r_vframe.headers["content-type"].startswith("image/jpeg")
        assert "X-Video-Width" in r_vframe.headers
    else:
        assert r_vframe.status_code == 404

    r_demo = client.get("/demo/sample-result")
    assert r_demo.status_code == 200
    assert "available" in r_demo.json()

