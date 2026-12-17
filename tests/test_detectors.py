"""Tests for metrics evaluation and real detector smoke inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from smart_traffic.config import load_settings
from smart_traffic.metrics import evaluate_detections, load_yolo_ground_truth
from smart_traffic.pipeline import DetectorRegistry
from smart_traffic.schemas import Detection


def test_metrics_perfect_and_zero_match() -> None:
    gt = [[Detection((10.0, 10.0, 50.0, 50.0), 1.0, 4, "vehicle")]]
    perfect = [[Detection((10.0, 10.0, 50.0, 50.0), 0.95, 4, "vehicle")]]
    empty: list[list[Detection]] = [[]]

    res_perf = evaluate_detections(perfect, gt, conf_threshold=0.25)
    assert res_perf["mAP50"] == 1.0
    assert res_perf["macro_f1"] == 1.0

    res_zero = evaluate_detections(empty, gt, conf_threshold=0.25)
    assert res_zero["mAP50"] == 0.0
    assert res_zero["macro_recall"] == 0.0


def test_load_yolo_ground_truth(tmp_path: Path) -> None:
    lbl = tmp_path / "sample.txt"
    lbl.write_text("4 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    gts = load_yolo_ground_truth(lbl, img_w=100, img_h=100)
    assert len(gts) == 1
    assert gts[0].class_name == "vehicle"
    assert gts[0].xyxy == (40.0, 30.0, 60.0, 70.0)


@pytest.mark.parametrize("model_key", ["yolo11s_pt", "fasterrcnn"])
def test_detector_smoke_on_real_test_image(model_key: str) -> None:
    settings = load_settings()
    spec = settings.models.get(model_key)
    if spec is None or not spec.exists:
        pytest.skip(f"Weights not available for {model_key}")

    test_imgs = sorted((settings.dataset_root / "test" / "images").glob("*.jpg"))
    if not test_imgs:
        pytest.skip("No test images available")

    frame = cv2.imread(str(test_imgs[0]))
    assert frame is not None

    registry = DetectorRegistry(settings)
    detector = registry.get(model_key)
    preds = detector.predict(frame, conf=0.25, iou=0.45)
    assert isinstance(preds, list)
    for det in preds:
        assert det.class_name in settings.classes
        assert 0.0 <= det.confidence <= 1.0
