"""Tests for configuration loading and class definitions."""

from __future__ import annotations

from smart_traffic.config import CLASS_NAMES, load_settings


def test_load_settings_classes_and_paths() -> None:
    settings = load_settings()
    assert settings.classes == ["bus", "construction", "cyclist", "pedestrian", "vehicle"]
    assert CLASS_NAMES == settings.classes
    assert settings.dataset_yaml.exists()
    assert "yolo11s_pt" in settings.models
    assert "yolo11s_onnx" in settings.models
    assert "fasterrcnn" in settings.models
