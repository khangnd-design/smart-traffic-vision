"""Ultralytics YOLO (.pt and .onnx) detector wrapper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO

from smart_traffic.config import CLASS_NAMES
from smart_traffic.detectors.base import BaseDetector
from smart_traffic.schemas import Detection


class YoloDetector(BaseDetector):
    """Unified wrapper for Ultralytics PyTorch (.pt) and ONNX (.onnx) models."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cpu",
        imgsz: int = 640,
        class_names: list[str] | None = None,
        display_name: str | None = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")

        self.device = device
        self.imgsz = imgsz
        self.class_names = list(class_names or CLASS_NAMES)
        self.is_onnx = self.weights_path.suffix.lower() == ".onnx"
        self.name = display_name or self.weights_path.stem
        self.model = YOLO(str(self.weights_path), task="detect")

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        predict_device: str | int = "cpu" if self.is_onnx else self.device
        results = self.model.predict(
            source=frame_bgr,
            conf=conf,
            iou=iou,
            imgsz=self.imgsz,
            device=predict_device,
            verbose=False,
        )
        if not results:
            return []

        boxes_obj = results[0].boxes
        if boxes_obj is None or len(boxes_obj) == 0:
            return []

        xyxy_np = boxes_obj.xyxy.detach().cpu().numpy()
        conf_np = boxes_obj.conf.detach().cpu().numpy()
        cls_np = boxes_obj.cls.detach().cpu().numpy().astype(int)

        detections: list[Detection] = []
        for box, score, cid in zip(xyxy_np, conf_np, cls_np, strict=True):
            if cid < 0 or cid >= len(self.class_names):
                continue
            detections.append(
                Detection(
                    xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(score),
                    class_id=int(cid),
                    class_name=self.class_names[cid],
                )
            )
        return detections
