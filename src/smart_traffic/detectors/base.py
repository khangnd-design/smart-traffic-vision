"""Abstract base interface for all object detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from smart_traffic.schemas import Detection


class BaseDetector(ABC):
    """Unified interface for YOLO and Torchvision detectors."""

    name: str
    device: str

    @abstractmethod
    def predict(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[Detection]:
        """Run object detection on a BGR image and return pixel-space detections."""

    def warmup(self) -> None:
        """Warm up the model with a dummy frame to stabilize latency."""
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        self.predict(dummy, conf=0.5, iou=0.45)
