"""Torchvision detector wrapper for Faster R-CNN and RetinaNet checkpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
    retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.ops import batched_nms

from smart_traffic.config import CLASS_NAMES
from smart_traffic.detectors.base import BaseDetector
from smart_traffic.schemas import Detection


def _extract_state_dict(payload: object) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "model_state_dict", "state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                return payload[key]
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            return payload
    raise ValueError("Unsupported checkpoint structure for Torchvision state_dict.")


class TorchvisionDetector(BaseDetector):
    """Unified wrapper for Torchvision 1-indexed detection checkpoints (0 = background)."""

    def __init__(
        self,
        arch: str,
        weights_path: str | Path,
        device: str = "cpu",
        max_side: int = 512,
        class_names: list[str] | None = None,
        display_name: str | None = None,
    ) -> None:
        self.arch = arch
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.weights_path}")

        self.device = device
        self.max_side = max_side
        self.class_names = list(class_names or CLASS_NAMES)
        self.num_classes = len(self.class_names) + 1  # +1 for background at index 0
        self.name = display_name or arch
        self.model = self._build_and_load()

    def _build_and_load(self) -> torch.nn.Module:
        if self.arch == "fasterrcnn_mobilenet_v3_large_fpn":
            model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        elif self.arch == "fasterrcnn_resnet50_fpn":
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        elif self.arch == "retinanet_resnet50_fpn_v2":
            model = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None)
            num_anchors = model.head.classification_head.num_anchors
            model.head.classification_head = RetinaNetClassificationHead(
                in_channels=256,
                num_anchors=num_anchors,
                num_classes=self.num_classes,
            )
        else:
            raise ValueError(f"Unsupported Torchvision architecture: {self.arch}")

        checkpoint = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        state_dict = _extract_state_dict(checkpoint)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        return model

    def predict(
        self,
        frame_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h0, w0 = frame_bgr.shape[:2]
        scale = min(self.max_side / max(h0, w0), 1.0)
        if scale < 1.0:
            new_w = max(1, int(round(w0 * scale)))
            new_h = max(1, int(round(h0 * scale)))
            resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr
            new_w, new_h = w0, h0

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(self.device)

        with torch.inference_mode():
            outputs = self.model([tensor])[0]

        boxes = outputs["boxes"]
        scores = outputs["scores"]
        labels = outputs["labels"]

        keep = (scores >= conf) & (labels > 0) & (labels <= len(self.class_names))
        boxes = boxes[keep]
        scores = scores[keep]
        labels = labels[keep]

        if boxes.numel() == 0:
            return []

        if iou < 1.0:
            nms_idx = batched_nms(boxes, scores, labels, iou)
            boxes = boxes[nms_idx]
            scores = scores[nms_idx]
            labels = labels[nms_idx]

        scale_x = w0 / float(new_w)
        scale_y = h0 / float(new_h)

        boxes_np = boxes.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        detections: list[Detection] = []
        for box, score, label in zip(boxes_np, scores_np, labels_np, strict=True):
            class_id = int(label) - 1
            x1 = float(np.clip(box[0] * scale_x, 0.0, w0))
            y1 = float(np.clip(box[1] * scale_y, 0.0, h0))
            x2 = float(np.clip(box[2] * scale_x, 0.0, w0))
            y2 = float(np.clip(box[3] * scale_y, 0.0, h0))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    xyxy=(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                )
            )
        return detections
