"""OpenCV visualization helpers for bounding boxes, trails, counting lines, and HUD."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from smart_traffic.config import CLASS_COLORS_RGB
from smart_traffic.schemas import Detection, LineConfig


def _rgb_to_bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    trails: dict[int, deque[tuple[float, float]]] | None = None,
    class_colors_rgb: dict[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    """Draw color-coded bounding boxes, labels, and optional track trails."""
    canvas = frame_bgr.copy()
    colors = class_colors_rgb or CLASS_COLORS_RGB

    for det in detections:
        rgb = colors.get(det.class_name, (0, 255, 255))
        bgr = _rgb_to_bgr(rgb)
        x1, y1, x2, y2 = (int(round(v)) for v in det.xyxy)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)

        if trails and det.track_id is not None and det.track_id in trails:
            pts = [(int(round(px)), int(round(py))) for px, py in trails[det.track_id]]
            for idx in range(1, len(pts)):
                cv2.line(canvas, pts[idx - 1], pts[idx], bgr, 2)

        prefix = f"#{det.track_id} " if det.track_id is not None else ""
        label = f"{prefix}{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 8, top + th + baseline + 6), bgr, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, top + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def draw_counting_line(frame_bgr: np.ndarray, line_config: LineConfig) -> np.ndarray:
    """Draw virtual counting line with endpoints and label."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    p1, p2 = line_config.to_pixels(w, h)
    cv2.line(canvas, p1, p2, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(canvas, p1, 6, (0, 200, 255), -1)
    cv2.circle(canvas, p2, 6, (0, 200, 255), -1)
    mid = ((p1[0] + p2[0]) // 2, max(24, (p1[1] + p2[1]) // 2 - 10))
    cv2.putText(
        canvas,
        line_config.name,
        mid,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def draw_hud(
    frame_bgr: np.ndarray,
    total_in: int,
    total_out: int,
    in_by_class: dict[str, int],
    out_by_class: dict[str, int],
    current_objects: int,
    fps_proc: float = 0.0,
) -> np.ndarray:
    """Draw semi-transparent top-left traffic summary overlay."""
    canvas = frame_bgr.copy()
    lines = [
        f"IN: {total_in}  |  OUT: {total_out}  |  TOTAL: {total_in + total_out}",
        f"Active objects: {current_objects}  |  Proc FPS: {fps_proc:.1f}",
    ]
    for cname in sorted(in_by_class):
        c_in = in_by_class.get(cname, 0)
        c_out = out_by_class.get(cname, 0)
        if c_in > 0 or c_out > 0:
            lines.append(f"  {cname}: +{c_in} / -{c_out}")

    box_w = 340
    box_h = 20 + len(lines) * 22
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    for idx, text in enumerate(lines):
        y = 34 + idx * 22
        color = (0, 255, 255) if idx == 0 else (241, 245, 249)
        cv2.putText(canvas, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return canvas
