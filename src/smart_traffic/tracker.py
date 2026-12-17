"""Multi-object tracking wrapper built on Ultralytics BYTETracker."""

from __future__ import annotations

from collections import defaultdict, deque
from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from smart_traffic.config import CLASS_NAMES
from smart_traffic.schemas import Detection


class _BoxesAdapter:
    """Minimal NumPy detection container compatible with Ultralytics BYTETracker."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh.astype(np.float32)
        self.conf = conf.astype(np.float32)
        self.cls = cls.astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask: np.ndarray) -> _BoxesAdapter:
        return _BoxesAdapter(self.xywh[mask], self.conf[mask], self.cls[mask])


class TrafficTracker:
    """Maintains persistent track IDs and bottom-center trajectories across video frames."""

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        track_low_thresh: float = 0.10,
        trail_length: int = 30,
        class_names: list[str] | None = None,
    ) -> None:
        self.class_names = list(class_names or CLASS_NAMES)
        args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=track_activation_threshold,
            track_low_thresh=track_low_thresh,
            new_track_thresh=track_activation_threshold,
            track_buffer=lost_track_buffer,
            match_thresh=minimum_matching_threshold,
            fuse_score=True,
        )
        self.tracker = BYTETracker(args)
        self.trail_length = trail_length
        self.trails: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=self.trail_length)
        )

    def update(self, detections: list[Detection], frame_bgr: np.ndarray | None = None) -> list[Detection]:
        """Associate frame detections with persistent track IDs."""
        if not detections:
            empty = _BoxesAdapter(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
            self.tracker.update(empty, img=frame_bgr)
            return []

        xywh_list = []
        conf_list = []
        cls_list = []
        for det in detections:
            x1, y1, x2, y2 = det.xyxy
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            cx = x1 + w / 2.0
            cy = y1 + h / 2.0
            xywh_list.append([cx, cy, w, h])
            conf_list.append(det.confidence)
            cls_list.append(det.class_id)

        adapter = _BoxesAdapter(
            np.asarray(xywh_list, dtype=np.float32),
            np.asarray(conf_list, dtype=np.float32),
            np.asarray(cls_list, dtype=np.float32),
        )
        tracked_arr = self.tracker.update(adapter, img=frame_bgr)
        if tracked_arr is None or len(tracked_arr) == 0:
            return []

        tracked: list[Detection] = []
        for row in tracked_arr:
            x1, y1, x2, y2, tid, score, cid = row[:7]
            class_id = int(round(float(cid)))
            if class_id < 0 or class_id >= len(self.class_names):
                continue
            track_id = int(round(float(tid)))
            anchor_x = (float(x1) + float(x2)) / 2.0
            anchor_y = float(y2)  # bottom-center anchor works best for road line crossing
            self.trails[track_id].append((anchor_x, anchor_y))
            tracked.append(
                Detection(
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=float(score),
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                    track_id=track_id,
                )
            )
        return tracked
