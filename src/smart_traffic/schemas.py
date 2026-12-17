"""Core data models for detections, line configs, and video analytics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Detection:
    """Single object detection in pixel xyxy coordinates."""

    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "xyxy": [round(float(v), 2) for v in self.xyxy],
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "track_id": self.track_id,
        }


@dataclass(frozen=True)
class LineConfig:
    """Normalized counting line coordinates in [0.0, 1.0]."""

    x1_ratio: float = 0.10
    y1_ratio: float = 0.60
    x2_ratio: float = 0.90
    y2_ratio: float = 0.60
    name: str = "Main Counting Line"

    def to_pixels(self, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
        p1 = (int(round(self.x1_ratio * width)), int(round(self.y1_ratio * height)))
        p2 = (int(round(self.x2_ratio * width)), int(round(self.y2_ratio * height)))
        return p1, p2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossingEvent:
    """Timestamped line-crossing event for a tracked object."""

    frame_idx: int
    time_sec: float
    track_id: int
    class_id: int
    class_name: str
    direction: str  # "IN" or "OUT"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    """Per-frame detection and tracking output."""

    frame_idx: int
    time_sec: float
    detections: list[Detection] = field(default_factory=list)
    counts_by_class: dict[str, int] = field(default_factory=dict)


@dataclass
class VideoAnalyticsSummary:
    """Complete summary produced after processing a traffic video."""

    video_path: str
    output_video_path: str
    model_key: str
    model_name: str
    total_frames: int
    processed_frames: int
    fps_source: float
    processing_fps: float
    duration_sec: float
    resolution: tuple[int, int]
    line: dict[str, Any]
    total_in: int
    total_out: int
    total_crossings: int
    in_by_class: dict[str, int]
    out_by_class: dict[str, int]
    total_by_class: dict[str, int]
    unique_tracks: int
    peak_simultaneous_objects: int
    peak_frame_idx: int
    construction_detected: bool
    high_density_alert: bool
    alerts: list[str] = field(default_factory=list)
    events_csv_path: str = ""
    timeline_csv_path: str = ""
    summary_json_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
