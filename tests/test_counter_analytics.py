"""Unit tests for LineCrossCounter and TrafficAnalytics."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from smart_traffic.analytics import TrafficAnalytics
from smart_traffic.counter import LineCrossCounter
from smart_traffic.schemas import Detection, LineConfig


def _make_det(track_id: int, cx: float, bottom_y: float, cname: str = "vehicle", cid: int = 4) -> Detection:
    return Detection(
        xyxy=(cx - 20.0, bottom_y - 40.0, cx + 20.0, bottom_y),
        confidence=0.9,
        class_id=cid,
        class_name=cname,
        track_id=track_id,
    )


def test_line_cross_counter_in_out_and_dedup() -> None:
    line = LineConfig(x1_ratio=0.1, y1_ratio=0.5, x2_ratio=0.9, y2_ratio=0.5)
    counter = LineCrossCounter(line, frame_width=100, frame_height=100)

    # Track 1 crosses from y=40 to y=60 (top -> bottom => IN)
    counter.update([_make_det(1, 50.0, 40.0)], frame_idx=0, time_sec=0.0)
    ev1 = counter.update([_make_det(1, 50.0, 60.0)], frame_idx=1, time_sec=0.1)
    assert len(ev1) == 1
    assert ev1[0].direction == "IN"

    # Jitter back across and forward again in same direction must NOT double-count IN
    counter.update([_make_det(1, 50.0, 45.0)], frame_idx=2, time_sec=0.2)
    ev_dup = counter.update([_make_det(1, 50.0, 65.0)], frame_idx=3, time_sec=0.3)
    assert counter.in_counts["vehicle"] == 1
    assert counter.out_counts["vehicle"] == 1  # crossed back OUT once, then ignored second IN
    assert len(ev_dup) == 0

    # Track 2 moves parallel above line -> 0 crossings
    counter.update([_make_det(2, 20.0, 30.0, "bus", 0)], frame_idx=4, time_sec=0.4)
    counter.update([_make_det(2, 80.0, 30.0, "bus", 0)], frame_idx=5, time_sec=0.5)
    assert counter.total_by_class()["bus"] == 0
    assert len(counter.unique_track_ids) == 2


def test_analytics_export_reports(tmp_path: Path) -> None:
    line = LineConfig(x1_ratio=0.1, y1_ratio=0.5, x2_ratio=0.9, y2_ratio=0.5)
    counter = LineCrossCounter(line, frame_width=200, frame_height=200)
    analytics = TrafficAnalytics(interval_sec=5.0, high_density_threshold=2)

    d1 = _make_det(10, 100.0, 80.0, "construction", 1)
    d2 = _make_det(11, 120.0, 80.0, "vehicle", 4)
    counter.update([d1, d2], frame_idx=0, time_sec=0.0)
    analytics.record_frame(0, 0.0, [d1, d2])

    d1_next = _make_det(10, 100.0, 120.0, "construction", 1)
    ev = counter.update([d1_next], frame_idx=1, time_sec=1.0)
    analytics.record_frame(1, 1.0, [d1_next], new_crossings_in=len(ev))

    summary = analytics.export_reports(
        out_dir=tmp_path,
        counter=counter,
        summary_kwargs={
            "video_path": "sample.mp4",
            "output_video_path": str(tmp_path / "annotated.mp4"),
            "model_key": "yolo11s_pt",
            "model_name": "YOLO11s",
            "total_frames": 2,
            "processed_frames": 2,
            "fps_source": 30.0,
            "processing_fps": 30.0,
            "duration_sec": 0.07,
            "resolution": (200, 200),
        },
    )

    assert summary.construction_detected is True
    assert summary.high_density_alert is True
    assert summary.total_in == 1
    assert Path(summary.events_csv_path).exists()
    assert Path(summary.timeline_csv_path).exists()
    assert Path(summary.summary_json_path).exists()

    with open(summary.events_csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["class_name"] == "construction"

    loaded = json.loads(Path(summary.summary_json_path).read_text(encoding="utf-8"))
    assert loaded["total_crossings"] == 1
