"""Traffic analytics aggregation, alert generation, and CSV/JSON export helpers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from smart_traffic.config import CLASS_NAMES
from smart_traffic.counter import LineCrossCounter
from smart_traffic.schemas import Detection, VideoAnalyticsSummary


class TrafficAnalytics:
    """Aggregates per-frame counts, interval timelines, and operational alerts."""

    def __init__(
        self,
        class_names: list[str] | None = None,
        interval_sec: float = 5.0,
        high_density_threshold: int = 12,
    ) -> None:
        self.class_names = list(class_names or CLASS_NAMES)
        self.interval_sec = max(1.0, float(interval_sec))
        self.high_density_threshold = int(high_density_threshold)

        self.peak_simultaneous_objects = 0
        self.peak_frame_idx = 0
        self.construction_frames = 0
        self.high_density_frames = 0

        self._bucket_frames: dict[int, int] = defaultdict(int)
        self._bucket_object_sum: dict[int, int] = defaultdict(int)
        self._bucket_in: dict[int, int] = defaultdict(int)
        self._bucket_out: dict[int, int] = defaultdict(int)
        self._bucket_class_sum: dict[int, dict[str, int]] = defaultdict(
            lambda: {c: 0 for c in self.class_names}
        )

    def record_frame(
        self,
        frame_idx: int,
        time_sec: float,
        detections: list[Detection],
        new_crossings_in: int = 0,
        new_crossings_out: int = 0,
    ) -> dict[str, int]:
        """Record per-frame detections and return counts by class for this frame."""
        counts = {c: 0 for c in self.class_names}
        for det in detections:
            if det.class_name in counts:
                counts[det.class_name] += 1

        total_now = len(detections)
        if total_now > self.peak_simultaneous_objects:
            self.peak_simultaneous_objects = total_now
            self.peak_frame_idx = frame_idx

        if counts.get("construction", 0) > 0:
            self.construction_frames += 1

        if total_now >= self.high_density_threshold:
            self.high_density_frames += 1

        bucket = int(time_sec // self.interval_sec)
        self._bucket_frames[bucket] += 1
        self._bucket_object_sum[bucket] += total_now
        self._bucket_in[bucket] += new_crossings_in
        self._bucket_out[bucket] += new_crossings_out
        for cname, val in counts.items():
            self._bucket_class_sum[bucket][cname] += val

        return counts

    def build_timeline_rows(self) -> list[dict[str, Any]]:
        """Generate interval-aggregated traffic flow rows."""
        if not self._bucket_frames:
            return []
        rows: list[dict[str, Any]] = []
        for bucket in sorted(self._bucket_frames):
            n_frames = max(1, self._bucket_frames[bucket])
            start_s = round(bucket * self.interval_sec, 1)
            end_s = round((bucket + 1) * self.interval_sec, 1)
            row: dict[str, Any] = {
                "interval_idx": bucket,
                "start_sec": start_s,
                "end_sec": end_s,
                "avg_objects": round(self._bucket_object_sum[bucket] / n_frames, 2),
                "crossings_in": self._bucket_in[bucket],
                "crossings_out": self._bucket_out[bucket],
                "crossings_total": self._bucket_in[bucket] + self._bucket_out[bucket],
            }
            for cname in self.class_names:
                row[f"avg_{cname}"] = round(self._bucket_class_sum[bucket][cname] / n_frames, 2)
            rows.append(row)
        return rows

    def build_alerts(self) -> tuple[bool, bool, list[str]]:
        construction_detected = self.construction_frames > 0
        high_density_alert = self.high_density_frames > 0
        alerts: list[str] = []
        if construction_detected:
            alerts.append(
                f"Phát hiện khu vực/vật cản thi công (construction) trong {self.construction_frames} khung hình."
            )
        if high_density_alert:
            alerts.append(
                f"Cảnh báo mật độ cao (>= {self.high_density_threshold} đối tượng đồng thời) tại {self.high_density_frames} khung hình; đỉnh {self.peak_simultaneous_objects} đối tượng."
            )
        return construction_detected, high_density_alert, alerts

    def export_reports(
        self,
        out_dir: Path,
        counter: LineCrossCounter,
        summary_kwargs: dict[str, Any],
    ) -> VideoAnalyticsSummary:
        """Write events.csv, timeline.csv, and summary.json into out_dir."""
        out_dir.mkdir(parents=True, exist_ok=True)
        events_path = out_dir / "events.csv"
        timeline_path = out_dir / "timeline.csv"
        summary_path = out_dir / "summary.json"

        # 1. Events CSV
        event_fields = ["frame_idx", "time_sec", "track_id", "class_id", "class_name", "direction"]
        with open(events_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=event_fields)
            writer.writeheader()
            for evt in counter.events:
                writer.writerow(evt.to_dict())

        # 2. Timeline CSV
        timeline_rows = self.build_timeline_rows()
        base_fields = [
            "interval_idx",
            "start_sec",
            "end_sec",
            "avg_objects",
            "crossings_in",
            "crossings_out",
            "crossings_total",
        ] + [f"avg_{c}" for c in self.class_names]
        with open(timeline_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=base_fields)
            writer.writeheader()
            for row in timeline_rows:
                writer.writerow(row)

        construction_detected, high_density_alert, alerts = self.build_alerts()
        summary = VideoAnalyticsSummary(
            **summary_kwargs,
            line=counter.line_config.to_dict(),
            total_in=counter.total_in,
            total_out=counter.total_out,
            total_crossings=counter.total_crossings,
            in_by_class=dict(counter.in_counts),
            out_by_class=dict(counter.out_counts),
            total_by_class=counter.total_by_class(),
            unique_tracks=len(counter.unique_track_ids),
            peak_simultaneous_objects=self.peak_simultaneous_objects,
            peak_frame_idx=self.peak_frame_idx,
            construction_detected=construction_detected,
            high_density_alert=high_density_alert,
            alerts=alerts,
            events_csv_path=str(events_path),
            timeline_csv_path=str(timeline_path),
            summary_json_path=str(summary_path),
        )
        summary_path.write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
