"""Virtual line-crossing vehicle & pedestrian counter with direction & jitter deduplication."""

from __future__ import annotations

from smart_traffic.config import CLASS_NAMES
from smart_traffic.schemas import CrossingEvent, Detection, LineConfig


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Return True if closed segment p1-p2 properly crosses segment q1-q2."""
    d1 = _ccw(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    d2 = _ccw(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    d3 = _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    d4 = _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


class LineCrossCounter:
    """Counts tracked objects crossing a configured virtual line in IN / OUT directions."""

    def __init__(
        self,
        line_config: LineConfig,
        frame_width: int,
        frame_height: int,
        class_names: list[str] | None = None,
    ) -> None:
        self.line_config = line_config
        self.p1, self.p2 = line_config.to_pixels(frame_width, frame_height)
        self.class_names = list(class_names or CLASS_NAMES)

        self._prev_points: dict[int, tuple[float, float]] = {}
        self._counted_keys: set[tuple[int, str]] = set()
        self.unique_track_ids: set[int] = set()

        self.in_counts: dict[str, int] = {c: 0 for c in self.class_names}
        self.out_counts: dict[str, int] = {c: 0 for c in self.class_names}
        self.events: list[CrossingEvent] = []

    @property
    def total_in(self) -> int:
        return sum(self.in_counts.values())

    @property
    def total_out(self) -> int:
        return sum(self.out_counts.values())

    @property
    def total_crossings(self) -> int:
        return self.total_in + self.total_out

    def total_by_class(self) -> dict[str, int]:
        return {c: self.in_counts[c] + self.out_counts[c] for c in self.class_names}

    def update(
        self,
        detections: list[Detection],
        frame_idx: int,
        time_sec: float,
    ) -> list[CrossingEvent]:
        """Update track positions and return new crossing events on this frame."""
        new_events: list[CrossingEvent] = []
        lx1, ly1 = float(self.p1[0]), float(self.p1[1])
        lx2, ly2 = float(self.p2[0]), float(self.p2[1])

        for det in detections:
            if det.track_id is None:
                continue
            tid = det.track_id
            self.unique_track_ids.add(tid)

            x1, _y1, x2, y2 = det.xyxy
            curr = ((x1 + x2) / 2.0, y2)
            prev = self._prev_points.get(tid)
            self._prev_points[tid] = curr

            if prev is None:
                continue

            if _segments_intersect(prev, curr, (lx1, ly1), (lx2, ly2)):
                # Signed area relative to directed line p1 -> p2 determines IN vs OUT
                side_prev = _ccw(lx1, ly1, lx2, ly2, prev[0], prev[1])
                direction = "IN" if side_prev < 0 else "OUT"
                dedup_key = (tid, direction)
                if dedup_key in self._counted_keys:
                    continue

                self._counted_keys.add(dedup_key)
                if direction == "IN":
                    self.in_counts[det.class_name] = self.in_counts.get(det.class_name, 0) + 1
                else:
                    self.out_counts[det.class_name] = self.out_counts.get(det.class_name, 0) + 1

                evt = CrossingEvent(
                    frame_idx=frame_idx,
                    time_sec=round(time_sec, 3),
                    track_id=tid,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    direction=direction,
                )
                self.events.append(evt)
                new_events.append(evt)

        return new_events
