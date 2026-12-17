"""Unified inference, tracking, counting, and H.264 video rendering pipeline."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from smart_traffic.analytics import TrafficAnalytics
from smart_traffic.config import Settings, load_settings
from smart_traffic.counter import LineCrossCounter
from smart_traffic.detectors import BaseDetector, TorchvisionDetector, YoloDetector
from smart_traffic.schemas import Detection, LineConfig, VideoAnalyticsSummary
from smart_traffic.tracker import TrafficTracker
from smart_traffic.visualizer import draw_counting_line, draw_detections, draw_hud


class DetectorRegistry:
    """Thread-safe lazy cache of configured object detectors."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self._lock = threading.Lock()
        self._cache: dict[str, BaseDetector] = {}

    def get(self, model_key: str | None = None) -> BaseDetector:
        key = model_key or self.settings.default_model
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            spec = self.settings.models.get(key)
            if spec is None:
                raise KeyError(f"Unknown model key '{key}'. Available: {list(self.settings.models)}")
            if not spec.exists:
                raise FileNotFoundError(f"Model weights not found for '{key}': {spec.weights}")

            device = self.settings.resolve_device()
            if spec.backend == "yolo":
                detector: BaseDetector = YoloDetector(
                    weights_path=spec.weights,
                    device=device,
                    imgsz=spec.imgsz,
                    class_names=self.settings.classes,
                    display_name=spec.display_name,
                )
            elif spec.backend == "torchvision":
                if not spec.arch:
                    raise ValueError(f"Missing arch for Torchvision model '{key}'")
                detector = TorchvisionDetector(
                    arch=spec.arch,
                    weights_path=spec.weights,
                    device=device,
                    max_side=spec.max_side,
                    class_names=self.settings.classes,
                    display_name=spec.display_name,
                )
            else:
                raise ValueError(f"Unsupported detector backend: {spec.backend}")

            detector.warmup()
            self._cache[key] = detector
            return detector


def transcode_to_h264(src_path: Path, dst_path: Path) -> None:
    """Transcode OpenCV mp4v video to browser-playable H.264 MP4 via imageio-ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_path),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg transcode failed ({proc.returncode}): {proc.stderr[-500:]}")


def analyze_image(
    image_bgr: np.ndarray,
    registry: DetectorRegistry,
    model_key: str | None = None,
    conf: float | None = None,
    iou: float | None = None,
) -> tuple[np.ndarray, list[Detection], dict[str, Any]]:
    """Detect traffic objects in a single BGR image and return annotated image + summary."""
    settings = registry.settings
    conf_val = settings.conf if conf is None else float(conf)
    iou_val = settings.iou if iou is None else float(iou)

    detector = registry.get(model_key)
    t0 = time.perf_counter()
    detections = detector.predict(image_bgr, conf=conf_val, iou=iou_val)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    counts = {c: 0 for c in settings.classes}
    for det in detections:
        if det.class_name in counts:
            counts[det.class_name] += 1

    annotated = draw_detections(image_bgr, detections, class_colors_rgb=settings.class_colors_rgb)
    summary = {
        "model_key": model_key or settings.default_model,
        "model_name": detector.name,
        "device": detector.device,
        "total_objects": len(detections),
        "counts_by_class": counts,
        "construction_detected": counts.get("construction", 0) > 0,
        "high_density_alert": len(detections) >= settings.high_density_threshold,
        "latency_ms": latency_ms,
    }
    return annotated, detections, summary


def analyze_video(
    video_path: str | Path,
    output_dir: str | Path,
    registry: DetectorRegistry,
    model_key: str | None = None,
    conf: float | None = None,
    iou: float | None = None,
    line_config: LineConfig | None = None,
    sample_stride: int = 1,
    max_frames: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> VideoAnalyticsSummary:
    """Run full detection, ByteTrack tracking, virtual-line counting, and H.264 export."""
    settings = registry.settings
    src_video = Path(video_path)
    if not src_video.exists():
        raise FileNotFoundError(f"Video file not found: {src_video}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    conf_val = settings.conf if conf is None else float(conf)
    iou_val = settings.iou if iou is None else float(iou)
    stride = max(1, int(sample_stride))
    resolved_model_key = model_key or settings.default_model
    detector = registry.get(resolved_model_key)

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {src_video}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out_fps = max(1.0, fps_src / stride)

    trk_cfg = settings.tracking
    default_line_raw = trk_cfg.get("default_line", {})
    active_line = line_config or LineConfig(
        x1_ratio=float(default_line_raw.get("x1_ratio", 0.10)),
        y1_ratio=float(default_line_raw.get("y1_ratio", 0.60)),
        x2_ratio=float(default_line_raw.get("x2_ratio", 0.90)),
        y2_ratio=float(default_line_raw.get("y2_ratio", 0.60)),
        name=str(default_line_raw.get("name", "Main Counting Line")),
    )

    tracker = TrafficTracker(
        track_activation_threshold=max(conf_val, float(trk_cfg.get("track_activation_threshold", 0.25))),
        lost_track_buffer=int(trk_cfg.get("lost_track_buffer", 30)),
        minimum_matching_threshold=float(trk_cfg.get("minimum_matching_threshold", 0.8)),
        class_names=settings.classes,
    )
    counter = LineCrossCounter(active_line, width, height, class_names=settings.classes)
    analytics = TrafficAnalytics(
        class_names=settings.classes,
        interval_sec=5.0,
        high_density_threshold=settings.high_density_threshold,
    )

    raw_video_path = out_path / "_annotated_raw.mp4"
    final_video_path = out_path / "annotated.mp4"
    writer = cv2.VideoWriter(
        str(raw_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open VideoWriter at {raw_video_path}")

    processed_frames = 0
    frame_idx = 0
    t_start = time.perf_counter()
    target_total = min(total_frames, max_frames * stride) if (total_frames and max_frames) else total_frames

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            time_sec = frame_idx / fps_src
            detections = detector.predict(frame, conf=conf_val, iou=iou_val)
            tracked = tracker.update(detections, frame_bgr=frame)
            events = counter.update(tracked, frame_idx=frame_idx, time_sec=time_sec)
            n_in = sum(1 for e in events if e.direction == "IN")
            n_out = sum(1 for e in events if e.direction == "OUT")
            analytics.record_frame(frame_idx, time_sec, tracked, new_crossings_in=n_in, new_crossings_out=n_out)

            processed_frames += 1
            elapsed = max(1e-6, time.perf_counter() - t_start)
            proc_fps = processed_frames / elapsed

            vis = draw_detections(frame, tracked, trails=tracker.trails, class_colors_rgb=settings.class_colors_rgb)
            vis = draw_counting_line(vis, active_line)
            vis = draw_hud(
                vis,
                total_in=counter.total_in,
                total_out=counter.total_out,
                in_by_class=counter.in_counts,
                out_by_class=counter.out_counts,
                current_objects=len(tracked),
                fps_proc=proc_fps,
            )
            writer.write(vis)

            if progress_cb and target_total > 0:
                progress_cb(min(frame_idx + 1, target_total), target_total)

            frame_idx += 1
            if max_frames is not None and processed_frames >= max_frames:
                break
    finally:
        cap.release()
        writer.release()

    total_elapsed = max(1e-6, time.perf_counter() - t_start)
    transcode_to_h264(raw_video_path, final_video_path)
    if raw_video_path.exists():
        raw_video_path.unlink()

    return analytics.export_reports(
        out_dir=out_path,
        counter=counter,
        summary_kwargs={
            "video_path": str(src_video),
            "output_video_path": str(final_video_path),
            "model_key": resolved_model_key,
            "model_name": detector.name,
            "total_frames": total_frames or frame_idx,
            "processed_frames": processed_frames,
            "fps_source": round(fps_src, 2),
            "processing_fps": round(processed_frames / total_elapsed, 2),
            "duration_sec": round((total_frames or frame_idx) / fps_src, 2),
            "resolution": (width, height),
        },
    )
