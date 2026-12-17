"""CLI entry point to run vehicle detection, ByteTrack tracking, and counting on a video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from smart_traffic.config import load_settings
from smart_traffic.pipeline import DetectorRegistry, analyze_video
from smart_traffic.schemas import LineConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze traffic video with detection & counting.")
    parser.add_argument("--video", default=None, help="Input video path (defaults to sample video)")
    parser.add_argument("--out", default=None, help="Output directory")
    parser.add_argument("--model", default="yolo11s_pt", help="Model key from configs/default.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--x1", type=float, default=0.10)
    parser.add_argument("--y1", type=float, default=0.60)
    parser.add_argument("--x2", type=float, default=0.90)
    parser.add_argument("--y2", type=float, default=0.60)
    args = parser.parse_args()

    settings = load_settings()
    video_path = Path(args.video) if args.video else settings.sample_video
    out_dir = Path(args.out) if args.out else (settings.outputs_dir / "sample_demo")

    if not video_path.exists():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 1

    registry = DetectorRegistry(settings)
    line_cfg = LineConfig(x1_ratio=args.x1, y1_ratio=args.y1, x2_ratio=args.x2, y2_ratio=args.y2)

    def _progress(cur: int, tot: int) -> None:
        if cur == tot or cur % 100 == 0:
            pct = (cur / max(tot, 1)) * 100.0
            print(f"  Progress: {cur}/{tot} frames ({pct:.1f}%)")

    summary = analyze_video(
        video_path=video_path,
        output_dir=out_dir,
        registry=registry,
        model_key=args.model,
        conf=args.conf,
        iou=args.iou,
        line_config=line_cfg,
        sample_stride=args.stride,
        max_frames=args.max_frames,
        progress_cb=_progress,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
