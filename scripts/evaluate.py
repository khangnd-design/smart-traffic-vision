"""Unified model benchmark script on data_chinhthuc test/valid splits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import torch

from smart_traffic.config import Settings, load_settings
from smart_traffic.detectors import BaseDetector, TorchvisionDetector, YoloDetector
from smart_traffic.metrics import evaluate_detections, load_yolo_ground_truth
from smart_traffic.schemas import Detection


def build_detector(model_key: str, settings: Settings, device: str) -> BaseDetector:
    """Instantiate a detector from Settings.models."""
    if model_key not in settings.models:
        raise KeyError(f"Unknown model key '{model_key}'. Available: {list(settings.models)}")
    spec = settings.models[model_key]
    if not spec.exists:
        raise FileNotFoundError(f"Weights missing for '{model_key}': {spec.weights}")

    if spec.backend == "yolo":
        return YoloDetector(
            weights_path=spec.weights,
            device=device,
            imgsz=spec.imgsz,
            class_names=settings.classes,
            display_name=spec.display_name,
        )
    if spec.backend == "torchvision":
        if not spec.arch:
            raise ValueError(f"Missing arch for torchvision model '{model_key}'")
        return TorchvisionDetector(
            arch=spec.arch,
            weights_path=spec.weights,
            device=device,
            max_side=spec.max_side,
            class_names=settings.classes,
            display_name=spec.display_name,
        )
    raise ValueError(f"Unsupported backend: {spec.backend}")


def measure_fps(
    detector: BaseDetector,
    image_paths: list[Path],
    conf: float,
    iou: float,
    num_samples: int,
) -> tuple[float, float]:
    """Measure average inference latency (ms/img) and FPS."""
    samples = image_paths[: min(num_samples, len(image_paths))]
    if not samples:
        return 0.0, 0.0

    detector.warmup()
    use_cuda = "cuda" in str(detector.device) and torch.cuda.is_available()
    frames = [cv2.imread(str(p)) for p in samples]
    frames = [f for f in frames if f is not None]
    if not frames:
        return 0.0, 0.0

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for frame in frames:
        detector.predict(frame, conf=conf, iou=iou)
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / len(frames)) * 1000.0
    fps = len(frames) / elapsed if elapsed > 0 else 0.0
    return round(latency_ms, 2), round(fps, 2)


def write_markdown_table(results: dict[str, Any], out_md: Path) -> None:
    """Write human-readable benchmark markdown table."""
    lines = [
        "# Benchmark Results (`data_chinhthuc/test`)",
        "",
        "| Model | Backend | Device | mAP@50 | mAP@50-95 | Precision | Recall | F1 | Latency (ms) | FPS | Size (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, row in results.get("models", {}).items():
        lines.append(
            f"| {row['display_name']} (`{key}`) | {row['backend']} | {row['device']} | "
            f"{row['mAP50']:.4f} | {row['mAP50_95']:.4f} | "
            f"{row['macro_precision']:.4f} | {row['macro_recall']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['latency_ms']:.2f} | {row['fps']:.2f} | {row['size_mb']:.2f} |"
        )

    lines.extend(["", "## Per-Class AP@50", ""])
    classes = results.get("classes", [])
    if classes:
        header = "| Model | " + " | ".join(classes) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(classes)) + " |"
        lines.extend([header, sep])
        for _key, row in results.get("models", {}).items():
            pc = row.get("per_class", {})
            vals = " | ".join(f"{pc.get(c, {}).get('ap50', 0.0):.4f}" for c in classes)
            lines.append(f"| {row['display_name']} | {vals} |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark traffic object detectors.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["fasterrcnn", "retinanet", "yolo11s_pt", "yolo11s_onnx"],
        help="Model keys defined in configs/default.yaml",
    )
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--conf", type=float, default=0.25, help="Operating confidence threshold")
    parser.add_argument("--map-conf", type=float, default=0.05, help="Low conf for mAP curve")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--max-images", type=int, default=None, help="Limit test images")
    parser.add_argument("--fps-samples", type=int, default=100, help="Images for FPS timing")
    args = parser.parse_args()

    settings = load_settings()
    device = settings.resolve_device()

    img_dir = settings.dataset_root / args.split / "images"
    lbl_dir = settings.dataset_root / args.split / "labels"
    if not img_dir.exists():
        print(f"Dataset split directory not found: {img_dir}", file=sys.stderr)
        return 1

    img_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if args.max_images:
        img_paths = img_paths[: args.max_images]

    print(f"Evaluating on {len(img_paths)} images from '{args.split}' (device={device})...")

    ground_truths: list[list[Detection]] = []
    valid_paths: list[Path] = []
    for p in img_paths:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lbl_path = lbl_dir / f"{p.stem}.txt"
        ground_truths.append(load_yolo_ground_truth(lbl_path, w, h, settings.classes))
        valid_paths.append(p)

    existing: dict[str, Any] = {"split": args.split, "classes": settings.classes, "models": {}}
    if settings.benchmark_json.exists():
        try:
            loaded = json.loads(settings.benchmark_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "models" in loaded:
                existing["models"] = loaded["models"]
        except json.JSONDecodeError:
            pass

    for model_key in args.models:
        spec = settings.models.get(model_key)
        if spec is None or not spec.exists:
            print(f"[SKIP] '{model_key}' weights not found.")
            continue

        print(f"\n--- Benchmarking {spec.display_name} ({model_key}) ---")
        detector = build_detector(model_key, settings, device)

        preds: list[list[Detection]] = []
        total = len(valid_paths)
        t_start = time.perf_counter()
        for idx, p in enumerate(valid_paths, start=1):
            frame = cv2.imread(str(p))
            preds.append(detector.predict(frame, conf=args.map_conf, iou=args.iou))
            if idx % 200 == 0 or idx == total:
                print(f"  Inference {idx}/{total} ({time.perf_counter() - t_start:.1f}s)")

        metrics = evaluate_detections(
            preds,
            ground_truths,
            class_names=settings.classes,
            conf_threshold=args.conf,
        )
        latency_ms, fps = measure_fps(
            detector, valid_paths, conf=args.conf, iou=args.iou, num_samples=args.fps_samples
        )
        size_mb = round(spec.weights.stat().st_size / (1024 * 1024), 2)
        run_device = "cpu" if spec.weights.suffix.lower() == ".onnx" else str(detector.device)

        entry = {
            "model_key": model_key,
            "display_name": spec.display_name,
            "backend": spec.backend,
            "device": run_device,
            "size_mb": size_mb,
            "latency_ms": latency_ms,
            "fps": fps,
            **metrics,
        }
        existing["models"][model_key] = entry
        print(
            f"  Result: mAP@50={entry['mAP50']:.4f} | mAP@50-95={entry['mAP50_95']:.4f} | "
            f"P={entry['macro_precision']:.4f} R={entry['macro_recall']:.4f} F1={entry['macro_f1']:.4f} | "
            f"FPS={fps:.2f}"
        )

    settings.benchmark_json.parent.mkdir(parents=True, exist_ok=True)
    settings.benchmark_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    write_markdown_table(existing, settings.benchmark_md)
    print(f"\nSaved benchmark JSON -> {settings.benchmark_json}")
    print(f"Saved benchmark Table -> {settings.benchmark_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
