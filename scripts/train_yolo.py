"""Train YOLO11s on data_chinhthuc and export best PyTorch + ONNX weights."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

from smart_traffic.config import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO11s for Smart Traffic Vision.")
    parser.add_argument("--base-model", default="yolo11s.pt", help="Pretrained YOLO checkpoint")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="yolo11s_traffic")
    args = parser.parse_args()

    settings = load_settings()
    root = settings.project_root
    os.environ.setdefault("TORCH_HOME", str(root / "artifacts" / "cache" / "torch"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / "artifacts" / "cache" / "ultralytics"))

    if not torch.cuda.is_available():
        print("CUDA GPU is not available; aborting training per RTX 4050 plan.", file=sys.stderr)
        return 1

    print(f"Training {args.base_model} on GPU: {torch.cuda.get_device_name(0)}")
    print(f"Dataset YAML: {settings.dataset_yaml}")

    base_weights = root / "artifacts" / "cache" / "ultralytics" / args.base_model
    model_source = str(base_weights) if base_weights.exists() else args.base_model
    model = YOLO(model_source)

    project_dir = str(root / "runs" / "detect")
    batch_size = args.batch
    close_mosaic = min(5, max(2, args.epochs // 4))
    try:
        model.train(
            data=str(settings.dataset_yaml),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch_size,
            device=0,
            amp=True,
            workers=args.workers,
            cache=False,
            cos_lr=True,
            mosaic=1.0,
            copy_paste=0.15,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.4,
            close_mosaic=close_mosaic,
            project=project_dir,
            name=args.name,
            exist_ok=True,
        )
    except torch.cuda.OutOfMemoryError:
        print("CUDA OOM at batch=16, retrying with batch=8...")
        torch.cuda.empty_cache()
        batch_size = 8
        model = YOLO(model_source)
        model.train(
            data=str(settings.dataset_yaml),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch_size,
            device=0,
            amp=True,
            workers=args.workers,
            cache=False,
            cos_lr=True,
            mosaic=1.0,
            copy_paste=0.15,
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.4,
            close_mosaic=close_mosaic,
            project=project_dir,
            name=args.name,
            exist_ok=True,
        )

    best_pt_src = Path(project_dir) / args.name / "weights" / "best.pt"
    if not best_pt_src.exists():
        print(f"Expected trained weight not found: {best_pt_src}", file=sys.stderr)
        return 1

    models_dir = root / "artifacts" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_pt_dst = models_dir / "yolo11s_best.pt"
    shutil.copy2(best_pt_src, best_pt_dst)
    print(f"Copied best PyTorch weights -> {best_pt_dst}")

    best_model = YOLO(str(best_pt_dst))
    exported_path = Path(best_model.export(format="onnx", imgsz=args.imgsz, simplify=False, opset=12))
    best_onnx_dst = models_dir / "yolo11s_best.onnx"
    if exported_path.resolve() != best_onnx_dst.resolve():
        shutil.copy2(exported_path, best_onnx_dst)
    print(f"Exported ONNX weights -> {best_onnx_dst}")

    val_metrics = best_model.val(data=str(settings.dataset_yaml), split="test", imgsz=args.imgsz, device=0)
    summary = {
        "model": args.base_model,
        "epochs_requested": args.epochs,
        "batch_size": batch_size,
        "imgsz": args.imgsz,
        "test_mAP50": round(float(val_metrics.box.map50), 4),
        "test_mAP50_95": round(float(val_metrics.box.map), 4),
        "test_precision": round(float(val_metrics.box.mp), 4),
        "test_recall": round(float(val_metrics.box.mr), 4),
    }
    summary_path = root / "artifacts" / "benchmarks" / "yolo11s_ultralytics_test.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Ultralytics test summary:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
