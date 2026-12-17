"""Configuration loader and constants for Smart Traffic Vision."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

CLASS_NAMES: list[str] = ["bus", "construction", "cyclist", "pedestrian", "vehicle"]

# RGB colors for UI/plots; converted to BGR when drawing with OpenCV.
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "bus": (255, 165, 0),
    "construction": (239, 68, 68),
    "cyclist": (16, 185, 129),
    "pedestrian": (168, 85, 247),
    "vehicle": (59, 130, 246),
}


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a registered object detector."""

    key: str
    display_name: str
    backend: str
    weights: Path
    arch: str | None = None
    imgsz: int = 640
    max_side: int = 512

    @property
    def exists(self) -> bool:
        return self.weights.exists()


@dataclass
class Settings:
    """Application settings loaded from YAML and environment overrides."""

    project_root: Path = PROJECT_ROOT
    classes: list[str] = field(default_factory=lambda: list(CLASS_NAMES))
    class_colors_rgb: dict[str, tuple[int, int, int]] = field(
        default_factory=lambda: dict(CLASS_COLORS_RGB)
    )
    dataset_root: Path = PROJECT_ROOT / "data_chinhthuc"
    dataset_yaml: Path = PROJECT_ROOT / "configs" / "dataset.yaml"
    sample_video: Path = PROJECT_ROOT / "samples" / "traffic_counting_final.mp4"
    benchmark_json: Path = PROJECT_ROOT / "artifacts" / "benchmarks" / "benchmark_results.json"
    benchmark_md: Path = PROJECT_ROOT / "artifacts" / "benchmarks" / "benchmark_table.md"
    outputs_dir: Path = PROJECT_ROOT / "artifacts" / "outputs"
    device: str = "auto"
    default_model: str = "yolo11s_pt"
    conf: float = 0.25
    iou: float = 0.45
    high_density_threshold: int = 12
    models: dict[str, ModelSpec] = field(default_factory=dict)
    tracking: dict[str, Any] = field(default_factory=dict)

    def resolve_device(self) -> str:
        """Resolve 'auto' device to 'cuda:0' when available, else 'cpu'."""
        if self.device != "auto":
            return self.device
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"


def _resolve_path(raw: str, root: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (root / p).resolve()


def load_settings(config_path: Path | None = None) -> Settings:
    """Load settings from YAML file and apply SMART_TRAFFIC_* environment variables."""
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    root = PROJECT_ROOT
    paths = raw.get("paths", {})
    inf = raw.get("inference", {})

    colors = {
        k: (int(v[0]), int(v[1]), int(v[2]))
        for k, v in raw.get("class_colors", CLASS_COLORS_RGB).items()
    }

    models: dict[str, ModelSpec] = {}
    for key, m in raw.get("models", {}).items():
        models[key] = ModelSpec(
            key=key,
            display_name=str(m.get("display_name", key)),
            backend=str(m["backend"]),
            weights=_resolve_path(str(m["weights"]), root),
            arch=m.get("arch"),
            imgsz=int(m.get("imgsz", 640)),
            max_side=int(m.get("max_side", 512)),
        )

    device = os.getenv("SMART_TRAFFIC_DEVICE", str(inf.get("device", "auto")))
    default_model = os.getenv("SMART_TRAFFIC_DEFAULT_MODEL", str(inf.get("default_model", "yolo11s_pt")))
    conf = float(os.getenv("SMART_TRAFFIC_CONF", inf.get("conf", 0.25)))
    iou = float(os.getenv("SMART_TRAFFIC_IOU", inf.get("iou", 0.45)))

    return Settings(
        project_root=root,
        classes=list(raw.get("classes", CLASS_NAMES)),
        class_colors_rgb=colors,
        dataset_root=_resolve_path(paths.get("dataset_root", "data_chinhthuc"), root),
        dataset_yaml=_resolve_path(paths.get("dataset_yaml", "configs/dataset.yaml"), root),
        sample_video=_resolve_path(paths.get("sample_video", "samples/traffic_counting_final.mp4"), root),
        benchmark_json=_resolve_path(
            paths.get("benchmark_json", "artifacts/benchmarks/benchmark_results.json"), root
        ),
        benchmark_md=_resolve_path(
            paths.get("benchmark_md", "artifacts/benchmarks/benchmark_table.md"), root
        ),
        outputs_dir=_resolve_path(paths.get("outputs_dir", "artifacts/outputs"), root),
        device=device,
        default_model=default_model,
        conf=conf,
        iou=iou,
        high_density_threshold=int(inf.get("high_density_threshold", 12)),
        models=models,
        tracking=dict(raw.get("tracking", {})),
    )
