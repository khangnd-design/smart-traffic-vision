"""FastAPI backend for Smart Traffic Vision."""

from __future__ import annotations

import base64
import json
import threading
import uuid
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from smart_traffic.config import Settings, load_settings
from smart_traffic.pipeline import DetectorRegistry, analyze_image, analyze_video
from smart_traffic.schemas import LineConfig

ALLOWED_ARTIFACTS: dict[str, tuple[str, str]] = {
    "video": ("annotated.mp4", "video/mp4"),
    "events": ("events.csv", "text/csv"),
    "timeline": ("timeline.csv", "text/csv"),
    "summary": ("summary.json", "application/json"),
}


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    registry = DetectorRegistry(cfg)
    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    app = FastAPI(
        title="Smart Traffic Vision API",
        version="0.1.0",
        description="Multi-class traffic object detection, ByteTrack tracking, and virtual-line counting API.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.registry = registry
    app.state.jobs = jobs

    @app.get("/health")
    def health() -> dict[str, Any]:
        available = [k for k, spec in cfg.models.items() if spec.exists]
        return {
            "status": "ok",
            "device": cfg.resolve_device(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "available_models": available,
        }

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        bench_models: dict[str, Any] = {}
        if cfg.benchmark_json.exists():
            try:
                bench_data = json.loads(cfg.benchmark_json.read_text(encoding="utf-8"))
                bench_models = bench_data.get("models", {})
            except json.JSONDecodeError:
                bench_models = {}

        items = []
        for key, spec in cfg.models.items():
            items.append(
                {
                    "key": key,
                    "display_name": spec.display_name,
                    "backend": spec.backend,
                    "exists": spec.exists,
                    "weights_path": str(spec.weights),
                    "benchmark": bench_models.get(key),
                }
            )
        return {"default_model": cfg.default_model, "classes": cfg.classes, "models": items}

    @app.post("/detect/image")
    async def detect_image(
        file: Annotated[UploadFile, File(...)],
        model_key: Annotated[str, Form()] = "yolo11s_pt",
        conf: Annotated[float, Form()] = 0.25,
        iou: Annotated[float, Form()] = 0.45,
        return_image_base64: Annotated[bool, Form()] = True,
    ) -> dict[str, Any]:
        if model_key not in cfg.models:
            raise HTTPException(status_code=404, detail=f"Unknown model_key: {model_key}")
        if not cfg.models[model_key].exists:
            raise HTTPException(status_code=404, detail=f"Model weights unavailable: {model_key}")

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload.")

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

        annotated, detections, summary = analyze_image(
            image_bgr, registry=registry, model_key=model_key, conf=conf, iou=iou
        )
        payload: dict[str, Any] = {
            "summary": summary,
            "detections": [d.to_dict() for d in detections],
        }
        if return_image_base64:
            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                raise HTTPException(status_code=500, detail="Failed to encode annotated image.")
            payload["image_base64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
        return payload

    @app.post("/analyze/video")
    async def start_video_job(
        file: Annotated[UploadFile | None, File()] = None,
        use_sample: Annotated[bool, Form()] = False,
        model_key: Annotated[str, Form()] = "yolo11s_pt",
        conf: Annotated[float, Form()] = 0.25,
        iou: Annotated[float, Form()] = 0.45,
        x1_ratio: Annotated[float, Form()] = 0.10,
        y1_ratio: Annotated[float, Form()] = 0.60,
        x2_ratio: Annotated[float, Form()] = 0.90,
        y2_ratio: Annotated[float, Form()] = 0.60,
        sample_stride: Annotated[int, Form()] = 1,
        max_frames: Annotated[int | None, Form()] = None,
    ) -> dict[str, Any]:
        if model_key not in cfg.models or not cfg.models[model_key].exists:
            raise HTTPException(status_code=404, detail=f"Model unavailable: {model_key}")
        if not use_sample and file is None:
            raise HTTPException(status_code=400, detail="Provide either a video file or use_sample=true.")

        job_id = uuid.uuid4().hex[:12]
        job_dir = cfg.outputs_dir / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        if use_sample:
            if not cfg.sample_video.exists():
                raise HTTPException(status_code=404, detail="Sample video not found.")
            input_video = cfg.sample_video
        else:
            assert file is not None
            suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
            input_video = job_dir / f"input{suffix}"
            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Empty video upload.")
            input_video.write_bytes(content)

        line_cfg = LineConfig(
            x1_ratio=x1_ratio, y1_ratio=y1_ratio, x2_ratio=x2_ratio, y2_ratio=y2_ratio
        )

        with jobs_lock:
            jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress": 0.0,
                "processed_frames": 0,
                "total_frames": 0,
                "job_dir": str(job_dir),
                "summary": None,
                "error": None,
            }

        def _worker() -> None:
            with jobs_lock:
                jobs[job_id]["status"] = "running"

            def _on_progress(cur: int, tot: int) -> None:
                with jobs_lock:
                    jobs[job_id]["processed_frames"] = cur
                    jobs[job_id]["total_frames"] = tot
                    jobs[job_id]["progress"] = round((cur / max(tot, 1)) * 100.0, 1)

            try:
                summary = analyze_video(
                    video_path=input_video,
                    output_dir=job_dir,
                    registry=registry,
                    model_key=model_key,
                    conf=conf,
                    iou=iou,
                    line_config=line_cfg,
                    sample_stride=sample_stride,
                    max_frames=max_frames,
                    progress_cb=_on_progress,
                )
                with jobs_lock:
                    jobs[job_id]["status"] = "completed"
                    jobs[job_id]["progress"] = 100.0
                    jobs[job_id]["summary"] = summary.to_dict()
            except Exception as exc:
                with jobs_lock:
                    jobs[job_id]["status"] = "failed"
                    jobs[job_id]["error"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "queued"}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            return {k: v for k, v in job.items() if k != "job_dir"}

    @app.get("/jobs/{job_id}/download/{artifact}")
    def download_artifact(job_id: str, artifact: str) -> FileResponse:
        if artifact not in ALLOWED_ARTIFACTS:
            raise HTTPException(status_code=400, detail=f"Invalid artifact '{artifact}'.")
        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            if job["status"] != "completed":
                raise HTTPException(status_code=409, detail=f"Job is {job['status']}, not completed.")
            job_dir = Path(job["job_dir"])

        filename, media_type = ALLOWED_ARTIFACTS[artifact]
        target = (job_dir / filename).resolve()
        if target.parent != job_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail=f"Artifact file missing: {filename}")
        return FileResponse(path=target, media_type=media_type, filename=filename)

    return app


app = create_app()
