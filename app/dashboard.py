"""Streamlit Dashboard for Smart Traffic Vision."""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from smart_traffic.config import Settings, load_settings
from smart_traffic.pipeline import DetectorRegistry, analyze_image, analyze_video
from smart_traffic.schemas import LineConfig
from smart_traffic.visualizer import draw_counting_line

st.set_page_config(
    page_title="Smart Traffic Vision",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_settings() -> Settings:
    return load_settings()


@st.cache_resource
def get_registry() -> DetectorRegistry:
    return DetectorRegistry(get_settings())


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _read_first_frame(video_path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def render_sidebar(settings: Settings) -> tuple[str, float, float]:
    st.sidebar.title("🚦 Smart Traffic Vision")
    cuda_ok = torch.cuda.is_available()
    gpu_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU Mode"
    st.sidebar.caption(f"Thiết bị: **{gpu_label}**")

    available_keys = [k for k, spec in settings.models.items() if spec.exists]
    if not available_keys:
        st.sidebar.error("Không tìm thấy trọng số model nào trong cấu hình.")
        st.stop()

    default_idx = (
        available_keys.index(settings.default_model)
        if settings.default_model in available_keys
        else 0
    )
    model_key = st.sidebar.selectbox(
        "Chọn mô hình nhận diện",
        options=available_keys,
        index=default_idx,
        format_func=lambda k: settings.models[k].display_name,
    )
    conf = st.sidebar.slider("Confidence Threshold", 0.05, 0.90, float(settings.conf), 0.05)
    iou = st.sidebar.slider("NMS IoU Threshold", 0.10, 0.90, float(settings.iou), 0.05)

    st.sidebar.divider()
    st.sidebar.markdown(
        "**5 lớp đối tượng:**\n"
        "- `vehicle` (xe cơ giới)\n"
        "- `pedestrian` (người đi bộ)\n"
        "- `construction` (công trình/vật cản)\n"
        "- `bus` (xe buýt)\n"
        "- `cyclist` (xe đạp/người đi xe đạp)"
    )
    return model_key, conf, iou


def render_image_tab(settings: Settings, registry: DetectorRegistry, model_key: str, conf: float, iou: float) -> None:
    st.subheader("Phân tích Ảnh giao thông")
    col_src, col_sample = st.columns([2, 1])

    with col_src:
        uploaded = st.file_uploader("Tải ảnh CCTV / giao thông (.jpg, .png)", type=["jpg", "jpeg", "png"])

    test_img_dir = settings.dataset_root / "test" / "images"
    sample_files = sorted(test_img_dir.glob("*.jpg"))[:30] if test_img_dir.exists() else []
    with col_sample:
        selected_sample = st.selectbox(
            "Hoặc chọn ảnh mẫu từ tập test",
            options=[None] + sample_files,
            format_func=lambda p: "-- Không chọn --" if p is None else p.name,
        )

    image_bgr: np.ndarray | None = None
    image_name = "image"
    if uploaded is not None:
        buf = np.frombuffer(uploaded.read(), dtype=np.uint8)
        image_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        image_name = Path(uploaded.name).stem
    elif selected_sample is not None:
        image_bgr = cv2.imread(str(selected_sample))
        image_name = selected_sample.stem

    if image_bgr is None:
        st.info("Hãy tải ảnh lên hoặc chọn một ảnh mẫu ở bên phải để bắt đầu nhận diện.")
        return

    annotated_bgr, detections, summary = analyze_image(
        image_bgr, registry=registry, model_key=model_key, conf=conf, iou=iou
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng đối tượng", summary["total_objects"])
    c2.metric("Độ trễ xử lý", f"{summary['latency_ms']} ms")
    c3.metric("Mô hình", summary["model_name"])

    if summary["construction_detected"]:
        st.warning("⚠️ Phát hiện khu vực/vật cản thi công (`construction`) trong khung hình.")
    if summary["high_density_alert"]:
        st.error(f"🚨 Cảnh báo mật độ cao: {summary['total_objects']} đối tượng đồng thời.")

    kcols = st.columns(len(settings.classes))
    for col, cname in zip(kcols, settings.classes, strict=True):
        col.metric(cname.capitalize(), summary["counts_by_class"].get(cname, 0))

    left, right = st.columns(2)
    left.image(_bgr_to_rgb(image_bgr), caption="Ảnh gốc", use_container_width=True)
    right.image(_bgr_to_rgb(annotated_bgr), caption="Kết quả nhận diện", use_container_width=True)

    if detections:
        df = pd.DataFrame([d.to_dict() for d in detections])
        st.dataframe(df, use_container_width=True, hide_index=True)

    dl1, dl2 = st.columns(2)
    ok, enc = cv2.imencode(".jpg", annotated_bgr)
    if ok:
        dl1.download_button(
            "⬇️ Tải ảnh đã gắn nhãn (.jpg)",
            data=enc.tobytes(),
            file_name=f"{image_name}_detected.jpg",
            mime="image/jpeg",
        )
    dl2.download_button(
        "⬇️ Tải kết quả JSON",
        data=json.dumps({"summary": summary, "detections": [d.to_dict() for d in detections]}, indent=2, ensure_ascii=False),
        file_name=f"{image_name}_detections.json",
        mime="application/json",
    )


def render_video_tab(settings: Settings, registry: DetectorRegistry, model_key: str, conf: float, iou: float) -> None:
    st.subheader("Theo dõi & Đếm lưu lượng qua vạch (ByteTrack)")
    src_col, opt_col = st.columns([2, 1])

    with src_col:
        uploaded_vid = st.file_uploader("Tải video MP4/AVI", type=["mp4", "avi", "mov"])
    with opt_col:
        use_sample = st.checkbox(
            "Dùng video mẫu (`traffic_counting_final.mp4`)",
            value=uploaded_vid is None and settings.sample_video.exists(),
        )
        stride = st.selectbox("Sample stride (bỏ qua frame)", [1, 2, 3], index=0)

    video_path: Path | None = None
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    if uploaded_vid is not None:
        temp_dir_obj = tempfile.TemporaryDirectory()
        video_path = Path(temp_dir_obj.name) / uploaded_vid.name
        video_path.write_bytes(uploaded_vid.read())
    elif use_sample and settings.sample_video.exists():
        video_path = settings.sample_video

    if video_path is None:
        st.info("Hãy tải lên một video hoặc chọn dùng video mẫu để cấu hình vạch đếm.")
        return

    st.markdown("#### Cấu hình vạch đếm ảo")
    lc1, lc2, lc3, lc4 = st.columns(4)
    x1_ratio = lc1.slider("X1 (trái → phải)", 0.0, 1.0, 0.10, 0.02)
    y1_ratio = lc2.slider("Y1 (trên → dưới)", 0.0, 1.0, 0.60, 0.02)
    x2_ratio = lc3.slider("X2 (trái → phải)", 0.0, 1.0, 0.90, 0.02)
    y2_ratio = lc4.slider("Y2 (trên → dưới)", 0.0, 1.0, 0.60, 0.02)
    line_cfg = LineConfig(x1_ratio=x1_ratio, y1_ratio=y1_ratio, x2_ratio=x2_ratio, y2_ratio=y2_ratio)

    first_frame = _read_first_frame(video_path)
    if first_frame is not None:
        preview = draw_counting_line(first_frame, line_cfg)
        st.image(_bgr_to_rgb(preview), caption="Xem trước vị trí vạch đếm trên frame đầu tiên", use_container_width=True)

    if st.button("🚀 Bắt đầu phân tích Video", type="primary"):
        out_dir = settings.outputs_dir / "dashboard" / uuid.uuid4().hex[:10]
        pbar = st.progress(0.0, text="Đang khởi tạo pipeline...")

        def _on_progress(cur: int, tot: int) -> None:
            pct = min(1.0, cur / max(tot, 1))
            pbar.progress(pct, text=f"Đang xử lý frame {cur}/{tot} ({pct * 100:.1f}%)")

        summary = analyze_video(
            video_path=video_path,
            output_dir=out_dir,
            registry=registry,
            model_key=model_key,
            conf=conf,
            iou=iou,
            line_config=line_cfg,
            sample_stride=stride,
            progress_cb=_on_progress,
        )
        pbar.progress(1.0, text="Hoàn tất!")
        st.session_state["last_video_summary"] = summary.to_dict()

    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()

    last_summary = st.session_state.get("last_video_summary")
    if not last_summary:
        return

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Tổng qua vạch", last_summary["total_crossings"])
    m2.metric("Chiều IN", last_summary["total_in"])
    m3.metric("Chiều OUT", last_summary["total_out"])
    m4.metric("Quỹ đạo duy nhất", last_summary["unique_tracks"])
    m5.metric("Tốc độ xử lý", f"{last_summary['processing_fps']} FPS")

    for alert in last_summary.get("alerts", []):
        st.warning(f"⚠️ {alert}")

    vid_out = Path(last_summary["output_video_path"])
    if vid_out.exists():
        st.video(str(vid_out))

    c_left, c_right = st.columns(2)
    class_df = pd.DataFrame(
        [
            {
                "Lớp": cname,
                "IN": last_summary["in_by_class"].get(cname, 0),
                "OUT": last_summary["out_by_class"].get(cname, 0),
                "Tổng": last_summary["total_by_class"].get(cname, 0),
            }
            for cname in settings.classes
        ]
    )
    c_left.dataframe(class_df, use_container_width=True, hide_index=True)

    timeline_path = Path(last_summary["timeline_csv_path"])
    if timeline_path.exists():
        tl_df = pd.read_csv(timeline_path)
        if not tl_df.empty:
            fig = px.bar(
                tl_df,
                x="start_sec",
                y=["crossings_in", "crossings_out"],
                title="Lưu lượng qua vạch theo từng mốc 5 giây",
                labels={"start_sec": "Thời gian (giây)", "value": "Số lượt qua vạch"},
                barmode="group",
            )
            c_right.plotly_chart(fig, use_container_width=True)

    d1, d2, d3 = st.columns(3)
    events_path = Path(last_summary["events_csv_path"])
    summary_path = Path(last_summary["summary_json_path"])
    if events_path.exists():
        d1.download_button("⬇️ Tải events.csv", events_path.read_bytes(), file_name="events.csv", mime="text/csv")
    if timeline_path.exists():
        d2.download_button("⬇️ Tải timeline.csv", timeline_path.read_bytes(), file_name="timeline.csv", mime="text/csv")
    if summary_path.exists():
        d3.download_button("⬇️ Tải summary.json", summary_path.read_bytes(), file_name="summary.json", mime="application/json")


def render_benchmark_tab(settings: Settings) -> None:
    st.subheader("So sánh Hiệu năng các Mô hình (tập Test — 970 ảnh)")
    if not settings.benchmark_json.exists():
        st.warning("Chưa có file benchmark (`artifacts/benchmarks/benchmark_results.json`). Hãy chạy `scripts/evaluate.py`.")
        return

    data = json.loads(settings.benchmark_json.read_text(encoding="utf-8"))
    models = data.get("models", {})
    if not models:
        st.info("Chưa có dữ liệu mô hình nào trong benchmark.")
        return

    rows = []
    per_class_rows = []
    for key, m in models.items():
        rows.append(
            {
                "Key": key,
                "Model": m["display_name"],
                "Backend": m["backend"],
                "Device": m["device"],
                "mAP@50": m["mAP50"],
                "mAP@50-95": m["mAP50_95"],
                "Precision": m["macro_precision"],
                "Recall": m["macro_recall"],
                "F1": m["macro_f1"],
                "Latency (ms)": m["latency_ms"],
                "FPS": m["fps"],
                "Size (MB)": m["size_mb"],
            }
        )
        for cname, stats in m.get("per_class", {}).items():
            per_class_rows.append(
                {
                    "Model": m["display_name"],
                    "Class": cname,
                    "AP@50": stats["ap50"],
                    "Precision": stats["precision"],
                    "Recall": stats["recall"],
                    "F1": stats["f1"],
                }
            )

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    fig_tradeoff = px.scatter(
        df,
        x="FPS",
        y="mAP@50",
        size="Size (MB)",
        color="Model",
        text="Model",
        title="Đánh đổi Tốc độ (FPS) vs Độ chính xác (mAP@50)",
    )
    fig_tradeoff.update_traces(textposition="top center")
    c1.plotly_chart(fig_tradeoff, use_container_width=True)

    if per_class_rows:
        pc_df = pd.DataFrame(per_class_rows)
        fig_cls = px.bar(
            pc_df,
            x="Class",
            y="AP@50",
            color="Model",
            barmode="group",
            title="AP@50 theo từng lớp đối tượng",
        )
        c2.plotly_chart(fig_cls, use_container_width=True)


def main() -> None:
    settings = get_settings()
    registry = get_registry()
    model_key, conf, iou = render_sidebar(settings)

    tab1, tab2, tab3 = st.tabs(
        ["🖼️ Phân tích Ảnh", "🎥 Đếm lưu lượng Video", "📊 So sánh Mô hình"]
    )
    with tab1:
        render_image_tab(settings, registry, model_key, conf, iou)
    with tab2:
        render_video_tab(settings, registry, model_key, conf, iou)
    with tab3:
        render_benchmark_tab(settings)


if __name__ == "__main__":
    main()
