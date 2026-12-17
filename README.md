# Smart Traffic Vision

Hệ thống nhận diện đa đối tượng giao thông, theo dõi quỹ đạo (**ByteTrack**), đếm lưu lượng qua vạch (**Line Crossing**), phân tích mật độ & cảnh báo sự cố (**FastAPI + Streamlit Dashboard**).

## 1. Tính năng chính
- **Nhận diện 5 lớp giao thông:** `bus`, `construction`, `cyclist`, `pedestrian`, `vehicle` (trên cả ảnh ngày & đêm).
- **Đa mô hình hợp nhất:** Hỗ trợ **YOLO11s (PyTorch)**, **YOLO11s (ONNX)**, **Faster R-CNN MobileNetV3**, và **RetinaNet ResNet50 FPN v2**.
- **Tracking & Đếm lưu lượng qua vạch:** Tích hợp `BYTETracker` + `LineCrossCounter` đếm 2 chiều (`IN` / `OUT`) theo từng lớp, chống đếm trùng khi dao động quanh vạch.
- **Phân tích & Xuất báo cáo:** Xuất video H.264 gắn nhãn, `events.csv`, `timeline.csv` (theo mốc 5s), `summary.json`, kèm cảnh báo vùng thi công (`construction`) và mật độ cao.
- **REST API & Web Dashboard:** Giao diện **Streamlit** (3 tab: Phân tích Ảnh, Đếm lưu lượng Video, So sánh Mô hình) và **FastAPI** với Swagger docs (`/docs`).

---

## 2. Kết quả Benchmark (`data_chinhthuc/test` — 970 ảnh)

| Model | Backend | Device | mAP@50 | mAP@50-95 | Precision | Recall | F1 | Latency (ms) | FPS | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11s (PyTorch)** | yolo | `cuda:0` | **0.7685** | **0.4795** | **0.7641** | **0.6898** | **0.7206** | 30.23 | 33.08 | 18.29 |
| **YOLO11s (ONNX)** | yolo | `cpu` | **0.7685** | **0.4795** | 0.7642 | 0.6899 | 0.7207 | 48.97 | 20.42 | 36.14 |
| Faster R-CNN MobileNetV3 | torchvision | `cuda:0` | 0.4200 | 0.2083 | 0.4501 | 0.4298 | 0.4296 | 18.84 | 53.09 | 72.58 |
| RetinaNet ResNet50 FPN v2 | torchvision | `cuda:0` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 61.92 | 16.15 | 139.31 |

### AP@50 theo từng lớp

| Model | bus | construction | cyclist | pedestrian | vehicle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO11s (PyTorch)** | **0.8241** | **0.6806** | **0.7190** | **0.7184** | **0.9006** |
| **YOLO11s (ONNX)** | 0.8240 | 0.6806 | 0.7191 | 0.7182 | 0.9007 |
| Faster R-CNN MobileNetV3 | 0.5401 | 0.2979 | 0.3574 | 0.2739 | 0.6304 |
| RetinaNet ResNet50 FPN v2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

---

## 3. Cấu trúc dự án

```text
├── app/
│   ├── api.py              # FastAPI REST backend (/health, /models, /detect/image, /analyze/video)
│   └── dashboard.py        # Streamlit Dashboard (3 tabs)
├── configs/
│   ├── dataset.yaml        # Cấu hình dataset 5 lớp
│   └── default.yaml        # Cấu hình model, tracking, threshold
├── scripts/
│   ├── train_yolo.py       # Huấn luyện YOLO11s & export ONNX
│   ├── evaluate.py         # Benchmark thống nhất trên tập test
│   ├── run_video.py        # CLI phân tích video & xuất báo cáo
│   ├── start_api.ps1       # Khởi chạy FastAPI
│   └── start_dashboard.ps1 # Khởi chạy Streamlit Dashboard
├── src/smart_traffic/
│   ├── detectors/          # Unified BaseDetector, YoloDetector, TorchvisionDetector
│   ├── config.py           # Settings & class definitions
│   ├── schemas.py          # Detection, LineConfig, CrossingEvent, VideoAnalyticsSummary
│   ├── metrics.py          # COCO mAP@50, mAP@50-95, Precision/Recall/F1
│   ├── tracker.py          # Ultralytics BYTETracker wrapper
│   ├── counter.py          # Virtual line-crossing counter
│   ├── analytics.py        # Timeline aggregation, alerts & CSV/JSON export
│   ├── visualizer.py       # OpenCV bbox, trails & HUD renderer
│   └── pipeline.py         # DetectorRegistry, analyze_image, analyze_video (H.264)
├── tests/                  # Pytest unit & API integration tests
├── experiments/notebooks/  # Notebooks thử nghiệm ban đầu
├── archive/                # Dữ liệu/lab cũ không thuộc pipeline chính
└── pyproject.toml
```

---

## 4. Hướng dẫn cài đặt & sử dụng

### Cài đặt môi trường (`uv` + Python 3.11)
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .
```

### Chạy Web Console & API
```powershell
# Cách 1 (Nhanh nhất): Nháy đúp file start.bat ở thư mục gốc (hoặc chạy .\start.bat)
# Tự bật FastAPI + Web Operations Console (http://localhost:8000) và mở trình duyệt

# Cách 2: Chạy trực tiếp bằng PowerShell:
.\scripts\start_api.ps1         # Web Console: http://127.0.0.1:8000 | Swagger: http://127.0.0.1:8000/docs
.\scripts\start_dashboard.ps1   # (Tùy chọn) Streamlit legacy UI: http://127.0.0.1:8501
```

### Chạy CLI (Train / Evaluate / Video Demo / Test)
```powershell
# Huấn luyện lại YOLO11s & export ONNX
.\.venv\Scripts\python.exe scripts\train_yolo.py --epochs 12 --batch 16

# Đánh giá tất cả mô hình trên tập test
.\.venv\Scripts\python.exe scripts\evaluate.py

# Phân tích video mẫu & xuất H.264 + CSV/JSON
.\.venv\Scripts\python.exe scripts\run_video.py --model yolo11s_pt

# Chạy kiểm thử & lint
.\.venv\Scripts\ruff.exe check src app scripts tests
.\.venv\Scripts\pytest.exe -v
```
