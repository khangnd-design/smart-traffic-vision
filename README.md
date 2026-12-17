# Smart Traffic Vision

Smart Traffic Vision phát hiện 5 lớp đối tượng giao thông (`bus`, `construction`, `cyclist`, `pedestrian`, `vehicle`), theo dõi quỹ đạo đa đối tượng bằng ByteTrack và đếm lưu lượng 2 chiều (`IN`/`OUT`) qua vạch ảo, đi kèm REST API (FastAPI) và giao diện Operations Console.

## Bài toán giải quyết

Detector theo từng khung hình chỉ trả về bounding box rời rạc, không đo được hướng di chuyển hay lưu lượng thực tế qua làn đường và dễ đếm trùng khi đối tượng dao động quanh vạch. Hệ thống giải quyết trọn vẹn luồng xử lý từ benchmark đa mô hình trên cùng tập test (`data_chinhthuc/test`) đến tracking theo quỹ đạo, chống đếm lặp khi cắt vạch và cảnh báo sớm vùng thi công hoặc mật độ cao.

## Tính năng chính

- **Suy luận đa mô hình qua `DetectorRegistry`:** Nạp lười (lazy-load) có thread lock cho `yolo11s_pt` (YOLO11s PyTorch), `yolo11s_onnx` (YOLO11s ONNX) và `fasterrcnn` (Faster R-CNN MobileNetV3 Large FPN).
- **Tracking & đếm qua vạch chống rung:** Kết hợp `BYTETracker` với `LineCrossCounter` kiểm tra giao cắt đoạn thẳng (CCW) từ điểm neo đáy giữa bounding box `((x1 + x2) / 2, y2)` và khử trùng lặp theo cặp `(track_id, direction)`.
- **Tổng hợp chỉ số & xuất H.264:** Gom dữ liệu theo chu kỳ 5 giây (`timeline.csv`), ghi log từng lượt qua vạch (`events.csv`), xuất `summary.json`, phát cảnh báo khi có `construction` hoặc khung hình đạt ngưỡng `high_density_threshold=12`, và transcode video sang H.264 (`libx264`, `yuv420p`, `+faststart`) bằng `imageio-ffmpeg` để phát trực tiếp trên trình duyệt.
- **Operations Web Console & FastAPI (`app/web/`, `app/api.py`):** Cung cấp 3 màn hình thao tác gồm **Phân tích Ảnh** (so sánh gốc/nhãn, lọc lớp, tải JPG/JSON), **Lưu lượng Video** (kéo chỉnh vạch đếm trực tiếp trên canvas, theo dõi tiến độ job nền) và **Benchmark Mô hình**, kèm Swagger UI tại `/docs`.

## Kiến trúc hệ thống

```mermaid
flowchart LR
    UI["Web Console / CLI"] --> API["FastAPI (app/api.py)"]
    API --> Reg["DetectorRegistry"]
    Reg --> Tracker["TrafficTracker (ByteTrack)"]
    Tracker --> Counter["LineCrossCounter (IN / OUT)"]
    Counter --> Export["TrafficAnalytics & FFmpeg H.264"]
    Export --> Out["annotated.mp4, events.csv, timeline.csv, summary.json"]
```

## Kết quả Benchmark (`data_chinhthuc/test` — 970 ảnh, `conf=0.25`)

| Model | Backend | Device | mAP@50 | mAP@50-95 | Precision | Recall | F1 | Latency (ms) | FPS | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLO11s (PyTorch)** | yolo | `cuda:0` | **0.7685** | **0.4795** | 0.7641 | 0.6898 | 0.7206 | 30.23 | 33.08 | 18.29 |
| **YOLO11s (ONNX)** | yolo | `cpu` | **0.7685** | **0.4795** | **0.7642** | **0.6899** | **0.7207** | 48.97 | 20.42 | 36.14 |
| Faster R-CNN MobileNetV3 | torchvision | `cuda:0` | 0.4200 | 0.2083 | 0.4501 | 0.4298 | 0.4296 | **18.84** | **53.09** | 72.58 |
| RetinaNet ResNet50 FPN v2 | torchvision | `cuda:0` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 61.92 | 16.15 | 139.31 |

### AP@50 theo từng lớp

| Model | bus | construction | cyclist | pedestrian | vehicle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **YOLO11s (PyTorch)** | **0.8241** | **0.6806** | 0.7190 | **0.7184** | 0.9006 |
| **YOLO11s (ONNX)** | 0.8240 | **0.6806** | **0.7191** | 0.7182 | **0.9007** |
| Faster R-CNN MobileNetV3 | 0.5401 | 0.2979 | 0.3574 | 0.2739 | 0.6304 |
| RetinaNet ResNet50 FPN v2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

- **Chọn `yolo11s_pt` làm mặc định:** Đạt `mAP@50 = 0.7685` ở `33.08 FPS` trên GPU với trọng số gọn `18.29 MB`, vượt xa Faster R-CNN ở các lớp nhỏ/khó như `pedestrian` (0.7184 so với 0.2739) và `construction` (0.6806 so với 0.2979).
- **Dự phòng CPU với `yolo11s_onnx`:** Giữ nguyên độ chính xác (`mAP@50 = 0.7685`) khi chạy hoàn toàn trên CPU ở mức `20.42 FPS`.
- **Loại RetinaNet khỏi cấu hình suy luận:** Trên tập test tại `conf=0.25`, RetinaNet không phát sinh dự đoán hợp lệ (`pred_count = 0`, `mAP@50 = 0.0000`) nên chỉ giữ lại số liệu đối chứng trong `artifacts/benchmarks/benchmark_results.json` và không khai báo trong `configs/default.yaml`.

## API Endpoints chính

| Method & Path | Chức năng |
| :--- | :--- |
| `GET /health` | Kiểm tra trạng thái API, CUDA GPU và các model đã có trọng số |
| `GET /models` | Liệt kê danh sách model, đường dẫn trọng số và benchmark tương ứng |
| `POST /detect/image` | Nhận diện 1 ảnh upload, trả về danh sách bbox, summary và ảnh base64 |
| `POST /analyze/video` | Tạo job nền phân tích video upload hoặc video mẫu (`use_sample=true`) |
| `GET /jobs/{job_id}` | Theo dõi trạng thái, tiến độ phần trăm và `summary`/`timeline` khi hoàn tất |
| `GET /jobs/{job_id}/download/{artifact}` | Tải kết quả `video`, `events`, `timeline` hoặc `summary` |
| `GET /benchmarks` | Trả về JSON benchmark chi tiết từ `artifacts/benchmarks/benchmark_results.json` |
| `POST /video/preview-frame` | Trích frame đầu tiên (JPEG + metadata kích thước/FPS) để dựng UI chỉnh vạch |

## Cài đặt & Chạy nhanh

### Yêu cầu môi trường
- Python >= 3.11 và `uv`
- NVIDIA GPU + CUDA 12.4 nếu huấn luyện hoặc chạy PyTorch trên GPU (CPU có thể chạy `yolo11s_onnx`)

### Cài đặt phụ thuộc
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv\Scripts\python.exe -e .
copy .env.example .env
```

### Khởi chạy Web Console & API
```powershell
# Cách 1: Chạy launcher Windows (tự mở http://localhost:8000; thêm --no-browser nếu chỉ chạy server)
.\start.bat

# Cách 2: Chạy trực tiếp bằng PowerShell
.\scripts\start_api.ps1
```
Truy cập Web Console tại `http://localhost:8000` và Swagger API Docs tại `http://localhost:8000/docs`.

### Chạy CLI (Train / Evaluate / Video Demo)
```powershell
# Huấn luyện lại YOLO11s trên CUDA GPU và export ONNX
.\.venv\Scripts\python.exe scripts\train_yolo.py --epochs 12 --batch 16

# Đánh giá lại các mô hình trên tập test
.\.venv\Scripts\python.exe scripts\evaluate.py

# Phân tích video và xuất H.264 + CSV/JSON
.\.venv\Scripts\python.exe scripts\run_video.py --model yolo11s_pt
```

### Kiểm thử & Lint
```powershell
.\.venv\Scripts\ruff.exe check src app scripts tests
.\.venv\Scripts\pytest.exe -v
```

## Cấu hình môi trường (`.env`)

| Biến | Mặc định (`.env.example`) | Mục đích |
| :--- | :--- | :--- |
| `SMART_TRAFFIC_DEVICE` | `auto` | Thiết bị suy luận (`auto`, `cuda:0`, `cpu`) |
| `SMART_TRAFFIC_DEFAULT_MODEL` | `yolo11s_pt` | Key model mặc định khi suy luận |
| `SMART_TRAFFIC_CONF` | `0.25` | Ngưỡng confidence tối thiểu |
| `SMART_TRAFFIC_IOU` | `0.45` | Ngưỡng NMS IoU |
| `SMART_TRAFFIC_API_URL` | `http://127.0.0.1:8000` | URL base của FastAPI server |
| `TORCH_HOME` | `d:\k4\CPV project\artifacts\cache\torch` | Thư mục cache weights Torchvision |
| `YOLO_CONFIG_DIR` | `d:\k4\CPV project\artifacts\cache\ultralytics` | Thư mục cấu hình/cache Ultralytics |

## Cấu trúc thư mục

| Đường dẫn | Vai trò |
| :--- | :--- |
| `app/` | FastAPI backend (`api.py`) và Operations Web Console (`web/`) |
| `configs/` | Cấu hình dataset 5 lớp (`dataset.yaml`) và model/tracking (`default.yaml`) |
| `src/smart_traffic/` | Core package: `detectors/`, `tracker.py`, `counter.py`, `analytics.py`, `visualizer.py`, `pipeline.py` |
| `scripts/` | CLI train (`train_yolo.py`), benchmark (`evaluate.py`), xử lý video (`run_video.py`) và khởi chạy API |
| `artifacts/benchmarks/` | Số liệu benchmark chuẩn (`benchmark_results.json`, `benchmark_table.md`) |
| `tests/` | Unit test và API integration test (`pytest`) |

## Giới hạn hiện tại & Lưu ý triển khai

- **Trọng số và dataset không nằm trong Git:** `.gitignore` loại trừ `artifacts/models/*.pt|*.onnx|*.pth`, `data_chinhthuc/` và `samples/*.mp4`. Khi clone mới trên máy khác, cần đặt file trọng số vào đúng đường dẫn trong `configs/default.yaml` hoặc train lại bằng `scripts/train_yolo.py` (yêu cầu CUDA GPU).
- **Trạng thái job video lưu trong bộ nhớ:** `POST /analyze/video` chạy xử lý nền qua `threading.Thread` và lưu tiến độ trong `app.state.jobs`; chỉ phù hợp single-process và sẽ mất danh sách job đang chạy nếu restart server.
- **Đếm lại khi mất dấu dài:** `LineCrossCounter` khử trùng lặp theo `(track_id, direction)`; nếu đối tượng bị che khuất lâu khiến ByteTrack cấp `track_id` mới và đối tượng tiếp tục đi qua vạch, hệ thống có thể tính thêm một lượt.
- **Đường dẫn dataset cứng theo máy:** `configs/dataset.yaml` đang trỏ `path: d:/k4/CPV project/data_chinhthuc` (tương tự `TORCH_HOME`/`YOLO_CONFIG_DIR` trong `.env.example`); cần cập nhật lại đường dẫn này khi train trên máy khác.
