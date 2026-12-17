# Benchmark Results (`data_chinhthuc/test`)

| Model | Backend | Device | mAP@50 | mAP@50-95 | Precision | Recall | F1 | Latency (ms) | FPS | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN MobileNetV3 (`fasterrcnn`) | torchvision | cuda:0 | 0.4200 | 0.2083 | 0.4501 | 0.4298 | 0.4296 | 18.84 | 53.09 | 72.58 |
| RetinaNet ResNet50 FPN v2 (`retinanet`) | torchvision | cuda:0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 61.92 | 16.15 | 139.31 |
| YOLO11s (PyTorch) (`yolo11s_pt`) | yolo | cuda:0 | 0.7685 | 0.4795 | 0.7641 | 0.6898 | 0.7206 | 30.23 | 33.08 | 18.29 |
| YOLO11s (ONNX) (`yolo11s_onnx`) | yolo | cpu | 0.7685 | 0.4795 | 0.7642 | 0.6899 | 0.7207 | 48.97 | 20.42 | 36.14 |

## Per-Class AP@50

| Model | bus | construction | cyclist | pedestrian | vehicle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN MobileNetV3 | 0.5401 | 0.2979 | 0.3574 | 0.2739 | 0.6304 |
| RetinaNet ResNet50 FPN v2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| YOLO11s (PyTorch) | 0.8241 | 0.6806 | 0.7190 | 0.7184 | 0.9006 |
| YOLO11s (ONNX) | 0.8240 | 0.6806 | 0.7191 | 0.7182 | 0.9007 |
