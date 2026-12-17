$root = Split-Path -Parent $PSScriptRoot
$env:TORCH_HOME = "$root\artifacts\cache\torch"
$env:YOLO_CONFIG_DIR = "$root\artifacts\cache\ultralytics"
& "$root\.venv\Scripts\python.exe" -m streamlit run "$root\app\dashboard.py" --server.address 127.0.0.1 --server.port 8501 --server.headless true
