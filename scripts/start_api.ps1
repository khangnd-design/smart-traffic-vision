$root = Split-Path -Parent $PSScriptRoot
$env:TORCH_HOME = "$root\artifacts\cache\torch"
$env:YOLO_CONFIG_DIR = "$root\artifacts\cache\ultralytics"
& "$root\.venv\Scripts\python.exe" -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --app-dir $root
