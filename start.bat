@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.venv\Scripts\python.exe"

set "OPEN_BROWSER=1"
if /I "%~1"=="--no-browser" set "OPEN_BROWSER=0"

if not exist "%PY%" (
    echo [LOI] Khong tim thay moi truong ao tai:
    echo   "%PY%"
    echo Hay cai dat moi truong bang uv truoc khi chay start.bat.
    pause
    exit /b 1
)

set "TORCH_HOME=%ROOT%\artifacts\cache\torch"
set "YOLO_CONFIG_DIR=%ROOT%\artifacts\cache\ultralytics"

echo ==================================================
echo   Smart Traffic Vision - One-Click Launcher
echo ==================================================
echo Thu muc du an: "%ROOT%"
echo.

netstat -ano | findstr /C:":8000 " | findstr /C:"LISTENING" >nul 2>&1
if errorlevel 1 (
    echo [1/2] Dang khoi dong FastAPI Backend - port 8000...
    start "Smart Traffic API 8000" /D "%ROOT%" cmd /k ""%PY%" -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --app-dir "%ROOT%""
) else (
    echo [1/2] FastAPI Backend da chay san tren port 8000.
)

netstat -ano | findstr /C:":8501 " | findstr /C:"LISTENING" >nul 2>&1
if errorlevel 1 (
    echo [2/2] Dang khoi dong Streamlit Dashboard - port 8501...
    start "Smart Traffic Dashboard 8501" /D "%ROOT%" cmd /k ""%PY%" -m streamlit run "%ROOT%\app\dashboard.py" --server.address 127.0.0.1 --server.port 8501 --server.headless true"
) else (
    echo [2/2] Streamlit Dashboard da chay san tren port 8501.
)

set "READY=0"
for /L %%I in (1,1,15) do (
    netstat -ano | findstr /C:":8501 " | findstr /C:"LISTENING" >nul 2>&1
    if not errorlevel 1 (
        set "READY=1"
        goto :server_ready
    )
    timeout /t 1 /nobreak >nul
)

:server_ready
echo.
echo   - Web Dashboard: http://localhost:8501
echo   - API Docs:      http://localhost:8000/docs
echo.
echo (Dong 2 cua so server khi ban muon tat he thong.)

if "%OPEN_BROWSER%"=="1" (
    if "%READY%"=="1" (
        start "" "http://localhost:8501"
    ) else (
        echo [CANH BAO] Dashboard khoi dong lau hon du kien. Hay mo thu cong: http://localhost:8501
    )
)

exit /b 0
