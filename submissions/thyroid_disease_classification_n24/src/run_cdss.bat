@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Khong tim thay Python trong .venv: "%PYTHON_EXE%"
    echo Vui long tao va cai dat moi truong .venv truoc khi chay Thyroid-CDSS.
    pause
    exit /b 1
)

if not exist "%~dp0backend_api\run.py" (
    echo [ERROR] Khong tim thay backend_api\run.py.
    pause
    exit /b 1
)

if not exist "%~dp0frontend_v2\index.html" (
    echo [ERROR] Khong tim thay frontend_v2\index.html.
    pause
    exit /b 1
)

rem Ep che do offline cho HuggingFace/Transformers de load all-MiniLM-L6-v2 cuc bo tuc thi
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"

echo ============================================================
echo   THYROID-CDSS v2 — KHOI CHAY HE THONG CUC BO (LOCAL)
echo ============================================================
echo [1/3] Dang khoi dong FastAPI Backend (http://127.0.0.1:8000)...
start "Thyroid-CDSS FastAPI Backend (8000)" "%PYTHON_EXE%" -m backend_api.run

echo [2/3] Dang cho Backend san sang (/api/v1/health)...
set /a RETRIES=0
:wait_backend
set /a RETRIES+=1
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/v1/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if %ERRORLEVEL%==0 goto backend_ready
if %RETRIES% GEQ 20 (
    echo [WARN] Backend chua phan hoi sau 40 giay. Kiem tra cua so "Thyroid-CDSS FastAPI Backend (8000)" de xem log.
    goto start_frontend
)
timeout /t 2 /nobreak >nul
goto wait_backend

:backend_ready
echo [OK] FastAPI Backend da san sang tai http://127.0.0.1:8000

:start_frontend
echo [3/3] Dang mo Giao dien Thyroid-CDSS (http://127.0.0.1:8000)...
timeout /t 1 /nobreak >nul
start "" "http://127.0.0.1:8000"

echo.
echo ============================================================
echo   HE THONG DA KHOI CHAY THANH CONG:
echo   - Giao dien CDSS & API: http://127.0.0.1:8000
echo   - Health Check        : http://127.0.0.1:8000/api/v1/health
echo   - OpenAPI / Swagger   : http://127.0.0.1:8000/docs
echo   - Gemini Cloud LLM    : Hoat dong thong qua GEMINI_API_KEY
echo ============================================================
echo Dong cua so terminal Backend khi muon dung he thong.
exit /b 0
