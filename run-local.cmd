@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    echo Create the Python environment and install requirements.txt first. See docs\PRC3.md.
    exit /b 1
)
if /I "%~1"=="semantic" (
    ".venv\Scripts\python.exe" -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir='.venv/minilm', allow_patterns=['*.json','vocab.txt','model.safetensors'])"
    if errorlevel 1 exit /b 1
    set "LEXINDIA_ENCODER=%CD%\.venv\minilm"
)
if not exist frontend\node_modules\.bin\vite.cmd (
    call npm --prefix frontend ci
    if errorlevel 1 exit /b 1
)
start "LexIndia Backend" cmd /k ".venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8001"
".venv\Scripts\python.exe" scripts\wait_for_api.py
if errorlevel 1 exit /b 1
cd frontend
call npm run dev -- --open
