@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONPATH=src;."
set "HF_HUB_OFFLINE=1"
set "OMP_NUM_THREADS=2"
git branch --show-current | findstr /x /c:"feature/lexindia-temporal" >nul
if errorlevel 1 (
    echo Open the feature/lexindia-temporal branch first.
    exit /b 1
)
git diff --quiet HEAD --
if errorlevel 1 (
    echo Save your tracked changes before updating. No files were reset.
    exit /b 1
)
git pull --ff-only origin feature/lexindia-temporal || exit /b 1
git log -1 --oneline
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || exit /b 1
call npm --prefix frontend ci || exit /b 1
"%PY%" -m pytest tests -q || exit /b 1
call npm --prefix frontend run build || exit /b 1
call npm --prefix frontend run lint || exit /b 1
"%PY%" scripts\check_ollama.py || exit /b 1
call run-local.cmd
