@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "from src.a_model import validate_models; validate_models()"
if errorlevel 1 (
  echo Check README.md for dependencies and model weights.
  pause
  exit /b 1
)
"%PY%" app.py
if errorlevel 1 pause
