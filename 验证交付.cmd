@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" tools\verify_delivery.py --test
set "RESULT=%ERRORLEVEL%"
if not "%~1"=="--no-pause" pause
exit /b %RESULT%
