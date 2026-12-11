@echo off
setlocal
cd /d "%~dp0"
py.exe -3.12 -V >nul 2>&1
if errorlevel 1 (
  echo Python 3.12 is required. Install it from https://www.python.org/downloads/ and rerun this installer.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py.exe -3.12 -m venv .venv
if errorlevel 1 (echo Could not create Python environment. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade "pip<27" "huggingface_hub[hf_xet]==1.33.0"
if errorlevel 1 (echo Failed to prepare installer dependencies. & pause & exit /b 1)
".venv\Scripts\python.exe" src\install.py
if errorlevel 1 (echo Installation did not complete; please read the error above. & pause & exit /b 1)
echo Installation complete. Run Start-Captioner.bat.
pause

