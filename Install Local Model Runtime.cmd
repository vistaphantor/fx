@echo off
setlocal
echo This optional install downloads PyTorch for CPU from the official PyTorch package index.
echo The desktop app works without this, but chatting with a model requires it.
choice /M "Install the local model runtime"
if errorlevel 2 exit /b 0
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-vista-desktop.ps1" -WithModelRuntime
if errorlevel 1 (
  echo.
  echo Model runtime setup did not finish. Read the error above, then press a key.
  pause >nul
  exit /b 1
)
