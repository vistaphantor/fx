@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-vista-desktop.ps1"
if errorlevel 1 (
  echo.
  echo VistaAI FX was not installed. Read the error above, then press a key.
  pause >nul
  exit /b 1
)
