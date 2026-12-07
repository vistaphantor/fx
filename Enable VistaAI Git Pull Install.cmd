@echo off
setlocal
echo This checkout will install and update VistaAI FX when main is pulled.
echo Only the official vistaphantor/fx origin is allowed. It never starts the bot.
choice /M "Enable automatic desktop updates from this checkout"
if errorlevel 2 exit /b 0
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\enable-vista-git-pull.ps1" -RepoRoot "%~dp0."
if errorlevel 1 (
  echo.
  echo Automatic desktop updates were not enabled. Read the error above.
  pause >nul
  exit /b 1
)
