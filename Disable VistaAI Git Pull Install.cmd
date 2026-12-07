@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\enable-vista-git-pull.ps1" -RepoRoot "%~dp0." -Disable
pause
