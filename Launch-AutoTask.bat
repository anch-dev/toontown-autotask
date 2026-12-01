@echo off
setlocal
cd /d "%~dp0"
if not exist "portable_launcher.exe" (
  echo AutoTask launcher was not found.
  echo Extract the complete portable ZIP before launching.
  pause
  exit /b 2
)
"portable_launcher.exe" %*
pause
