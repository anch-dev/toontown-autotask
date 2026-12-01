@echo off
setlocal
cd /d "%~dp0"
if not exist "ToontownAutoTask\navigate_mission.exe" if exist "navigate_mission.exe" goto direct
if exist "ToontownAutoTask\navigate_mission.exe" (
  cd /d "%~dp0ToontownAutoTask"
)
:direct
if not exist "navigate_mission.exe" (
  echo AutoTask executable was not found.
  echo Extract the complete portable ZIP before launching.
  pause
  exit /b 2
)
if not exist "tools\portable_launcher.exe" (
  echo Release launcher is missing. See INSTALL-WINDOWS.md.
  pause
  exit /b 2
)
"tools\portable_launcher.exe" %*
pause
