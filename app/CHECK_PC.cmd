@echo off
rem Looks at this PC and at what SETUP.cmd installed. Installs and changes nothing.
setlocal
cd /d "%~dp0"
title AI trainer: PC check
if not exist ".venv\Scripts\python.exe" (
  echo This folder is not set up yet. Run SETUP.cmd first.
  echo.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "tools\pc_setup.py" --check %*
echo.
pause
