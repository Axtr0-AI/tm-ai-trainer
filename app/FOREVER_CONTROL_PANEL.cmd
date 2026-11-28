@echo off
rem Opens the forever-training control panel (no console window stays open).
cd /d "%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0tools\forever_control_panel.py" %*
