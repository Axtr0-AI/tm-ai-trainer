@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\train_forever.py" status %*
set "TMRL_EXIT=%ERRORLEVEL%"
pause
exit /b %TMRL_EXIT%
