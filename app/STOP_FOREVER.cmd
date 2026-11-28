@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\train_forever.py" stop %*
set "TMRL_EXIT=%ERRORLEVEL%"
pause
exit /b %TMRL_EXIT%
