@echo off
rem Links this PC to the AI Training Panel website and keeps it linked while this window
rem is open. The first time it shows a code to type on the website (My PCs - Link a PC).
rem It connects out to the website; nothing on this PC is opened to the internet.
cd /d "%~dp0"
title AI Training Panel helper
"%~dp0.venv\Scripts\python.exe" "%~dp0tools\panel_link.py" --site https://tm-ai-panel.trainingdesk-dcb272.workers.dev %*
echo.
pause
