@echo off
rem Looks for a new version of the trainer and, after asking, downloads it, checks it and
rem puts it in place. Your runs, your maps and this PC's setup are kept, and the old code
rem is kept as a backup in the folder .update. Stop training first.
rem
rem   UPDATE.cmd            look, and update after asking
rem   UPDATE.cmd check      only look; changes nothing
rem   UPDATE.cmd rollback   put the version from before the last update back
rem
rem The line that starts Python is one line on purpose: an update may replace this very
rem file while it runs, and after that line nothing more is read from the file.
setlocal
cd /d "%~dp0"
title AI trainer update
if not exist ".venv\Scripts\python.exe" goto not_set_up
".venv\Scripts\python.exe" "tools\update.py" %* & echo. & pause & exit /b
:not_set_up
echo This folder is not set up yet. Run SETUP.cmd first.
echo.
pause
exit /b 1
