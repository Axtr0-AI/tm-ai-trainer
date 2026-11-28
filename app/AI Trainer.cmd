@echo off
rem The front door: opens the AI Trainer window (tools\starter.py). From that window the
rem folder is set up, TICK and the control panel are started, and the trainer is updated.
rem
rem The first time, this file gets the folder's own Python: SETUP.cmd --python-only fetches
rem one fixed build and checks it against its fingerprint before unpacking it. Nothing else
rem is installed until "Set up this PC" is clicked in the window. Later starts open the
rem window straight away. No console window stays open.
setlocal EnableExtensions
cd /d "%~dp0"
title AI Trainer

set "RUN=.python\python\pythonw.exe"
if exist "%RUN%" goto open
rem A folder that was set up with a Python of the PC has no .python, but an environment.
set "RUN=.venv\Scripts\pythonw.exe"
if exist "%RUN%" goto open

echo AI Trainer: first start in this folder.
call ".\SETUP.cmd" --python-only
set "RUN=.python\python\pythonw.exe"
if exist "%RUN%" goto open

echo.
echo This folder's own Python is not there, so the AI Trainer window cannot open.
echo Check the internet connection and start this file again.
echo Or run SETUP.cmd once: it can use a Python that is already on this PC.
echo.
pause
exit /b 1

:open
start "" "%RUN%" "tools\starter.py" %*
exit /b 0
