@echo off
rem The front door of the AI Trainer. Everything else is in the app folder.
cd /d "%~dp0app"
call ".\AI Trainer.cmd" %*
