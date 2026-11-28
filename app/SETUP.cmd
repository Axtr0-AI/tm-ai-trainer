@echo off
rem Sets this folder up for training. It fetches the folder's own copy of Python (so no
rem Python has to be installed on the PC), makes the folder's Python environment (.venv),
rem installs the packages the trainer needs into it, and looks at the PC (graphics card,
rem cores, TICK). It changes nothing outside this folder and needs no administrator rights.
rem
rem The Python it fetches is one fixed build, and the file is checked against the
rem fingerprint written below before it is unpacked. To use a Python that is already on
rem the PC instead, set TMRL_SYSTEM_PYTHON=1 before running this file.
setlocal EnableExtensions
cd /d "%~dp0"
title AI trainer setup

set "PY_VERSION=3.12.16"
set "PY_FROM=github.com/astral-sh/python-build-standalone"
set "PY_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261110/cpython-3.12.16%%2B20261110-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "PY_SHA256=355ee61b8207b91574491b1c6dc9b0ebb4408fc56bfafe498f3ef439314b52dc"
set "SYS=%SystemRoot%\System32"

rem "SETUP.cmd --python-only" (AI Trainer.cmd uses it) only puts the folder's own
rem Python in place: it makes no environment, installs nothing and waits for no key.
set "ONLY_PYTHON="
if /i "%~1"=="--python-only" set "ONLY_PYTHON=1"
if defined ONLY_PYTHON goto want_python

rem An environment is used again only if its Python starts and has pip. One whose making
rem was cut short has no pip, and one in a folder that was moved points to a Python that
rem is no longer there: such a .venv is deleted here and made again below.
if not exist ".venv\Scripts\python.exe" goto want_python
".venv\Scripts\python.exe" -I -c "import pip" >nul 2>nul
if "%ERRORLEVEL%"=="0" goto have_venv
echo This folder's Python environment ^(.venv^) does not work ^(its making was cut short, or
echo the folder was moved^), so it is made again ...
rmdir /s /q ".venv"
if exist ".venv" (
  echo The old .venv folder could not be deleted ^(a program may still be using it^).
  echo Close the AI Trainer window and the control panel, delete the .venv folder here,
  echo then run SETUP.cmd again.
  echo.
  pause
  exit /b 1
)
:want_python
if exist ".python\python\python.exe" goto own_python
if defined TMRL_SYSTEM_PYTHON goto system_python
if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto system_python
if not exist "%SYS%\curl.exe" goto system_python
if not exist "%SYS%\tar.exe" goto system_python
if not exist "%SYS%\certutil.exe" goto system_python

echo Fetching this folder's own Python %PY_VERSION% ^(22 MB, from %PY_FROM%^) ...
if not exist ".python" mkdir ".python"
"%SYS%\curl.exe" -L --fail --silent --show-error --retry 2 -o ".python\python.tar.gz" "%PY_URL%"
if errorlevel 1 goto fetch_failed
"%SYS%\certutil.exe" -hashfile ".python\python.tar.gz" SHA256 | "%SYS%\findstr.exe" /i /x /c:"%PY_SHA256%" >nul
if errorlevel 1 (
  echo The file that arrived is not the one expected ^(its fingerprint differs^), so it was deleted.
  del ".python\python.tar.gz"
  goto fetch_failed
)
"%SYS%\tar.exe" -xf ".python\python.tar.gz" -C ".python"
if errorlevel 1 goto fetch_failed
del ".python\python.tar.gz"
if exist ".python\python\python.exe" goto own_python

:fetch_failed
echo Python could not be fetched automatically.
if defined ONLY_PYTHON exit /b 1
echo Looking for a Python that is already on this PC ...

:system_python
if defined ONLY_PYTHON exit /b 1
set "PY="
where py >nul 2>nul && set "PY=py -3.12"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo No Python was found on this PC either.
  echo Check the internet connection and run SETUP.cmd again, or install Python 3.12 from
  echo https://www.python.org/downloads/ and run SETUP.cmd again.
  echo.
  pause
  exit /b 1
)
echo Making this folder's own Python environment ^(.venv^) ...
%PY% -m venv .venv
if errorlevel 1 (
  if "%PY%"=="py -3.12" (
    echo Python 3.12 is not installed; trying the newest Python on this PC ...
    py -m venv .venv
  )
)
goto check_venv

:own_python
if defined ONLY_PYTHON exit /b 0
echo Making this folder's own Python environment ^(.venv^) ...
".python\python\python.exe" -m venv .venv

:check_venv
if not exist ".venv\Scripts\python.exe" (
  echo The environment could not be made. The lines above say why.
  echo.
  pause
  exit /b 1
)

:have_venv
".venv\Scripts\python.exe" "tools\pc_setup.py" %*
set "CODE=%ERRORLEVEL%"
echo.
pause
exit /b %CODE%
