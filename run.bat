@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1

if exist ".venv\ready.txt" goto start

set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=py -3"
if not defined PY python -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=python"
if not defined PY goto nopython

echo First run: installing libraries, please wait a few minutes...
%PY% -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt || goto fail
echo ok> ".venv\ready.txt"

:start
".venv\Scripts\python.exe" -m temple_helper %*
if errorlevel 1 pause
exit /b

:nopython
echo Python 3.10 or newer is required: https://www.python.org/downloads/
echo Tick "Add python.exe to PATH" in the installer, then run this file again.
pause
exit /b 1

:fail
echo Installation failed. Check the internet connection and run this file again.
pause
exit /b 1
