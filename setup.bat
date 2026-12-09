@echo off
rem One-time setup: private Python environment (.venv) + MuJoCo, NumPy, Pillow.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH". Then run this file again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 ( echo Install failed - check the internet connection and run again. & pause & exit /b 1 )
echo.
echo Running the self-test ...
.venv\Scripts\python.exe app.py --selftest
echo.
echo Setup finished. Double-click run.bat to start.
pause
