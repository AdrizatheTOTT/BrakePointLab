@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: setting up ...
  call setup.bat
)
.venv\Scripts\python.exe app.py %*
if errorlevel 1 pause
