@echo off
rem Builds dist\BrakePointLab\BrakePointLab.exe - a folder you can copy to any Windows PC (no Python needed there).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe call setup.bat
.venv\Scripts\python.exe -m pip install pyinstaller
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --name BrakePointLab --console --add-data "ui;ui" --collect-all mujoco --collect-all glfw --collect-submodules OpenGL app.py
if errorlevel 1 ( echo Build failed. & pause & exit /b 1 )
echo.
echo Done: dist\BrakePointLab\BrakePointLab.exe
pause
