@echo off
chcp 65001 >nul
cd /d "%~dp0"
python voice_changer.py
if errorlevel 1 (
  echo.
  echo The app exited with an error. If this is about missing libraries, first double-click install.bat
  pause
)
