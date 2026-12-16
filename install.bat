@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Installing free local voice-changer dependencies (numpy + sounddevice)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo ERROR: installation failed. Make sure Python 3.10+ is installed and try again.
  pause
  exit /b 1
)
echo.
echo Done! Now double-click run.bat
pause
