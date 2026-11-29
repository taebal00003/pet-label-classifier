@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo Starting PET label app... browser will open soon. (close this window to stop)
python app.py
pause
