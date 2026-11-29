@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo Phone mode: open the http://192.168... address shown below on your phone (same Wi-Fi).
echo If a Windows Firewall popup appears, click Allow.
python app.py --lan
pause
