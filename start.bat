@echo off
rem Double-click to start AnomalyVision RCA and open it in the browser (http://localhost:8000).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
pause
