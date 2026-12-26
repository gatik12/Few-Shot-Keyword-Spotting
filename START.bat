@echo off
rem Double-click to start everything and open the dashboard.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Deployment\START.ps1"
echo.
echo Leave this window open while you use the app. Close it when you are done.
pause
