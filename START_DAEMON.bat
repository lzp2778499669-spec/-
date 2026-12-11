@echo off
chcp 65001 >nul
REM Start fabric_fill_local service as a detached, standalone process.
REM It will NOT be killed when this window closes.
cd /d "C:\Users\LINZHANPENG\WorkBuddy\2026-11-19-09-14-48\fabric_fill_local"
"C:\Users\LINZHANPENG\AppData\Local\Programs\Python\Python311\python.exe" _launcher_detached.py
echo.
echo Service launched. Check http://127.0.0.1:8770/api/gen/health
timeout /t 3 >nul
