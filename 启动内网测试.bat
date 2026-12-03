@echo off
chcp 65001 >nul
title Fabric Fill - LAN Test Server
cd /d "C:\Users\LINZHANPENG\WorkBuddy\2026-11-19-09-14-48\fabric_fill_local"

REM Clear proxy so LAN / internal endpoints connect directly
set NO_PROXY=*
set no_proxy=*
set HTTP_PROXY=
set HTTPS_PROXY=
set http_proxy=
set https_proxy=
set ALL_PROXY=
set all_proxy=

echo ============================================
echo  Fabric Fill - LAN Test Server
echo  Local:  http://127.0.0.1:8770
echo  LAN:    http://192.168.6.62:8770
echo  Press Ctrl+C to stop
echo ============================================
echo.

"D:\ComfyUI\python_embeded\python.exe" -u _start_server.py

pause
