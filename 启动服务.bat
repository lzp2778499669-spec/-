@echo off
chcp 65001 >nul
title 材质替换服务 - 保持此窗口打开
cd /d "C:\Users\LINZHANPENG\WorkBuddy\2026-11-19-09-14-48\fabric_fill_local"

echo ============================================
echo   材质替换本地服务  http://127.0.0.1:8770/
echo   保持此窗口打开即服务运行；关闭窗口=停止服务
echo ============================================
echo.

:loop
"C:\Users\LINZHANPENG\AppData\Local\Programs\Python\Python311\python.exe" -u server.py
echo.
echo [服务已退出] 3 秒后自动重启…（按 Ctrl+C 彻底停止）
timeout /t 3 >nul
goto loop
