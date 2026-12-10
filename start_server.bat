@echo off
chcp 65001 >nul
title AI Anti-Fraud SMS System
echo ========================================
echo   AI Anti-Fraud SMS Interception System
echo ========================================
echo.
echo Starting FastAPI server...
echo Local:    http://127.0.0.1:8080
echo Network:  http://10.36.23.84:8080
echo.
echo Press Ctrl+C to stop the server.
echo ========================================
echo.
cd /d D:\capstone\Project
.\venv\Scripts\python.exe app.py
pause
