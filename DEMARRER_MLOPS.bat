@echo off
setlocal
cd /d "%~dp0"
if not exist ".env" copy ".env.example" ".env" >nul
if not exist "mlops-runtime\service\historique" (
    powershell -NoProfile -File "%~dp0scripts\mlops.ps1" -Action Preparer
    if errorlevel 1 exit /b 1
)
docker compose up --build -d --wait --wait-timeout 360
if errorlevel 1 exit /b 1
docker compose ps
