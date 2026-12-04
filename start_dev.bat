@echo off
setlocal
cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example. Review its settings before deployment.
)

if not exist "backend\app\main.py" (
    echo Backend scaffold is not implemented yet. Complete the backend task first.
    exit /b 1
)
if not exist "frontend\package.json" (
    echo Frontend scaffold is not implemented yet. Complete the frontend task first.
    exit /b 1
)

start "Skin AI Backend" /D "%~dp0backend" cmd /k "python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
start "Skin AI Frontend" /D "%~dp0frontend" cmd /k "npm run dev -- --host 127.0.0.1"
endlocal
