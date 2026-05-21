@echo off
setlocal

set "ROOT_DIR=%~dp0"
set "BACKEND_DIR=%ROOT_DIR%backend"
set "FRONTEND_DIR=%ROOT_DIR%frontend"
set "VENV_DIR=%BACKEND_DIR%\.venv"

echo.
echo Starting AquaPredict
echo ====================

call "%ROOT_DIR%setup.bat"
if errorlevel 1 (
  echo.
  echo Setup failed. Fix the error above, then run start.bat again.
  exit /b 1
)

if exist "%VENV_DIR%\Scripts\python.exe" set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
if exist "%VENV_DIR%\bin\python.exe" set "VENV_PY=%VENV_DIR%\bin\python.exe"
if not defined VENV_PY (
  echo ERROR: Could not find Python inside backend virtual environment.
  exit /b 1
)

echo.
echo Launching backend API on http://127.0.0.1:5000
start "AquaPredict Backend" cmd /k "cd /d ""%BACKEND_DIR%"" && ""%VENV_PY%"" app.py"

echo Launching frontend dashboard on http://127.0.0.1:5173
start "AquaPredict Frontend" cmd /k "cd /d ""%FRONTEND_DIR%"" && npm run dev"

echo.
echo AquaPredict is starting in two new terminal windows.
echo Open http://127.0.0.1:5173 after Vite prints the local URL.

endlocal
