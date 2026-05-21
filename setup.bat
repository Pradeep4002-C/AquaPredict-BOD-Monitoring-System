@echo off
setlocal

set "ROOT_DIR=%~dp0"
set "BACKEND_DIR=%ROOT_DIR%backend"
set "FRONTEND_DIR=%ROOT_DIR%frontend"
set "VENV_DIR=%BACKEND_DIR%\.venv"

echo.
echo AquaPredict setup
echo ==================

where npm >nul 2>nul
if errorlevel 1 (
  echo ERROR: Node.js and npm are required. Install Node.js LTS, then run this script again.
  exit /b 1
)

set "PYTHON_CMD=python"
where python >nul 2>nul
if errorlevel 1 (
  where py >nul 2>nul
  if errorlevel 1 (
    echo ERROR: Python 3 is required. Install Python 3.11 or newer, then run this script again.
    exit /b 1
  )
  set "PYTHON_CMD=py -3"
)

set "PYTHON_EXE="
for /f "delims=" %%P in ('%PYTHON_CMD% -c "import sys; print(sys.executable)" 2^>nul') do set "PYTHON_EXE=%%P"
echo %PYTHON_EXE% | findstr /I "\\msys64\\" >nul
if not errorlevel 1 (
  echo ERROR: MSYS Python was detected at %PYTHON_EXE%.
  echo Please install standard Windows Python 3.11+ from python.org or the Microsoft Store.
  echo Scientific packages such as NumPy and scikit-learn may not install correctly with MSYS Python.
  exit /b 1
)

echo.
echo [1/3] Preparing backend virtual environment...
if not exist "%VENV_DIR%\Scripts\python.exe" if not exist "%VENV_DIR%\bin\python.exe" (
  %PYTHON_CMD% -m venv "%VENV_DIR%"
  if errorlevel 1 (
    echo ERROR: Could not create backend virtual environment.
    exit /b 1
  )
)

if exist "%VENV_DIR%\Scripts\python.exe" set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
if exist "%VENV_DIR%\bin\python.exe" set "VENV_PY=%VENV_DIR%\bin\python.exe"
if not defined VENV_PY (
  echo ERROR: Could not find Python inside backend virtual environment.
  exit /b 1
)

echo.
echo [2/3] Installing backend dependencies...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%VENV_PY%" -m pip install -r "%BACKEND_DIR%\requirements.txt"
if errorlevel 1 exit /b 1

echo.
echo [3/3] Installing frontend dependencies...
pushd "%FRONTEND_DIR%" >nul
if exist package-lock.json (
  call npm ci
) else (
  call npm install
)
if errorlevel 1 (
  popd >nul
  exit /b 1
)
popd >nul

echo.
echo Setup complete.
echo Backend dependencies: backend\.venv
echo Frontend dependencies: frontend\node_modules
echo These folders are ignored by Git.

endlocal
