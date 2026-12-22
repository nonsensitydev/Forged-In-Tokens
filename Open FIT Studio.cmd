@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo FIT is not installed yet. Run install.bat first.
  pause
  exit /b 1
)
if not exist "ui\dist\index.html" (
  echo Studio UI is not built yet. Run install.bat or run: cd ui ^&^& npm ci ^&^& npm run build
  pause
  exit /b 1
)
if not "%~1"=="" (
  ".venv\Scripts\python.exe" -m fit.cli studio --project "%~1"
) else if defined FIT_PROJECTS_ROOT (
  ".venv\Scripts\python.exe" -m fit.cli studio --projects-root "%FIT_PROJECTS_ROOT%"
) else (
  ".venv\Scripts\python.exe" -m fit.cli studio
)
if errorlevel 1 pause
