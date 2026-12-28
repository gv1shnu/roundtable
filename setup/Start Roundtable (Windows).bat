@echo off
cd /d "%~dp0"
if not exist "runtime\python\python.exe" (
  echo Run "Install Roundtable (Windows).bat" first.
  pause
  exit /b 1
)
set PYTHONNOUSERSITE=1
"runtime\python\python.exe" run.py
pause
