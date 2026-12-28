@echo off
rem Roundtable installer for Windows. The steps are in setup\install-windows.ps1.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install-windows.ps1"
set RC=%ERRORLEVEL%
if not defined NO_PAUSE pause
exit /b %RC%
