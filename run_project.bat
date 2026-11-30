@echo off
set "SCRIPT_DIR=%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT_DIR%scripts\run_project.ps1"
if errorlevel 1 (
  echo.
  echo Project could not start. Read the message above for the fix.
  pause
)
