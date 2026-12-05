@echo off
rem Stops TaskGenie (sessions are kept; start.cmd starts it again).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" stop %*
exit /b %errorlevel%
