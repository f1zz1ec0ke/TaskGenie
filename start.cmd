@echo off
rem TaskGenie launcher: double-click to start TaskGenie and open its web UI.
rem From a prompt: start.cmd [start|update|stop|logs|link] [-NoBrowser]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
exit /b %errorlevel%
