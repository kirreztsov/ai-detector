@echo off
rem Starts AI Detector and opens it in your browser. Close the browser tab when done:
rem the checker stops by itself about a minute later.
cd /d "%~dp0"
start "" "%~dp0python\pythonw.exe" -I -B "%~dp0engine\launcher.py"
