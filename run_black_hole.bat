@echo off
rem Double-click to launch the black hole simulator.
cd /d "%~dp0"
".venv\Scripts\python.exe" black_hole.py
if errorlevel 1 pause
