@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat 2>nul
python main.py run_all
pause
