@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat 2>nul
streamlit run dashboard\app.py
pause
