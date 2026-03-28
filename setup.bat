@echo off
REM Setup script for LLM Function Calling project on Windows

echo.
echo ========================================
echo LLM Function Calling - Setup
echo ========================================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation
    exit /b 1
)

echo Step 1: Creating virtual environment...
python -m venv venv

echo Step 2: Activating virtual environment...
call venv\Scripts\activate.bat

echo Step 3: Installing dependencies...
pip install -r requirements.txt

echo.
echo ========================================
echo Setup Complete!
echo ========================================
echo.
echo To activate the environment in the future, run:
echo   venv\Scripts\activate.bat
echo.
echo To run the quick start demo:
echo   python quickstart.py
echo.
echo To run the full demonstration:
echo   python demo.py
echo.
echo To run the interactive assistant:
echo   python llm_file_assistant.py
echo.

pause
