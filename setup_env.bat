@echo off
REM Setup script for Agency Circuit project on Windows
REM Creates a Python virtual environment in the project directory and installs dependencies

echo ========================================
echo Agency Circuit Environment Setup
echo ========================================

REM Check if Python is available
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.7+ from: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Creating Python virtual environment in ./env directory...
python -m venv env

if %errorlevel% neq 0 (
    echo ERROR: Failed to create virtual environment
    echo Make sure you have Python 3.3+ installed
    pause
    exit /b 1
)

echo.
echo Activating virtual environment...
call env\Scripts\activate.bat

if %errorlevel% neq 0 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo.
echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing Python dependencies...
pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo To activate the environment in future sessions:
echo   env\Scripts\activate
echo.
echo To run experiments:
echo   python main.py --all
echo.
echo To deactivate the environment:
echo   deactivate
echo.
pause
