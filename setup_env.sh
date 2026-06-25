#!/bin/bash
# Setup script for Agency Circuit project on Unix-like systems (Linux/Mac)
# Creates a Python virtual environment in the project directory and installs dependencies

echo "========================================"
echo "Agency Circuit Environment Setup"
echo "========================================"

# Check if Python is available
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "ERROR: Python is not installed or not in PATH"
    echo "Please install Python 3.7+ from: https://www.python.org/downloads/"
    exit 1
fi

# Use python3 if available, otherwise python
PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

echo "Using Python command: $PYTHON_CMD"
$PYTHON_CMD --version

echo "Creating Python virtual environment in ./env directory..."
$PYTHON_CMD -m venv env

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to create virtual environment"
    echo "Make sure you have Python 3.3+ installed"
    exit 1
fi

echo ""
echo "Activating virtual environment..."
source env/bin/activate

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate virtual environment"
    exit 1
fi

echo ""
echo "Upgrading pip..."
python -m pip install --upgrade pip

echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo ""
echo "========================================"
echo "Setup completed successfully!"
echo "========================================"
echo ""
echo "To activate the environment in future sessions:"
echo "  source env/bin/activate"
echo ""
echo "To run experiments:"
echo "  python main.py --all"
echo ""
echo "To deactivate the environment:"
echo "  deactivate"
echo ""
