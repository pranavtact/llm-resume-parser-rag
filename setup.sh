#!/bin/bash

# Setup script for LLM Function Calling project on macOS/Linux

echo ""
echo "========================================"
echo "LLM Function Calling - Setup"
echo "========================================"
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    echo "Please install Python from https://www.python.org/downloads/"
    exit 1
fi

echo "Step 1: Creating virtual environment..."
python3 -m venv venv

echo "Step 2: Activating virtual environment..."
source venv/bin/activate

echo "Step 3: Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "========================================"
echo "Setup Complete!"
echo "========================================"
echo ""
echo "To activate the environment in the future, run:"
echo "  source venv/bin/activate"
echo ""
echo "To run the quick start demo:"
echo "  python quickstart.py"
echo ""
echo "To run the full demonstration:"
echo "  python demo.py"
echo ""
echo "To run the interactive assistant:"
echo "  python llm_file_assistant.py"
echo ""
