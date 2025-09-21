#!/bin/bash

# Leduc Hold'em RL - Launch Script

echo "🃏 Starting Leduc Hold'em RL System..."
echo "======================================"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run the setup first:"
    echo "  python3 -m venv venv"
    echo "  source venv/bin/activate"
    echo "  pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Check if packages are installed
echo "📦 Checking dependencies..."
python -c "import streamlit, numpy, pandas" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Dependencies not installed!"
    echo "Installing packages..."
    pip install -r requirements.txt
fi

echo "✅ All dependencies ready!"
echo ""
echo "🚀 Launching Streamlit app..."
echo "   Local URL: http://localhost:8501"
echo ""
echo "🎯 To stop the app, press Ctrl+C"
echo ""

# Launch Streamlit
streamlit run run_app.py