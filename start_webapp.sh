#!/bin/bash

echo "========================================="
echo "Theft Detection Web Application"
echo "========================================="
echo ""

echo "[1/3] Checking dependencies..."
python3 -c "import flask" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Installing Flask..."
    pip install Flask==2.3.3 Werkzeug==2.3.7
fi

echo "[2/3] Creating directories..."
mkdir -p uploads outputs templates static

echo "[3/3] Starting web server..."
echo ""
echo "========================================="
echo "Server starting on http://localhost:${PORT:-8080}"
echo "========================================="
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python3 app.py
