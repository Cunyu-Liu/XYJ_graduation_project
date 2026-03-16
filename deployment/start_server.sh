#!/bin/bash
# =============================================================================
# API Server Startup Script
# Description: Starts the FastAPI server with Gunicorn and Uvicorn workers
# Author: Academic Team
# Date: 2026-03-10
# =============================================================================

set -e  # Exit immediately if a command exits with non-zero status

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Server configuration
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-4}"
LOG_LEVEL="${LOG_LEVEL:-info}"

# Model configuration
MODEL_PATH="${MODEL_PATH:-./outputs/latest/checkpoints/best.pt}"

# -----------------------------------------------------------------------------
# Pre-flight Checks
# -----------------------------------------------------------------------------

echo "==============================================================================="
echo "Construction Safety VLM - API Server"
echo "==============================================================================="
echo "Host: $HOST"
echo "Port: $PORT"
echo "Workers: $WORKERS"
echo "==============================================================================="

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is not installed"
    exit 1
fi

# Check model file
if [ ! -f "$MODEL_PATH" ]; then
    echo "WARNING: Model file not found: $MODEL_PATH"
    echo "Server will start but model loading may fail"
fi

# Check if required packages are installed
python3 -c "import fastapi, uvicorn" 2>/dev/null || {
    echo "ERROR: Required packages not installed. Run: pip install fastapi uvicorn"
    exit 1
}

# -----------------------------------------------------------------------------
# Start Server
# -----------------------------------------------------------------------------

echo ""
echo "Starting server..."
echo ""

# Option 1: Direct Uvicorn (development)
# uvicorn src.api.main:app --host $HOST --port $PORT --reload

# Option 2: Gunicorn with Uvicorn workers (production)
exec gunicorn \
    src.api.main:app \
    --workers $WORKERS \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind $HOST:$PORT \
    --log-level $LOG_LEVEL \
    --access-logfile - \
    --error-logfile - \
    --timeout 120 \
    --keep-alive 5 \
    --graceful-timeout 30 \
    --preload
