#!/bin/bash

# YouTube Transcript & Summary - Server Startup Script

echo "=========================================="
echo "YouTube Transcript & Summary"
echo "Starting servers..."
echo "=========================================="

# Set environment variables
export TMPDIR=/tmp
export HF_HOME=/tmp/hf_cache
export TRANSFORMERS_CACHE=/tmp/hf_cache
export HF_HUB_CACHE=/tmp/hf_cache
export HF_DATASETS_CACHE=/tmp/hf_cache
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo ""
echo "Environment variables set:"
echo "  TMPDIR=$TMPDIR"
echo "  HF_HOME=$HF_HOME"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo ""

# Check if we're in the right directory
if [ ! -f "streamlit_app.py" ]; then
    echo "ERROR: streamlit_app.py not found!"
    echo "Please run this script from the yt_summary directory:"
    echo "  cd /home/yeblad/Desktop/yt_summary"
    echo "  bash start_servers.sh"
    exit 1
fi

# Check if conda environment is activated
if [ "$CONDA_DEFAULT_ENV" != "yt_summary" ]; then
    echo "ERROR: yt_summary environment not activated!"
    echo "Please activate it first:"
    echo "  conda activate yt_summary"
    echo "  bash start_servers.sh"
    exit 1
fi

echo "✓ Environment: $CONDA_DEFAULT_ENV"
echo "✓ Python: $(which python)"
echo "✓ Directory: $(pwd)"
echo ""

# Ask which server to start
echo "Which server would you like to start?"
echo "  1) FastAPI only"
echo "  2) Streamlit only"
echo "  3) Both (in background)"
echo ""
read -p "Enter choice (1-3): " choice

case $choice in
    1)
        echo ""
        echo "Starting FastAPI server on http://localhost:8000"
        echo "Press Ctrl+C to stop"
        echo ""
        uvicorn api:app --reload --host 0.0.0.0 --port 8000
        ;;
    2)
        echo ""
        echo "Starting Streamlit on http://localhost:8501"
        echo "Press Ctrl+C to stop"
        echo ""
        streamlit run streamlit_app.py
        ;;
    3)
        echo ""
        echo "Starting both servers..."
        echo ""

        # Start FastAPI in background
        echo "Starting FastAPI on http://localhost:8000 ..."
        uvicorn api:app --host 0.0.0.0 --port 8000 > logs/fastapi.log 2>&1 &
        FASTAPI_PID=$!
        echo "  FastAPI PID: $FASTAPI_PID"

        # Wait a moment for FastAPI to start
        sleep 2

        # Start Streamlit in background
        echo "Starting Streamlit on http://localhost:8501 ..."
        streamlit run streamlit_app.py > logs/streamlit.log 2>&1 &
        STREAMLIT_PID=$!
        echo "  Streamlit PID: $STREAMLIT_PID"

        echo ""
        echo "=========================================="
        echo "Both servers started!"
        echo "=========================================="
        echo ""
        echo "URLs:"
        echo "  FastAPI:   http://localhost:8000"
        echo "  API Docs:  http://localhost:8000/docs"
        echo "  Streamlit: http://localhost:8501"
        echo ""
        echo "Logs:"
        echo "  FastAPI:   tail -f logs/fastapi.log"
        echo "  Streamlit: tail -f logs/streamlit.log"
        echo ""
        echo "To stop servers:"
        echo "  kill $FASTAPI_PID $STREAMLIT_PID"
        echo ""
        echo "Saving PIDs to .server_pids for easy cleanup..."
        echo "$FASTAPI_PID" > .server_pids
        echo "$STREAMLIT_PID" >> .server_pids
        ;;
    *)
        echo "Invalid choice"
        exit 1
        ;;
esac
