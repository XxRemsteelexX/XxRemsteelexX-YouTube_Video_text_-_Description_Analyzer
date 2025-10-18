# YouTube Video Analyzer

A GPU-accelerated tool for analyzing YouTube videos with multimodal AI. Extracts transcripts, analyzes video frames, and generates comprehensive summaries combining both audio and visual content.

## What It Does

Paste in a YouTube URL and get:
- **Timestamped transcripts** - Whisper transcription with accurate timestamps
- **Video frame analysis** - BLIP image captioning for visual content
- **Smart audio-visual fusion** - Combines audio context with visual captions for better accuracy
- **Comprehensive summaries** - Multimodal summaries that understand both what's said and shown
- **Multiple export formats** - Download as TXT, SRT subtitles, or Markdown

## Features

**Processing**
- Real-time transcript streaming as audio is processed
- GPU-accelerated on NVIDIA cards (falls back to CPU automatically)
- Handles videos of any length
- Smart audio-visual correlation with confidence scoring

**Interface**
- Clean Streamlit web UI
- FastAPI backend with REST endpoints
- Live processing updates via server-sent events
- Searchable transcripts and filterable visual analysis

**Export Options**
- Plain text transcripts with timestamps
- SRT subtitle files for video players
- Markdown reports with full analysis
- JSON data with metadata and confidence scores

## Quick Start

### Requirements
- Python 3.9+ (3.10+ recommended)
- NVIDIA GPU with CUDA 11.7+ for GPU acceleration (optional, works on CPU too)
- Anaconda or Miniconda
- 16GB+ RAM recommended

### Installation

1. **Create environment**
```bash
conda create -n yt_summary python=3.9 -y
conda activate yt_summary
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
conda install cudnn=8 -c conda-forge -y
pip install --force-reinstall ctranslate2==4.4.0
```

3. **Set environment variables** (add to ~/.bashrc for persistence)
```bash
export TMPDIR=/tmp
export HF_HOME=/tmp/hf_cache
export TRANSFORMERS_CACHE=/tmp/hf_cache
export HF_HUB_CACHE=/tmp/hf_cache
export HF_DATASETS_CACHE=/tmp/hf_cache
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

### Running the App

**Easy way** - Use the startup script:
```bash
bash start_servers.sh
# Choose option 3 to start both servers
```

**Manual way**:
```bash
# Terminal 1 - Start API server
uvicorn api:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 - Start Streamlit UI
streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser.

## How It Works

1. **Video Ingestion** - Downloads audio and video from YouTube using yt-dlp
2. **Audio Transcription** - Whisper processes audio on GPU for fast, accurate transcription
3. **Video Analysis** - BLIP analyzes video frames at configurable intervals
4. **Audio-Visual Fusion** - Combines audio context with visual captions using ±3 second windows
5. **Smart Corrections** - Context-aware fixes (e.g., "cup" becomes "microphone" when audio mentions speaking)
6. **Confidence Scoring** - Each visual caption gets a confidence score based on audio alignment

## Performance

Tested on RTX 5090:
- **Average confidence**: 84% with audio-visual fusion
- **Processing speed**: ~20 frames/second for video analysis
- **GPU fallback**: Automatically uses CPU if CUDA unavailable
- **Memory efficient**: Smart GPU memory management for long videos

## API Endpoints

- `POST /process-video` - Start processing a video
- `GET /stream/transcript/{job_id}` - Stream transcript segments
- `GET /stream/summary/{job_id}` - Stream live summaries
- `GET /stream/visual/{job_id}` - Stream visual analysis events
- `GET /result/{job_id}` - Get complete results
- `GET /health` - Health check

Full API docs at http://localhost:8000/docs

## Project Structure

```
yt_summary/
├── api.py                    # FastAPI server with endpoints
├── database.py               # PostgreSQL + pgvector (optional)
├── ingestion.py              # YouTube video download
├── transcription.py          # Whisper audio transcription
├── summarization.py          # BART text summarization
├── video_analysis.py         # BLIP video frame captioning
├── streamlit_app.py          # Web UI
├── requirements.txt          # Python dependencies
├── start_servers.sh          # Easy startup script
├── utils/                    # Utility modules
│   ├── gpu_monitor.py       # GPU memory monitoring
│   └── report_writer.py     # Markdown report generation
├── notebooks/               # Jupyter notebooks for testing
└── tools/                   # Helper scripts
```

## Troubleshooting

**CUDA errors after hibernation** (known RTX 5090 issue):
- Restart your PC to reinitialize CUDA
- App automatically falls back to CPU if GPU unavailable

**ffmpeg not found**:
```bash
conda install -c conda-forge ffmpeg -y
```

**cuDNN errors**:
```bash
conda install cudnn=8 -c conda-forge -y
pip install --force-reinstall ctranslate2==4.4.0
```

**YouTube download fails**:
```bash
pip install --upgrade yt-dlp
```

## Tech Stack

- **Backend**: FastAPI with async processing
- **ML Models**: Whisper (transcription), BLIP (vision), BART (summarization)
- **GPU Acceleration**: PyTorch with CUDA support
- **Frontend**: Streamlit for rapid prototyping
- **Database**: PostgreSQL + pgvector (optional)

## Future Ideas

- Speaker diarization to identify who's talking
- OCR for on-screen text extraction
- Topic timeline visualization
- Semantic search across all processed videos
- React frontend for better UX

## License

MIT
