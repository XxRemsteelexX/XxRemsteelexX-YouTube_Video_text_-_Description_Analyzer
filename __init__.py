"""
youtube transcript & live auto-description package

this package provides tools for:
- ingesting youtube videos (captions or audio)
- running asr (whisper/faster-whisper)
- streaming transcript chunks
- generating live rolling summaries
- producing final artifacts (full transcript, summaries, chapters, entities)
- storing results in postgresql with pgvector for semantic search
"""

__version__ = "0.1.0"

from . import ingestion
from . import transcription
from . import summarization
from . import database
from . import api

# re-export key functions for convenience
from .ingestion import ingest_video
from .transcription import stream_transcript, transcribe_audio
from .summarization import generate_live_summary, finalize_summary
from .database import (
    init_db,
    insert_video,
    insert_segment,
    insert_summary,
    insert_artifact,
    search_segments,
)
from .api import create_app

__all__ = [
    "__version__",
    "ingestion",
    "transcription",
    "summarization",
    "database",
    "api",
    # core functions
    "ingest_video",
    "stream_transcript",
    "transcribe_audio",
    "generate_live_summary",
    "finalize_summary",
    "init_db",
    "insert_video",
    "insert_segment",
    "insert_summary",
    "insert_artifact",
    "search_segments",
    "create_app",
]