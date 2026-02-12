"""
api module

this module provides fastapi endpoints for the youtube transcript/summary service
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional, Generator
import asyncio
import uuid
from ingestion import ingest_video
from transcription import stream_transcript
from summarization import generate_live_summary, finalize_summary, fuse_audio_visual
from video_analysis import VideoAnalysisService
# Database imports with error handling
import os
DB_AVAILABLE = bool(os.getenv("DATABASE_URL"))
print(f"Database mode: {'enabled' if DB_AVAILABLE else 'disabled (no DATABASE_URL)'}") 

if DB_AVAILABLE:
    try:
        from database import insert_video as _insert_video, insert_segment as _insert_segment
        from database import insert_summary as _insert_summary, insert_artifact as _insert_artifact
        # Wrap with connection string
        def insert_video(video_info): return _insert_video(video_info, os.getenv("DATABASE_URL"))
        def insert_segment(video_id, segment): return _insert_segment(video_id, segment, os.getenv("DATABASE_URL"))
        def insert_summary(video_id, summary): return _insert_summary(video_id, summary, os.getenv("DATABASE_URL")) 
        def insert_artifact(video_id, artifact_type, content): return _insert_artifact(video_id, artifact_type, content, os.getenv("DATABASE_URL"))
    except Exception as e:
        print(f"Database import failed: {e}")
        DB_AVAILABLE = False
        
if not DB_AVAILABLE:
    # Create stub functions for testing
    print("Using database-free mode - data will not be persisted")
    def insert_video(video_info): 
        print(f"[NO-DB] Would insert video: {video_info.get('title', 'Unknown')}"); return True
    def insert_segment(video_id, segment): 
        print(f"[NO-DB] Would insert segment for {video_id}"); return True 
    def insert_summary(video_id, summary): 
        print(f"[NO-DB] Would insert summary for {video_id}"); return True
    def insert_artifact(video_id, artifact_type, content): 
        print(f"[NO-DB] Would insert {artifact_type} artifact for {video_id}"); return True


app = FastAPI(title="youtube transcript & summary api")

# add cors middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# pydantic models
class VideoUrl(BaseModel):
    url: str
    mode: str = "full_analysis"  # "transcript_only" or "full_analysis"


class TranscriptSegment(BaseModel):
    start: float
    end: float
    text: str


class LiveSummary(BaseModel):
    up_to_sec: float
    summary_short: str


class FinalSummary(BaseModel):
    summary_short: str
    summary_long: str


class ProcessResult(BaseModel):
    video_id: str
    title: str
    status: str


# in-memory storage for streaming data (in production, use redis or similar)
streaming_data = {}


@app.post("/process-video", response_model=ProcessResult)
async def process_video(video_url: VideoUrl, background_tasks: BackgroundTasks):
    """
    initiate video processing in the background
    
    args:
        video_url: youtube video url
        
    returns:
        process result with video id and status
    """
    # generate a unique id for this processing job
    job_id = str(uuid.uuid4())
    
    # run processing in the background
    background_tasks.add_task(process_video_background, video_url.url, job_id, video_url.mode)

    return ProcessResult(
        video_id=job_id,
        title="processing started",
        status="processing"
    )


async def process_video_background(url: str, job_id: str, mode: str = "full_analysis"):
    """
    background task to process the video

    args:
        url: youtube video url
        job_id: unique job identifier
        mode: processing mode - "transcript_only" or "full_analysis"
    """
    try:
        # initialize storage for this job
        streaming_data[job_id] = {
            "transcript_segments": [],
            "live_summaries": [],
            "status": "processing",
            "video_info": {}
        }

        # step 1: ingest video (skip video download for transcript-only mode)
        need_video = (mode == "full_analysis")
        video_info = ingest_video(url, download_video_file=need_video)
        if not video_info:
            streaming_data[job_id]["status"] = "failed"
            return

        # store video info and mode for later retrieval
        streaming_data[job_id]["video_info"] = video_info
        streaming_data[job_id]["mode"] = mode

        # save video info to database
        insert_video(video_info)

        # step 2: transcribe audio
        audio_path = video_info["audio_path"]
        segments = []

        # stream transcription
        for segment in stream_transcript(audio_path):
            segments.append(segment)
            streaming_data[job_id]["transcript_segments"].append(segment)

            # save segment to database
            insert_segment(video_info["id"], segment)

            # generate live summary every 5 segments
            if len(segments) % 5 == 0:
                live_summary = generate_live_summary(segments)
                streaming_data[job_id]["live_summaries"].append(live_summary)

            # small delay to simulate streaming
            await asyncio.sleep(0.1)

        # step 3: run visual analysis (only in full_analysis mode)
        visual = {}
        if mode == "full_analysis":
            video_path = video_info.get("video_path")
            if video_path:
                vas = VideoAnalysisService()
                visual = vas.analyze_video(video_path, fps=0.5, do_ocr=False, max_frames=600)
                streaming_data[job_id]["visual_events"] = visual.get("captions", [])

            # step 4: fuse audio + visual
            mm = fuse_audio_visual(segments, visual.get("visual_summary", ""))
            streaming_data[job_id]["multimodal_summary"] = mm

        # step 5: generate final summary
        final_summary = finalize_summary(segments)
        streaming_data[job_id]["final_summary"] = final_summary
        streaming_data[job_id]["status"] = "completed"

        # save final summary to database
        insert_summary(video_info["id"], final_summary)

        # save full transcript as artifact
        transcript_text = "\n".join([seg["text"] for seg in segments])
        insert_artifact(video_info["id"], "transcript", {"text": transcript_text})
        
    except Exception as e:
        import traceback
        print(f"error processing video: {e}")
        print(f"Full traceback: {traceback.format_exc()}")
        streaming_data[job_id]["status"] = "failed"


@app.get("/stream/transcript/{job_id}")
async def stream_transcript_segments(job_id: str):
    """
    stream transcript segments as they are generated
    
    args:
        job_id: job identifier
        
    yields:
        transcript segments
    """
    if job_id not in streaming_data:
        raise HTTPException(status_code=404, detail="job not found")
        
    # return all segments generated so far
    return streaming_data[job_id]["transcript_segments"]


@app.get("/stream/summary/{job_id}")
async def stream_summaries(job_id: str):
    """
    stream live summaries as they are generated
    
    args:
        job_id: job identifier
        
    yields:
        live summaries
    """
    if job_id not in streaming_data:
        raise HTTPException(status_code=404, detail="job not found")
        
    # return all summaries generated so far
    return streaming_data[job_id]["live_summaries"]


@app.get("/stream/visual/{job_id}")
async def stream_visual(job_id: str):
    """
    stream visual events (frame captions) as they are generated
    
    args:
        job_id: job identifier
        
    yields:
        visual events
    """
    if job_id not in streaming_data:
        raise HTTPException(status_code=404, detail="job not found")
    return streaming_data[job_id].get("visual_events", [])


@app.get("/result/{job_id}")
async def get_final_result(job_id: str):
    """
    get final processing result
    
    args:
        job_id: job identifier
        
    returns:
        final summary and status
    """
    if job_id not in streaming_data:
        raise HTTPException(status_code=404, detail="job not found")
        
    return {
        "status": streaming_data[job_id]["status"],
        "mode": streaming_data[job_id].get("mode", "full_analysis"),
        "video_info": streaming_data[job_id].get("video_info", {}),
        "final_summary": streaming_data[job_id].get("final_summary", {}),
        "transcript_segments": streaming_data[job_id]["transcript_segments"],
        "visual_events": streaming_data[job_id].get("visual_events", []),
        "multimodal_summary": streaming_data[job_id].get("multimodal_summary", {}),
    }


@app.get("/health")
async def health_check():
    """
    health check endpoint
    
    returns:
        health status
    """
    return {"status": "healthy"}


def create_app():
    """
    factory function to create the fastapi app
    
    returns:
        fastapi app instance
    """
    return app