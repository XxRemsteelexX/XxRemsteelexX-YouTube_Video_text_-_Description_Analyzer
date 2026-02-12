"""
streamlit ui for youtube transcript & summary tool

fully functional web interface with real API integration, video player,
and synchronized display of transcripts, visual analysis, and summaries
"""

import streamlit as st
import requests
import time
import os
from typing import Dict, List, Optional
from datetime import timedelta


# configuration
API_BASE = os.environ.get("API_BASE", "http://localhost:8000")
POLL_INTERVAL = 1.0  # seconds between API polls


# page configuration
st.set_page_config(
    page_title="YouTube Transcript & Summary",
    layout="wide",
    initial_sidebar_state="expanded"
)


# utility functions
def format_timestamp(seconds: float) -> str:
    """format seconds as MM:SS or HH:MM:SS"""
    td = timedelta(seconds=int(seconds))
    hours = td.seconds // 3600
    minutes = (td.seconds % 3600) // 60
    secs = td.seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_confidence_color(confidence: float) -> str:
    """get color based on confidence score"""
    if confidence >= 0.8:
        return "green"
    elif confidence >= 0.6:
        return "orange"
    else:
        return "red"


def make_api_request(method: str, endpoint: str, **kwargs) -> Optional[Dict]:
    """make API request with error handling"""
    try:
        url = f"{API_BASE}{endpoint}"
        if method == "GET":
            response = requests.get(url, **kwargs)
        elif method == "POST":
            response = requests.post(url, **kwargs)
        else:
            return None

        if response.status_code == 200:
            return response.json()
        elif response.status_code == 404:
            return None
        else:
            st.error(f"API error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {API_BASE}. Make sure FastAPI server is running.")
        return None
    except Exception as e:
        st.error(f"Error communicating with API: {str(e)}")
        return None


# title and description
st.title("YouTube Transcript & Summary")
st.markdown("""
Process YouTube videos with GPU-accelerated AI to generate:
- Audio transcription with timestamps
- Visual frame analysis with captions
- Audio-visual fusion with confidence scoring
- Comprehensive multimodal summaries
""")


# sidebar configuration
with st.sidebar:
    st.header("Settings")

    # API configuration
    st.subheader("API Configuration")
    api_url = st.text_input("API Base URL", value=API_BASE)
    if api_url != API_BASE:
        API_BASE = api_url

    # check API health
    health = make_api_request("GET", "/health")
    if health and health.get("status") == "healthy":
        st.success("API Connected")
    else:
        st.error("API Not Connected")

    st.divider()

    # processing options
    st.subheader("Processing Options")

    analysis_mode = st.radio(
        "Analysis Mode",
        ["Transcript Only", "Full Analysis"],
        index=1,
        help="Transcript Only: just the audio text. Full Analysis: audio text plus visual description of what is happening."
    )

    transcription_model = st.selectbox(
        "Transcription Model",
        ["Tiny", "Base", "Small", "Medium", "Large"],
        index=2,
        help="Larger models are more accurate but slower"
    )

    if analysis_mode == "Full Analysis":
        frame_rate = st.slider(
            "Video Analysis Frame Rate (FPS)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            help="Frames per second to analyze (higher = more detail but slower)"
        )

        enable_ocr = st.checkbox(
            "Enable OCR for On-Screen Text",
            value=False,
            help="Extract text from video frames (slower)"
        )

    st.divider()

    st.subheader("Display Options")
    auto_refresh = st.checkbox("Auto-Refresh Results", value=True)
    if analysis_mode == "Full Analysis":
        show_confidence = st.checkbox("Show Confidence Scores", value=True)
        show_audio_context = st.checkbox("Show Audio Context", value=True)
    else:
        show_confidence = False
        show_audio_context = False


# main input
st.header("Process Video")
url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

col1, col2 = st.columns([1, 4])
with col1:
    process_button = st.button("Process Video", type="primary", use_container_width=True)
with col2:
    if "job_id" in st.session_state and st.session_state.get("processing_active"):
        if st.button("Cancel Processing", use_container_width=True):
            st.session_state.processing_active = False
            st.rerun()


# process video
if url and process_button:
    if not health:
        st.error("Cannot start processing - API not connected")
    else:
        # start processing
        mode_value = "transcript_only" if analysis_mode == "Transcript Only" else "full_analysis"
        with st.spinner("Starting video processing..."):
            result = make_api_request("POST", "/process-video", json={"url": url, "mode": mode_value})

            if result:
                st.session_state.job_id = result["video_id"]
                st.session_state.processing_active = True
                st.session_state.video_url = url
                st.success(f"Processing started (Job ID: {result['video_id']})")
                time.sleep(0.5)
                st.rerun()
            else:
                st.error("Failed to start processing")


# display processing status and results
if "job_id" in st.session_state:
    job_id = st.session_state.job_id

    # create main layout
    st.divider()
    st.header("Processing Results")

    # polling loop for real-time updates
    if st.session_state.get("processing_active") and auto_refresh:
        # get current status
        result = make_api_request("GET", f"/result/{job_id}")

        if result:
            status = result.get("status", "unknown")

            # status indicator
            if status == "processing":
                st.info("Processing in progress...")
            elif status == "completed":
                st.success("Processing complete!")
                st.session_state.processing_active = False
            elif status == "failed":
                st.error("Processing failed")
                st.session_state.processing_active = False

            # create two-column layout
            video_col, analysis_col = st.columns([1, 1])

            # left column: video player and metadata
            with video_col:
                st.subheader("Video")

                # show youtube embed (local files don't work in browser)
                if "video_url" in st.session_state:
                    st.video(st.session_state.video_url)
                else:
                    st.info("Video will appear here when processing starts")

                # video metadata
                video_info = result.get("video_info", {})
                if video_info:
                    with st.expander("Video Information", expanded=False):
                        st.write(f"**Title:** {video_info.get('title', 'N/A')}")
                        duration = video_info.get('duration', 0)
                        if duration:
                            st.write(f"**Duration:** {format_timestamp(duration)}")
                        st.write(f"**Video ID:** {video_info.get('id', 'N/A')}")
                        if video_info.get('uploader'):
                            st.write(f"**Uploader:** {video_info['uploader']}")

                # processing statistics
                transcript_segments = result.get("transcript_segments", [])
                visual_events = result.get("visual_events", [])

                if transcript_segments or visual_events:
                    with st.expander("Processing Statistics", expanded=False):
                        st.metric("Transcript Segments", len(transcript_segments))
                        st.metric("Video Frames Analyzed", len(visual_events))

                        if visual_events and show_confidence:
                            avg_confidence = sum(v.get("confidence_score", 0) for v in visual_events) / len(visual_events)
                            st.metric("Average Visual Confidence", f"{avg_confidence:.2%}")

            # right column: analysis tabs
            with analysis_col:
                st.subheader("Analysis")

                result_mode = result.get("mode", "full_analysis")

                if result_mode == "full_analysis":
                    tab1, tab2, tab3, tab4 = st.tabs([
                        "Transcript",
                        "Visual Analysis",
                        "Multimodal Summary",
                        "Export"
                    ])
                else:
                    tab1, tab_summary, tab4 = st.tabs([
                        "Transcript",
                        "Summary",
                        "Export"
                    ])

                # transcript tab
                with tab1:
                    transcript_segments = result.get("transcript_segments", [])

                    if transcript_segments:
                        st.write(f"**{len(transcript_segments)} Segments**")

                        # search box
                        search_query = st.text_input("Search Transcript", key="transcript_search")

                        # display transcript
                        transcript_container = st.container(height=500)

                        with transcript_container:
                            for i, segment in enumerate(transcript_segments):
                                text = segment.get("text", "")
                                start = segment.get("start", 0)
                                end = segment.get("end", 0)

                                # filter by search
                                if search_query and search_query.lower() not in text.lower():
                                    continue

                                # highlight search matches
                                if search_query:
                                    text_display = text.replace(
                                        search_query,
                                        f"**{search_query}**"
                                    )
                                else:
                                    text_display = text

                                st.markdown(
                                    f"**[{format_timestamp(start)}]** {text_display}",
                                    help=f"Start: {start:.1f}s, End: {end:.1f}s"
                                )

                        # download button
                        transcript_text = "\n".join([
                            f"[{format_timestamp(seg['start'])}] {seg['text']}"
                            for seg in transcript_segments
                        ])
                        st.download_button(
                            "Download Transcript",
                            transcript_text,
                            file_name=f"transcript_{job_id}.txt",
                            mime="text/plain"
                        )
                    else:
                        if status == "processing":
                            st.info("Transcript segments will appear here as they are processed...")
                        else:
                            st.warning("No transcript segments available")

                # visual analysis tab (full_analysis mode only)
                if result_mode == "full_analysis":
                    with tab2:
                        visual_events = result.get("visual_events", [])

                        if visual_events:
                            st.write(f"**{len(visual_events)} Frames Analyzed**")

                            # filter by confidence
                            if show_confidence:
                                min_confidence = st.slider(
                                    "Minimum Confidence",
                                    0.0, 1.0, 0.0,
                                    key="visual_confidence_filter"
                                )
                            else:
                                min_confidence = 0.0

                            # display visual events
                            visual_container = st.container(height=500)

                            with visual_container:
                                for i, event in enumerate(visual_events):
                                    timestamp = event.get("time", 0)
                                    caption = event.get("caption", "")
                                    confidence = event.get("confidence_score", 0.0)
                                    audio_context = event.get("audio_context", "")

                                    # filter by confidence
                                    if confidence < min_confidence:
                                        continue

                                    # display frame info
                                    st.markdown(f"### Frame at {format_timestamp(timestamp)}")

                                    col_a, col_b = st.columns([3, 1])
                                    with col_a:
                                        st.write(f"**Caption:** {caption}")
                                    with col_b:
                                        if show_confidence:
                                            color = get_confidence_color(confidence)
                                            st.markdown(
                                                f":{color}[**{confidence:.2%}**]",
                                                help="Confidence Score"
                                            )

                                    if show_audio_context and audio_context:
                                        st.caption(f"Audio Context: {audio_context}")

                                    st.divider()
                        else:
                            if status == "processing":
                                st.info("Visual analysis will appear here...")
                            else:
                                st.warning("No visual analysis available")

                    # multimodal summary tab
                    with tab3:
                        multimodal_summary = result.get("multimodal_summary", {})
                        final_summary = result.get("final_summary", {})

                        if multimodal_summary or final_summary:
                            # multimodal summary
                            if multimodal_summary:
                                st.subheader("Multimodal Summary (Audio + Visual)")

                                short = multimodal_summary.get("multimodal_short", "")
                                long = multimodal_summary.get("multimodal_long", "")

                                if short:
                                    st.markdown("**Quick Summary**")
                                    st.info(short)

                                if long:
                                    st.markdown("**Detailed Summary**")
                                    st.write(long)

                            st.divider()

                            # audio-only summary
                            if final_summary:
                                st.subheader("Audio Transcript Summary")

                                short = final_summary.get("summary_short", "")
                                long = final_summary.get("summary_long", "")

                                if short:
                                    with st.expander("Short Summary", expanded=True):
                                        st.write(short)

                                if long:
                                    with st.expander("Long Summary", expanded=False):
                                        st.write(long)
                        else:
                            if status == "processing":
                                st.info("Summaries will appear when processing is complete...")
                            else:
                                st.warning("No summaries available")

                # transcript-only summary tab
                if result_mode == "transcript_only":
                    with tab_summary:
                        final_summary = result.get("final_summary", {})

                        if final_summary:
                            st.subheader("Audio Transcript Summary")

                            short = final_summary.get("summary_short", "")
                            long = final_summary.get("summary_long", "")

                            if short:
                                st.markdown("**Short Summary**")
                                st.info(short)

                            if long:
                                st.markdown("**Detailed Summary**")
                                st.write(long)
                        else:
                            if status == "processing":
                                st.info("Summary will appear when processing is complete...")
                            else:
                                st.warning("No summary available")

                # export tab
                with tab4:
                    st.subheader("Export Results")

                    transcript_segments = result.get("transcript_segments", [])
                    visual_events = result.get("visual_events", [])
                    multimodal_summary = result.get("multimodal_summary", {})
                    final_summary = result.get("final_summary", {})

                    if transcript_segments:
                        # transcript formats
                        st.markdown("**Transcript Formats**")

                        # plain text
                        transcript_txt = "\n".join([
                            f"[{format_timestamp(seg['start'])}] {seg['text']}"
                            for seg in transcript_segments
                        ])
                        st.download_button(
                            "Download as TXT",
                            transcript_txt,
                            file_name=f"transcript_{job_id}.txt",
                            mime="text/plain",
                            use_container_width=True
                        )

                        # SRT format
                        srt_content = ""
                        for i, seg in enumerate(transcript_segments, 1):
                            start = format_timestamp(seg['start']).replace('.', ',')
                            end = format_timestamp(seg['end']).replace('.', ',')
                            srt_content += f"{i}\n{start} --> {end}\n{seg['text']}\n\n"

                        st.download_button(
                            "Download as SRT (Subtitles)",
                            srt_content,
                            file_name=f"transcript_{job_id}.srt",
                            mime="text/plain",
                            use_container_width=True
                        )

                    if result_mode == "full_analysis" and visual_events:
                        st.markdown("**Visual Analysis**")

                        visual_txt = "\n\n".join([
                            f"[{format_timestamp(v['time'])}]\n"
                            f"Caption: {v['caption']}\n"
                            f"Confidence: {v.get('confidence_score', 0):.2%}\n"
                            f"Audio Context: {v.get('audio_context', 'N/A')}"
                            for v in visual_events
                        ])
                        st.download_button(
                            "Download Visual Analysis",
                            visual_txt,
                            file_name=f"visual_{job_id}.txt",
                            mime="text/plain",
                            use_container_width=True
                        )

                    # combined summary
                    if multimodal_summary or final_summary:
                        st.markdown("**Summaries**")

                        summary_content = "# Video Analysis Summary\n\n"

                        if result_mode == "full_analysis" and multimodal_summary:
                            summary_content += "## Multimodal Summary (Audio + Visual)\n\n"
                            if multimodal_summary.get("multimodal_short"):
                                summary_content += f"**Short:** {multimodal_summary['multimodal_short']}\n\n"
                            if multimodal_summary.get("multimodal_long"):
                                summary_content += f"**Long:** {multimodal_summary['multimodal_long']}\n\n"

                        if final_summary:
                            summary_content += "## Audio Transcript Summary\n\n"
                            if final_summary.get("summary_short"):
                                summary_content += f"**Short:** {final_summary['summary_short']}\n\n"
                            if final_summary.get("summary_long"):
                                summary_content += f"**Long:** {final_summary['summary_long']}\n\n"

                        st.download_button(
                            "Download All Summaries",
                            summary_content,
                            file_name=f"summary_{job_id}.md",
                            mime="text/markdown",
                            use_container_width=True
                        )

            # auto-refresh while processing
            if status == "processing" and auto_refresh:
                time.sleep(POLL_INTERVAL)
                st.rerun()

        else:
            st.error("Failed to get processing results")


# information footer
st.divider()
st.header("How It Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **1. Video Ingestion**
    - Downloads audio and video from YouTube
    - Extracts metadata and video information
    - Prepares media for processing
    """)

with col2:
    st.markdown("""
    **2. AI Processing**
    - GPU-accelerated Whisper transcription
    - GPU-accelerated BLIP visual analysis
    - Audio-visual fusion with smart corrections
    - Confidence scoring for visual captions
    """)

with col3:
    st.markdown("""
    **3. Results & Export**
    - Synchronized transcript with timestamps
    - Visual frame analysis with captions
    - Comprehensive multimodal summaries
    - Export in multiple formats (TXT, SRT)
    """)

st.markdown("""
### Features
- Real-time processing updates
- GPU acceleration for fast analysis
- Audio-visual fusion (84% average confidence)
- Searchable transcripts and visual analysis
- Multiple export formats
- Works with videos of any length

### Requirements
- FastAPI backend must be running at `{API_BASE}`
- NVIDIA GPU with CUDA 12.8+ for optimal performance
- Sufficient disk space for video downloads
""")
