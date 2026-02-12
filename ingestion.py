"""
youtube video ingestion module

this module handles fetching youtube video information and audio
"""

import re
from typing import Dict, Optional
from urllib.parse import urlparse, parse_qs
import os

import yt_dlp


def validate_youtube_url(url: str) -> bool:
    """
    validate if the provided url is a valid youtube video url
    
    args:
        url: youtube video url
        
    returns:
        bool: true if valid youtube url, false otherwise
    """
    parsed = urlparse(url)
    if parsed.hostname in ["youtu.be", "www.youtu.be"]:
        return True
    if parsed.hostname in ["youtube.com", "www.youtube.com"]:
        if parsed.path == "/watch":
            return "v" in parse_qs(parsed.query)
        elif parsed.path.startswith("/embed/"):
            return True
        elif parsed.path.startswith("/v/"):
            return True
    return False


def extract_video_id(url: str) -> Optional[str]:
    """
    extract youtube video id from url
    
    args:
        url: youtube video url
        
    returns:
        str: video id or none if not found
    """
    if not validate_youtube_url(url):
        return None
        
    parsed = urlparse(url)
    if parsed.hostname in ["youtu.be", "www.youtu.be"]:
        return parsed.path[1:]  # remove leading slash
    elif parsed.hostname in ["youtube.com", "www.youtube.com"]:
        if parsed.path == "/watch":
            return parse_qs(parsed.query)["v"][0]
        elif parsed.path.startswith("/embed/"):
            return parsed.path.split("/")[2]
        elif parsed.path.startswith("/v/"):
            return parsed.path.split("/")[2]
    return None


def get_video_info(url: str) -> Optional[Dict]:
    """
    fetch video information using yt-dlp
    
    args:
        url: youtube video url
        
    returns:
        dict: video information or none if failed
    """
    video_id = extract_video_id(url)
    if not video_id:
        return None
        
    ydl_opts = {
        'format': 'bestaudio/best',
        'noplaylist': True,
        'extractaudio': True,
        'audioformat': 'mp3',
        'outtmpl': f'/tmp/{video_id}.%(ext)s',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                'id': info.get('id'),
                'title': info.get('title'),
                'duration': info.get('duration'),
                'uploader': info.get('uploader'),
                'upload_date': info.get('upload_date'),
                'description': info.get('description'),
                'thumbnail': info.get('thumbnail'),
                'view_count': info.get('view_count'),
                'like_count': info.get('like_count'),
                'dislike_count': info.get('dislike_count'),
                'channel': info.get('channel'),
            }
    except Exception as e:
        print(f"error fetching video info: {e}")
        return None


def download_audio(url: str) -> Optional[str]:
    """
    download audio from youtube video
    
    args:
        url: youtube video url
        
    returns:
        str: path to downloaded audio file or none if failed
    """
    video_id = extract_video_id(url)
    if not video_id:
        return None
        
    # yt-dlp will append .mp3 to this path after post-processing
    base_path = f'/tmp/{video_id}'
    output_path = f'{base_path}.mp3'
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'noplaylist': True,
        'extractaudio': True,
        'audioformat': 'mp3',
        'outtmpl': f'{base_path}.%(ext)s',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            # Check if the file actually exists (yt-dlp adds .mp3 to the filename)
            if os.path.exists(f'{base_path}.mp3'):
                return f'{base_path}.mp3'
            elif os.path.exists(f'{output_path}.mp3'):
                return f'{output_path}.mp3'
            else:
                print(f"Audio file not found at expected paths")
                return None
    except Exception as e:
        print(f"error downloading audio: {e}")
        return None


def download_video(url: str) -> Optional[str]:
    """
    download full mp4 video for frame analysis

    returns path to the .mp4 file or none if failed
    """
    video_id = extract_video_id(url)
    if not video_id:
        return None

    output_path = f"/tmp/{video_id}.mp4"
    ydl_opts = {
        # Use most compatible format selection
        "format": "18/worst",  # Format 18 is 360p MP4, very compatible
        "outtmpl": output_path,
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return output_path
    except Exception as e:
        print(f"error downloading video: {e}")
        return None


def ingest_video(url: str, download_video_file: bool = True) -> Optional[Dict]:
    """
    main function to ingest a youtube video
    fetches info and downloads audio (and optionally video)

    args:
        url: youtube video url
        download_video_file: whether to download the video file for visual analysis

    returns:
        dict: video info, audio path, and optionally video path or none if failed
    """
    # validate url first
    if not validate_youtube_url(url):
        print("invalid youtube url")
        return None

    # get video info
    video_info = get_video_info(url)
    if not video_info:
        print("failed to get video info")
        return None

    # download audio
    audio_path = download_audio(url)
    if not audio_path:
        print("failed to download audio")
        return None

    video_info['audio_path'] = audio_path

    # download video only if needed for visual analysis
    if download_video_file:
        video_path = download_video(url)
        if not video_path:
            print("failed to download video")
            return None
        video_info['video_path'] = video_path
    else:
        video_info['video_path'] = None

    return video_info