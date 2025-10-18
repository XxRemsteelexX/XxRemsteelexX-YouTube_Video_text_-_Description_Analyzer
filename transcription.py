"""
audio transcription module

this module handles transcribing audio using whisper/faster-whisper
"""

from typing import List, Dict, Generator, Optional
import torch
from faster_whisper import WhisperModel


class TranscriptionService:
    """
    service class for handling audio transcription
    """
    
    def __init__(self, model_size: str = "medium", device: str = "auto"):
        """
        initialize the transcription service
        
        args:
            model_size: size of the whisper model to use
            device: device to run the model on (cpu, cuda, auto)
        """
        # automatically select device if auto
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
        # Use int8 for better compatibility with different cuDNN versions
        self.model = WhisperModel(model_size, device=device, compute_type="int8")
        self.device = device
        
    def transcribe_audio(self, audio_path: str, language: str = "en") -> List[Dict]:
        """
        transcribe audio file to text segments
        
        args:
            audio_path: path to audio file
            language: language of the audio (defaults to english)
            
        returns:
            list of segment dictionaries with start, end, and text
        """
        segments, _ = self.model.transcribe(audio_path, language=language, beam_size=5)
        
        transcript_segments = []
        for segment in segments:
            transcript_segments.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            })
            
        return transcript_segments
        
    def stream_transcript(self, audio_path: str, language: str = "en") -> Generator[Dict, None, None]:
        """
        stream transcribed segments as they are generated
        
        args:
            audio_path: path to audio file
            language: language of the audio (defaults to english)
            
        yields:
            segment dictionaries with start, end, and text
        """
        segments, _ = self.model.transcribe(audio_path, language=language, beam_size=5)
        
        for segment in segments:
            yield {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip()
            }


def transcribe_audio(audio_path: str, language: str = "en", model_size: str = "medium") -> List[Dict]:
    """
    convenience function to transcribe audio
    
    args:
        audio_path: path to audio file
        language: language of the audio (defaults to english)
        model_size: size of the whisper model to use
        
    returns:
        list of segment dictionaries with start, end, and text
    """
    service = TranscriptionService(model_size=model_size)
    return service.transcribe_audio(audio_path, language=language)


def stream_transcript(audio_path: str, language: str = "en", model_size: str = "medium") -> Generator[Dict, None, None]:
    """
    convenience function to stream transcribed segments
    
    args:
        audio_path: path to audio file
        language: language of the audio (defaults to english)
        model_size: size of the whisper model to use
        
    yields:
        segment dictionaries with start, end, and text
    """
    service = TranscriptionService(model_size=model_size)
    return service.stream_transcript(audio_path, language=language)