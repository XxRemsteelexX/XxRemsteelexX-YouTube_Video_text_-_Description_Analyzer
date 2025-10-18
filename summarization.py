"""
text summarization module

this module handles generating summaries from transcript segments
"""

from typing import List, Dict, Optional
import torch
from transformers import pipeline


class SummarizationService:
    """
    service class for handling text summarization
    """
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        """
        initialize the summarization service
        
        args:
            model_name: name of the summarization model to use
        """
        self.summarizer = pipeline("summarization", model=model_name)
        
    def generate_summary(self, text: str, max_length: int = 130, min_length: int = 30) -> str:
        """
        generate a summary for a given text
        
        args:
            text: input text to summarize
            max_length: maximum length of the summary
            min_length: minimum length of the summary
            
        returns:
            summarized text
        """
        # for very short texts, return as is
        if len(text.split()) < min_length:
            return text
            
        summary = self.summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
        return summary[0]["summary_text"]
        
    def generate_live_summary(self, segments: List[Dict], window_size: int = 5) -> Dict:
        """
        generate a live summary from the most recent segments
        
        args:
            segments: list of transcript segments
            window_size: number of recent segments to include in summary
            
        returns:
            summary dictionary with up_to_sec and summary_short
        """
        if not segments:
            return {"up_to_sec": 0, "summary_short": "no content yet"}
            
        # get the most recent segments
        recent_segments = segments[-window_size:]
        
        # combine the text
        combined_text = " ".join([seg["text"] for seg in recent_segments])
        
        # get the timestamp of the latest segment
        latest_time = recent_segments[-1]["end"]
        
        # generate summary
        summary = self.generate_summary(combined_text, max_length=60, min_length=20)
        
        return {
            "up_to_sec": latest_time,
            "summary_short": summary
        }
        
    def finalize_summary(self, segments: List[Dict]) -> Dict:
        """
        generate a comprehensive summary from all segments
        
        args:
            segments: list of all transcript segments
            
        returns:
            dictionary with short and long summaries
        """
        if not segments:
            return {"summary_short": "no content", "summary_long": "no content"}
            
        # combine all text
        full_text = " ".join([seg["text"] for seg in segments])
        
        # generate short summary (100-130 words)
        short_summary = self.generate_summary(full_text, max_length=130, min_length=100)
        
        # generate longer summary (200-250 words)
        long_summary = self.generate_summary(full_text, max_length=250, min_length=200)
        
        return {
            "summary_short": short_summary,
            "summary_long": long_summary
        }


def generate_live_summary(segments: List[Dict], window_size: int = 5, model_name: str = "facebook/bart-large-cnn") -> Dict:
    """
    convenience function to generate a live summary
    
    args:
        segments: list of transcript segments
        window_size: number of recent segments to include in summary
        model_name: name of the summarization model to use
        
    returns:
        summary dictionary with up_to_sec and summary_short
    """
    service = SummarizationService(model_name=model_name)
    return service.generate_live_summary(segments, window_size)


def finalize_summary(segments: List[Dict], model_name: str = "facebook/bart-large-cnn") -> Dict:
    """
    convenience function to generate a final comprehensive summary
    
    args:
        segments: list of all transcript segments
        model_name: name of the summarization model to use
        
    returns:
        dictionary with short and long summaries
    """
    service = SummarizationService(model_name=model_name)
    return service.finalize_summary(segments)


from typing import List, Dict


def fuse_audio_visual(
    segments: List[Dict],
    visual_summary: str,
    service: Optional[SummarizationService] = None,
) -> Dict:
    """
    combine transcript segments + visual description into a single summary
    returns { multimodal_short, multimodal_long }
    """
    if service is None:
        service = SummarizationService()

    # combine transcript text
    transcript_text = " ".join([s.get("text", "") for s in segments])

    # craft a prompt-like combined text (simple technique)
    combined = (
        "transcript (what was said):\n" + transcript_text + "\n\n" +
        "visual description (what was shown):\n" + visual_summary
    )

    short = service.generate_summary(combined, max_length=130, min_length=100)
    long = service.generate_summary(combined, max_length=250, min_length=200)
    return {"multimodal_short": short, "multimodal_long": long}