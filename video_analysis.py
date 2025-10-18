"""
video analysis module

extracts frames, captions them with a vision model, optional ocr,
and aggregates a visual description.
"""

from typing import List, Dict, Optional, Tuple
import math
import os
import cv2
import torch
from PIL import Image
from transformers import pipeline
import pytesseract

# Set HuggingFace cache directory to use HF_HOME or fallback to /tmp
if "HF_HOME" in os.environ:
    os.environ["TRANSFORMERS_CACHE"] = os.environ["HF_HOME"]
    os.environ["HF_HUB_CACHE"] = os.environ["HF_HOME"]
else:
    # Fallback to /tmp if HF_HOME is not set
    os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache"


class VideoAnalysisService:
    """
    handles frame extraction and per-frame captioning
    """

    def __init__(
        self,
        caption_model: str = "Salesforce/blip-image-captioning-large",
        device: Optional[str] = None,
    ):
        """
        initialize captioning pipeline; auto-select cuda if available
        """
        # Robust device detection
        if device is None:
            device = self._detect_device()
        
        self.device = device
        print(f"Using device: {device} for image captioning")
        
        # Initialize captioning pipeline with appropriate settings
        pipeline_device = 0 if device == "cuda" else -1
        torch_dtype = torch.float16 if device == "cuda" else None
        
        try:
            # blip captioning with optimizations
            self.captioner = pipeline(
                "image-to-text",
                model=caption_model,
                device=pipeline_device,
                torch_dtype=torch_dtype,
                model_kwargs={"low_cpu_mem_usage": True} if device == "cuda" else None,
            )
        except Exception as e:
            print(f"Warning: Could not initialize pipeline with GPU optimizations: {e}")
            # Fallback to CPU
            self.captioner = pipeline(
                "image-to-text",
                model=caption_model,
                device=-1,
            )
            self.device = "cpu"
            print(f"Fallback to CPU device")

    def _detect_device(self) -> str:
        """
        Robust device detection with fallback
        """
        try:
            # First try direct CUDA availability
            if torch.cuda.is_available():
                return "cuda"
            
            # Try to force initialization
            torch.cuda.init()
            if torch.cuda.is_available():
                return "cuda"
        except:
            pass
        
        # Fallback to CPU
        return "cpu"

    def extract_interval_frames(
        self,
        video_path: str,
        fps: float = 0.5,
        max_frames: Optional[int] = 1000,
    ) -> List[Tuple[float, Image.Image]]:
        """
        sample frames at a fixed rate (fps frames per second).
        returns list of (timestamp_secs, PIL_image)
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(round(video_fps / max(fps, 1e-6))))
        frames = []
        idx = 0

        while True:
            ret = cap.grab()
            if not ret:
                break
            if idx % frame_interval == 0:
                ret2, frame = cap.retrieve()
                if not ret2:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                # cv2 bgr -> rgb
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                frames.append((ts, img))
                if max_frames and len(frames) >= max_frames:
                    break
            idx += 1

        cap.release()
        return frames

    def iter_interval_frames(
        self,
        video_path: str,
        fps: float = 0.5,
        batch_size: int = 50,
    ):
        """
        Generator that yields batches of frames for streaming processing.
        Yields List[Tuple[float, Image.Image]] in batches.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")

        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(round(video_fps / max(fps, 1e-6))))
        batch = []
        idx = 0

        while True:
            ret = cap.grab()
            if not ret:
                break
            if idx % frame_interval == 0:
                ret2, frame = cap.retrieve()
                if not ret2:
                    break
                ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                # cv2 bgr -> rgb
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                batch.append((ts, img))
                
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            idx += 1

        # Yield remaining frames if any
        if batch:
            yield batch
            
        cap.release()

    def caption_frames(self, frames: List[Tuple[float, Image.Image]], audio_segments: Optional[List[Dict]] = None) -> List[Dict]:
        """
        run image captioning on frames with optional audio context
        returns list of {time, caption, confidence_score}
        """
        results: List[Dict] = []
        batch_size = 8 if self.device == "cuda" else 1  # Larger batches for GPU
        
        # Process in batches for better GPU utilization
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i:i+batch_size]
            
            for (ts, img) in batch_frames:
                try:
                    # Get audio context for this timestamp
                    audio_context = self._get_audio_context(ts, audio_segments) if audio_segments else None
                    
                    # Generate base caption
                    out = self.captioner(img)
                    if isinstance(out, list) and len(out) > 0:
                        caption = out[0].get("generated_text", "")
                    else:
                        caption = str(out)
                    
                    # Enhance caption with audio context
                    enhanced_caption, confidence = self._enhance_with_audio_context(
                        caption, audio_context, ts
                    )
                    
                    results.append({
                        "time": ts, 
                        "caption": enhanced_caption,
                        "confidence_score": confidence,
                        "audio_context": audio_context[:100] if audio_context else None  # First 100 chars
                    })
                except Exception as e:
                    results.append({
                        "time": ts, 
                        "caption": f"<caption_error: {e}>",
                        "confidence_score": 0.0,
                        "audio_context": None
                    })
                    
        return results

    def ocr_frames(self, frames: List[Tuple[float, Image.Image]]) -> List[Dict]:
        """
        optional ocr per frame; requires tesseract installed
        returns list of {time, text}
        """
        ocr_results: List[Dict] = []
        for (ts, img) in frames:
            try:
                txt = pytesseract.image_to_string(img)
                txt = (txt or "").strip()
                if txt:
                    ocr_results.append({"time": ts, "text": txt})
            except Exception as e:
                ocr_results.append({"time": ts, "text": f"<ocr_error: {e}"})
        return ocr_results

    def aggregate_visual_description(
        self,
        captions: List[Dict],
        ocr: Optional[List[Dict]] = None,
        max_items: int = 20,
    ) -> str:
        """
        simple aggregation of visual content into a readable description
        """
        parts: List[str] = []
        if captions:
            parts.append("visual observations:")
            for item in captions[:max_items]:
                parts.append(f"- t={item['time']:.1f}s: {item['caption']}")
        if ocr:
            parts.append("on-screen text excerpts:")
            for item in ocr[:max_items]:
                snippet = item['text'].replace("\n", " ")
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                parts.append(f"- t={item['time']:.1f}s: '{snippet}'")
        return "\n".join(parts)

    def _get_audio_context(self, timestamp: float, audio_segments: List[Dict], window_seconds: float = 3.0) -> Optional[str]:
        """
        Get audio context around a specific timestamp
        
        Args:
            timestamp: Target timestamp in seconds
            audio_segments: List of audio segment dictionaries with 'start', 'end', 'text'
            window_seconds: Window size around timestamp to include
            
        Returns:
            Combined text from relevant audio segments or None
        """
        if not audio_segments:
            return None
            
        relevant_text = []
        start_time = timestamp - window_seconds
        end_time = timestamp + window_seconds
        
        for segment in audio_segments:
            seg_start = segment.get('start', 0)
            seg_end = segment.get('end', 0)
            
            # Check if segment overlaps with our time window
            if seg_end >= start_time and seg_start <= end_time:
                text = segment.get('text', '').strip()
                if text:
                    relevant_text.append(text)
        
        return ' '.join(relevant_text) if relevant_text else None

    def _enhance_with_audio_context(self, visual_caption: str, audio_context: Optional[str], timestamp: float) -> Tuple[str, float]:
        """
        Enhance visual caption using audio context
        
        Args:
            visual_caption: Original visual caption
            audio_context: Audio text around the timestamp
            timestamp: Timestamp of the frame
            
        Returns:
            Tuple of (enhanced_caption, confidence_score)
        """
        if not audio_context:
            return visual_caption, 0.7  # Base confidence
        
        # Extract key terms from audio context
        audio_lower = audio_context.lower()
        visual_lower = visual_caption.lower()
        
        # Define common misidentification corrections
        corrections = {
            'cup': ['microphone', 'mic', 'speaking', 'presenter', 'host'],
            'food': ['product', 'box', 'package', 'cpu', 'processor'], 
            'car': ['computer', 'tech', 'hardware', 'electronics'],
            'phone': ['remote', 'controller', 'device', 'gadget']
        }
        
        confidence_boost = 0.7  # Base confidence
        enhanced_caption = visual_caption
        
        # Check for corrections based on audio context
        for wrong_term, correct_terms in corrections.items():
            if wrong_term in visual_lower:
                for correct_term in correct_terms:
                    if correct_term in audio_lower:
                        # Replace the incorrect term
                        enhanced_caption = visual_caption.replace(wrong_term, correct_term)
                        confidence_boost = 0.9  # High confidence after correction
                        break
        
        # Boost confidence if visual caption aligns with audio context
        visual_words = set(visual_lower.split())
        audio_words = set(audio_lower.split())
        common_words = visual_words.intersection(audio_words)
        
        if len(common_words) > 0:
            # More common words = higher confidence
            word_match_boost = min(0.3, len(common_words) * 0.1)
            confidence_boost += word_match_boost
        
        # Cap confidence at 1.0
        final_confidence = min(1.0, confidence_boost)
        
        return enhanced_caption, final_confidence

    def analyze_video_with_audio(
        self,
        video_path: str,
        audio_segments: List[Dict],
        fps: float = 0.5,
        do_ocr: bool = False,
        max_frames: Optional[int] = 1000,
    ) -> Dict:
        """
        Enhanced video analysis with audio context for better accuracy
        
        Args:
            video_path: Path to video file
            audio_segments: List of transcript segments with timestamps
            fps: Frames per second to sample
            do_ocr: Whether to perform OCR
            max_frames: Maximum frames to process
            
        Returns:
            Enhanced analysis results with audio-visual fusion
        """
        print(f"Analyzing video with audio context: {video_path}")
        print(f"Using device: {self.device}")
        if self.device == "cuda":
            try:
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            except:
                pass
        
        frames = self.extract_interval_frames(video_path, fps=fps, max_frames=max_frames)
        print(f"Extracted {len(frames)} frames")
        
        # Enhanced captioning with audio context
        captions = self.caption_frames(frames, audio_segments)
        print(f"Generated {len(captions)} enhanced captions")
        
        # Calculate average confidence
        avg_confidence = sum(cap.get('confidence_score', 0) for cap in captions) / len(captions) if captions else 0
        print(f"Average caption confidence: {avg_confidence:.2f}")
        
        ocr = self.ocr_frames(frames) if do_ocr else []
        print(f"Generated {len(ocr)} OCR results")
        
        visual_summary = self.aggregate_visual_description(captions, ocr)
        return {
            "frames_count": len(frames),
            "captions": captions,
            "ocr": ocr,
            "visual_summary": visual_summary,
            "average_confidence": avg_confidence,
            "enhanced_with_audio": True
        }

    def analyze_video(
        self,
        video_path: str,
        fps: float = 0.5,
        do_ocr: bool = False,
        max_frames: Optional[int] = 1000,
    ) -> Dict:
        """
        end-to-end visual analysis: sample frames, caption, ocr, aggregate
        returns dict with frames, captions, ocr (optional), and visual_summary
        """
        print(f"Analyzing video: {video_path}")
        print(f"Using device: {self.device}")
        if self.device == "cuda":
            try:
                print(f"GPU: {torch.cuda.get_device_name(0)}")
                print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            except:
                pass
        
        frames = self.extract_interval_frames(video_path, fps=fps, max_frames=max_frames)
        print(f"Extracted {len(frames)} frames")
        
        captions = self.caption_frames(frames)
        print(f"Generated {len(captions)} captions")
        
        ocr = self.ocr_frames(frames) if do_ocr else []
        print(f"Generated {len(ocr)} OCR results")
        
        visual_summary = self.aggregate_visual_description(captions, ocr)
        return {
            "frames_count": len(frames),
            "captions": captions,
            "ocr": ocr,
            "visual_summary": visual_summary,
        }