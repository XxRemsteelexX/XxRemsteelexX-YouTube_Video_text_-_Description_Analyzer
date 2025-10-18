import os
from typing import List, Dict
from datetime import datetime

class StreamingReportWriter:
    def __init__(self, report_path: str):
        self.report_path = report_path
        self.is_new = not os.path.exists(report_path)
    
    def write_header(self, video_title: str, video_url: str, duration: float):
        """Write the report header if it's a new file"""
        if not self.is_new:
            return
            
        with open(self.report_path, "w", encoding="utf-8") as f:
            f.write(f"# Video Analysis Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Video:** {video_title}\n")
            f.write(f"**URL:** {video_url}\n")
            f.write(f"**Duration:** {duration/60:.1f} minutes ({duration:.1f}s)\n\n")
            f.write("---\n\n")
    
    def write_checkpoint(self, message: str, gpu_usage: float = None):
        """Write a processing checkpoint"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            timestamp = datetime.now().strftime('%H:%M:%S')
            if gpu_usage is not None:
                f.write(f"*[{timestamp}] {message} (GPU: {gpu_usage:.1f}%)*\n\n")
            else:
                f.write(f"*[{timestamp}] {message}*\n\n")
    
    def write_transcript_section(self, segments: List[Dict], start_idx: int = 0, title_suffix: str = ""):
        """Write transcript segments"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            section_title = f"## Audio Transcript{' ' + title_suffix if title_suffix else ''}\n\n"
            f.write(section_title)
            
            for i, seg in enumerate(segments, start_idx + 1):
                start_time = seg['start']
                end_time = seg['end']
                text = seg['text']
                f.write(f"**{i:03d}** `[{start_time:.1f}-{end_time:.1f}s]` {text}\n\n")
            
            f.write("---\n\n")
    
    def write_visual_section(self, captions: List[Dict], start_idx: int = 0, title_suffix: str = ""):
        """Write enhanced visual captions"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            section_title = f"## Enhanced Visual Analysis{' ' + title_suffix if title_suffix else ''}\n\n"
            f.write(section_title)
            
            for i, caption in enumerate(captions, start_idx + 1):
                time_s = caption['time']
                confidence = caption.get('confidence_score', 0)
                visual_desc = caption['caption']
                audio_context = caption.get('audio_context', '')
                
                # Format timestamp nicely
                mins = int(time_s // 60)
                secs = time_s % 60
                time_str = f"{mins:02d}:{secs:04.1f}"
                
                f.write(f"**Frame {i:03d}** `{time_str}` *(conf: {confidence:.2f})*\n")
                f.write(f"- **Visual:** {visual_desc}\n")
                if audio_context:
                    # Truncate audio context for readability
                    ctx_preview = audio_context[:120] + "..." if len(audio_context) > 120 else audio_context
                    f.write(f"- **Audio Context:** *{ctx_preview}*\n")
                f.write("\n")
            
            f.write("---\n\n")
    
    def write_statistics(self, stats: Dict):
        """Write processing statistics"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write("## Processing Statistics\n\n")
            
            for key, value in stats.items():
                if isinstance(value, float):
                    f.write(f"- **{key.replace('_', ' ').title()}:** {value:.2f}\n")
                else:
                    f.write(f"- **{key.replace('_', ' ').title()}:** {value}\n")
            
            f.write("\n---\n\n")
    
    def write_summary_section(self, summary_short: str, summary_long: str = None):
        """Write final summaries"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write("## Summary\n\n")
            f.write("### Short Summary\n\n")
            f.write(f"{summary_short}\n\n")
            
            if summary_long:
                f.write("### Detailed Summary\n\n")
                f.write(f"{summary_long}\n\n")
            
            f.write("---\n\n")
    
    def write_custom_section(self, title: str, content: str):
        """Write a custom section"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(f"## {title}\n\n")
            f.write(f"{content}\n\n")
            f.write("---\n\n")
    
    def write_completion_marker(self):
        """Mark the report as completed"""
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(f"**Analysis Complete** - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
