import os
import subprocess
from typing import Optional

try:
    import pynvml
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False

class GPUMonitor:
    def __init__(self, device_index: int = 0, threshold: float = 0.5):
        self.device_index = device_index
        self.threshold = threshold
        self._nvml_inited = False
        if _HAS_NVML:
            try:
                pynvml.nvmlInit()
                self._nvml_inited = True
            except Exception:
                self._nvml_inited = False

    def get_usage(self) -> Optional[float]:
        """
        Returns GPU memory utilization as a fraction (0..1), or None if unknown
        """
        # Try NVML first
        if self._nvml_inited:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                if mem.total > 0:
                    return mem.used / float(mem.total)
            except Exception:
                pass
        
        # Fallback to nvidia-smi
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                    f"-i={self.device_index}",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                used_str, total_str = out.split(",")
                used = float(used_str.strip())
                total = float(total_str.strip())
                if total > 0:
                    return used / total
        except Exception:
            pass
        return None

    def above_threshold(self) -> bool:
        usage = self.get_usage()
        return usage is not None and usage >= self.threshold

    def usage_percent(self) -> Optional[float]:
        u = self.get_usage()
        return None if u is None else (u * 100.0)

