"""GPU / host resource snapshot for /health."""
import psutil
import torch

GB = 1024**3

try:
    import pynvml

    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # pragma: no cover - NVML missing is non-fatal
    pynvml, _NVML = None, None


def snapshot() -> dict:
    s = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_alloc_gb": round(torch.cuda.memory_allocated() / GB, 2),
        "torch_reserved_gb": round(torch.cuda.memory_reserved() / GB, 2),
        "ram_used_gb": round((psutil.virtual_memory().total - psutil.virtual_memory().available) / GB, 2),
        "ram_total_gb": round(psutil.virtual_memory().total / GB, 2),
    }
    if _NVML is not None:
        m = pynvml.nvmlDeviceGetMemoryInfo(_NVML)
        s.update(
            vram_used_gb=round(m.used / GB, 2),
            vram_total_gb=round(m.total / GB, 2),
            gpu_util_pct=pynvml.nvmlDeviceGetUtilizationRates(_NVML).gpu,
            gpu_temp_c=pynvml.nvmlDeviceGetTemperature(_NVML, pynvml.NVML_TEMPERATURE_GPU),
        )
    return s
