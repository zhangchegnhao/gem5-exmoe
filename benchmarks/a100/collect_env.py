"""Read-only environment capture. Does not change clocks, power limits or processes."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def capture(argv: list[str], cwd: Path | None = None) -> dict:
    try:
        result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, timeout=15)
        return {"argv": argv, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": argv, "error": str(exc)}


def collect_environment() -> dict:
    root = Path(__file__).resolve().parent
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "selected_environment": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG",
            "OMP_NUM_THREADS", "NVIDIA_TF32_OVERRIDE", "PYTORCH_CUDA_ALLOC_CONF")},
        "git_head": capture(["git", "rev-parse", "HEAD"], root),
        "git_status": capture(["git", "status", "--short"], root),
        "packages": capture([sys.executable, "-m", "pip", "freeze"]),
        "nvidia_smi": capture(["nvidia-smi"]),
        "gpu_telemetry": capture(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,pci.bus_id,memory.total,memory.used,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,utilization.gpu", "--format=csv"]),
        "nvidia_smi_xml": capture(["nvidia-smi", "-q", "-x"]),
        "compute_processes": capture(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory", "--format=csv"]),
        "nvcc": capture(["nvcc", "--version"]),
    }
