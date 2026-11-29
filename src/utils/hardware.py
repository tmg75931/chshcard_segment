"""하드웨어(RTX 4060 GPU / 24스레드 CPU / 32GB RAM) 감지 및 안전한 자원 관리 유틸리티."""

from __future__ import annotations

import gc
import os
from typing import Any


def get_recommended_cpu_threads(max_threads: int = 20, reserve: int = 4) -> int:
    """시스템 논리 코어 수에서 OS 여유 스레드를 남긴 최적 CPU 스레드 수 반환."""
    total = os.cpu_count() or 8
    return max(2, min(max_threads, total - reserve))


def detect_torch_cuda() -> dict[str, Any]:
    """PyTorch CUDA 가용성, GPU 명칭, VRAM(MB), bf16 지원 여부 진단."""
    info: dict[str, Any] = {
        "available": False,
        "device_name": None,
        "vram_total_mb": 0.0,
        "vram_free_mb": 0.0,
        "bf16_supported": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            free_b, total_b = torch.cuda.mem_get_info(idx)
            info["available"] = True
            info["device_name"] = props.name
            info["vram_total_mb"] = round(total_b / (1024 * 1024), 1)
            info["vram_free_mb"] = round(free_b / (1024 * 1024), 1)
            info["bf16_supported"] = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        pass
    return info


def has_cuda_gpu() -> bool:
    """CUDA GPU 사용 가능 여부 확인 (PyTorch 우선, 미설치 시 nvidia-smi 폴백)."""
    t_info = detect_torch_cuda()
    if t_info["available"]:
        return True
    try:
        import subprocess

        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def cleanup_gpu() -> None:
    """Fold 종료 후 Python GC 및 PyTorch CUDA 캐시 메모리 강제 회수 (8GB VRAM OOM 방지)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_hardware_summary() -> dict[str, Any]:
    """현재 실행 환경의 CPU/RAM/GPU 요약 딕셔너리 반환."""
    t_info = detect_torch_cuda()
    ram_gb = -1.0
    try:
        import psutil

        ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass
    return {
        "cpu_logical_cores": os.cpu_count() or -1,
        "recommended_threads": get_recommended_cpu_threads(),
        "ram_total_gb": ram_gb,
        "cuda_available": t_info["available"] or has_cuda_gpu(),
        "gpu_name": t_info["device_name"],
        "vram_total_mb": t_info["vram_total_mb"],
        "bf16_supported": t_info["bf16_supported"],
    }
