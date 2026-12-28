from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import threading
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


class Device(str, Enum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


def env_problem() -> str | None:
    env = os.environ.get("KUKKIRI_DEVICE")
    if env and env not in [d.value for d in Device]:
        return f"KUKKIRI_DEVICE is {env}: it must be one of {', '.join(d.value for d in Device)}, or unset"
    return None


def pick() -> Device:
    env = os.environ.get("KUKKIRI_DEVICE")
    if env:
        return Device(env)
    import torch

    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        return Device.MPS
    return Device.CUDA


GPU_CHOICE_VARS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
INTEGRATED_NAME = re.compile(r"Radeon(\s*\(TM\))?\s+(\d{3,4}[MS]\s+)?Graphics\s*$", re.IGNORECASE)
GPU_LIST_TIMEOUT_S = 15
GPU_LIST_MARK = "KUKKIRI_GPUS="
GPU_LIST_CODE = """
import json, torch
gpus = []
if torch.version.hip is not None:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gpus.append({"name": p.name, "memory": p.total_memory, "integrated": getattr(p, "is_integrated", None)})
print(%r + json.dumps(gpus))
""" % GPU_LIST_MARK


def _integrated(gpu: dict) -> bool:
    return bool(gpu["integrated"]) or bool(INTEGRATED_NAME.search(gpu["name"]))


def discrete_gpu(gpus: list[dict]) -> int | None:
    cards = [i for i, g in enumerate(gpus) if not _integrated(g)]
    if not gpus or not _integrated(gpus[0]) or not cards:
        return None
    return max(cards, key=lambda i: (gpus[i]["memory"], -i))


def _amd_gpus() -> list[dict]:
    import json
    import subprocess

    out = subprocess.run([sys.executable, "-c", GPU_LIST_CODE], capture_output=True, encoding="utf-8", errors="replace",
                         stdin=subprocess.DEVNULL, timeout=GPU_LIST_TIMEOUT_S, check=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    line = next(line for line in out.splitlines() if line.startswith(GPU_LIST_MARK))
    return [{"name": str(g["name"]), "memory": int(g["memory"]), "integrated": g["integrated"]}
            for g in json.loads(line[len(GPU_LIST_MARK):])]


def use_discrete_amd_gpu() -> str | None:
    from kukkiri import _rocm_torch

    if os.environ.get("KUKKIRI_DEVICE") not in (None, "", Device.CUDA.value) or any(v in os.environ for v in GPU_CHOICE_VARS):
        return None
    try:
        if not _rocm_torch():
            return None
        gpus = _amd_gpus()
        use = discrete_gpu(gpus)
    except Exception:
        return None
    if use is None:
        return None
    os.environ["HIP_VISIBLE_DEVICES"] = str(use)
    return (f"AMD: using GPU {use} ({gpus[use]['name']}, {gpus[use]['memory'] / 2**30:.0f} GB); GPU 0 "
            f"({gpus[0]['name']}) is integrated. Set HIP_VISIBLE_DEVICES to choose another")


def rocm() -> bool:
    if pick() is not Device.CUDA:
        return False
    if os.environ.get("KUKKIRI_ROCM") == "1":
        return True
    import torch

    return torch.version.hip is not None


def nvidia() -> bool:
    return pick() is Device.CUDA and not rocm()


_nv_video: bool | None = None


def nv_video() -> bool:
    global _nv_video
    if _nv_video is None:
        _nv_video = nvidia() and _nv_video_libs()
        if not _nv_video and nvidia():
            import torch

            if torch.cuda.is_available():
                logging.getLogger(__name__).warning(
                    "NVIDIA's video decoder/encoder libraries (nvcuvid, nvidia-encode) are not available here, as in a "
                    "container without the driver's video capability: video is read and written by ffmpeg on the CPU "
                    "(slower)")
    return _nv_video


def _nv_video_libs() -> bool:
    import ctypes

    names = ("nvcuvid.dll", "nvEncodeAPI64.dll") if sys.platform == "win32" else ("libnvcuvid.so.1", "libnvidia-encode.so.1")
    try:
        for name in names:
            ctypes.CDLL(name)
    except OSError:
        return False
    return True


def half_broken() -> bool:
    env = os.environ.get("KUKKIRI_FP32")
    if env:
        return env == "1"
    if not nvidia():
        return False
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
        return False
    return not re.search(r"RTX|TITAN|\bT4\b", torch.cuda.get_device_name())


_lock = threading.RLock()


def gpu_lock():
    return contextlib.nullcontext() if pick() is Device.CUDA else _lock


def cuda_stream(**kw):
    import torch

    on = pick() is Device.CUDA and torch.cuda.is_available()
    return torch.cuda.stream(torch.cuda.Stream(**kw)) if on else contextlib.nullcontext()


def on_stream(stream):
    import torch

    return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()


def cuda_record(t: torch.Tensor) -> None:
    if t.is_cuda:
        import torch

        t.record_stream(torch.cuda.current_stream())
