"""kukkiri TPU/JAX acceleration package for Google Cloud TPU (v6e Trillium / v5e / Colab TPU).

All TPU-specific JAX models, XLA optimizations, video transcoding adapters, and
Colab tooling live under this package without mutating the upstream CUDA codebase.
"""

from __future__ import annotations

__all__ = [
    "TpuConfig",
    "TpuDeviceInfo",
    "detect_tpu",
    "restore_video",
]


def __getattr__(name: str):
    if name in ("TpuDeviceInfo", "detect_tpu"):
        from tpu import runtime

        return getattr(runtime, name)
    if name in ("TpuConfig", "restore_video"):
        from tpu import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module 'tpu' has no attribute {name!r}")
