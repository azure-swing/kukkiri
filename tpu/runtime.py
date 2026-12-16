"""TPU/JAX runtime configuration, persistent XLA cache, device probing, and static bucketing."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp

logger = logging.getLogger(__name__)

# Frame-count buckets for LTX-2.5 (all satisfy 8k + 1 required by the causal 3D VAE).
# Using a small fixed set of buckets avoids repeated XLA recompilation on variable clip lengths.
DEFAULT_LTX_FRAME_BUCKETS: tuple[int, ...] = (17, 33, 49, 65, 81, 97)

# Frame-count buckets for BasicVSR++ (kiyo-v4).
DEFAULT_VSR_FRAME_BUCKETS: tuple[int, ...] = (16, 32, 64, 96)


@dataclass(frozen=True)
class TpuDeviceInfo:
    backend: str
    device_count: int
    device_kind: str
    is_tpu: bool
    is_v6e: bool
    hbm_gb_per_chip: float | None

    @property
    def summary(self) -> str:
        mem = f", ~{self.hbm_gb_per_chip:.0f} GB HBM/chip" if self.hbm_gb_per_chip else ""
        return f"{self.device_kind} x{self.device_count} (backend={self.backend}{mem})"


def configure_xla_cache(cache_dir: str | Path | None = None) -> Path:
    """Enable JAX persistent compilation cache so XLA programs survive restarts (e.g. Colab Drive)."""
    if cache_dir is None:
        env = os.environ.get("KUKKIRI_XLA_CACHE") or os.environ.get("JAX_COMPILATION_CACHE_DIR")
        cache_dir = Path(env) if env else Path.home() / ".cache" / "kukkiri" / "xla_cache"
    path = Path(cache_dir)
    path.mkdir(parents=True, exist_ok=True)
    try:
        jax.config.update("jax_compilation_cache_dir", str(path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.5)
    except Exception as e:  # pragma: no cover - defensive across JAX versions
        logger.debug("could not configure JAX compilation cache: %s", e)
    return path


def _estimate_hbm_gb(device) -> float | None:
    try:
        stats = device.memory_stats()
        if stats and "bytes_limit" in stats:
            return float(stats["bytes_limit"]) / (1024**3)
    except Exception:
        pass
    kind = str(getattr(device, "device_kind", "")).lower()
    if "v6" in kind or "trillium" in kind:
        return 32.0
    if "v5e" in kind or "v5 lite" in kind:
        return 16.0
    if "v5p" in kind:
        return 95.0
    if "v4" in kind:
        return 32.0
    return None


def detect_tpu() -> TpuDeviceInfo:
    """Probe active JAX devices and summarize TPU capabilities."""
    backend = jax.default_backend()
    devices = jax.devices()
    first = devices[0]
    kind = str(getattr(first, "device_kind", backend))
    is_tpu = backend == "tpu"
    is_v6e = is_tpu and ("v6" in kind.lower() or "trillium" in kind.lower())
    hbm = _estimate_hbm_gb(first)
    return TpuDeviceInfo(
        backend=backend,
        device_count=len(devices),
        device_kind=kind,
        is_tpu=is_tpu,
        is_v6e=is_v6e,
        hbm_gb_per_chip=hbm,
    )


def select_bucket(length: int, buckets: tuple[int, ...]) -> int:
    """Pick the smallest static bucket >= length, or align to the step if length exceeds max bucket."""
    for b in buckets:
        if length <= b:
            return b
    # For lengths larger than the preset table (e.g. custom long clips), align to 8k + 1 if LTX-like.
    if buckets and (buckets[-1] - 1) % 8 == 0:
        return 8 * -(-(length - 1) // 8) + 1
    return length


def preferred_compute_dtype(info: TpuDeviceInfo | None = None) -> jnp.dtype:
    """BF16 on TPU/modern GPU, FP32 on CPU if BF16 emulation is undesirable."""
    info = info or detect_tpu()
    if info.is_tpu or info.backend == "gpu":
        return jnp.bfloat16
    return jnp.bfloat16 if os.environ.get("KUKKIRI_TPU_CPU_BF16") == "1" else jnp.float32


def put_on_device(tree, device=None):
    """Move a JAX PyTree onto a specific device (defaults to device 0)."""
    dev = device if device is not None else jax.devices()[0]
    return jax.device_put(tree, dev)


def clear_caches() -> None:
    """Release JAX JIT/backend caches and trigger Python GC."""
    import gc

    jax.clear_caches()
    gc.collect()
