"""Weight-free LTX attention benchmark with a small independent FP32 check."""

from __future__ import annotations

import math
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

from typing import Literal

from tpu.ltx_attention import AttentionBackend, ltx_attention

BenchmarkAttentionBackend = AttentionBackend | Literal["all"]


def _check_sample(q, k, v, y):
    # Compare a few rows of the first head against *all* valid keys. Bound
    # the host reference even for a 53k-token full-frame sequence.
    half = q.shape[1] // 2
    rows = np.unique(np.linspace(0, half - 1, 5, dtype=np.int32))
    rows = np.concatenate([rows, rows + half])
    q0, k0, v0, y0 = jax.device_get((q[0, rows, 0], k[0, :, 0], v[0, :, 0], y[0, rows, 0]))
    scores = q0.astype(np.float32) @ k0.astype(np.float32).T / math.sqrt(q.shape[-1])
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    ref = (prob / prob.sum(axis=-1, keepdims=True)) @ v0.astype(np.float32)
    diff = np.abs(y0.astype(np.float32) - ref)
    if not np.isfinite(diff).all() or diff.max() > 0.02:
        raise RuntimeError(f"LTX attention check failed (max absolute error {diff.max()})")
    return float(diff.max())


def _benchmark_single(*, frames: int, height: int, width: int, heads: int, runs: int, backend: AttentionBackend):
    """Report synchronized timings for both projections, excluding random input generation."""
    if min(frames, height, width, heads, runs) < 1:
        raise ValueError("frames, resolution, heads and runs must be positive")
    if backend == "auto":
        backend = "pallas" if jax.default_backend() == "tpu" else "jax"
    if backend in ("pallas", "flash") and jax.default_backend() != "tpu":
        raise ValueError(f"--attention {backend} requires a TPU")
    half = (1 + math.ceil((frames - 1) / 8)) * math.ceil(height / 32) * math.ceil(width / 32)
    report = {"backend": backend, "device": jax.devices()[0].device_kind, "heads": heads, "frames": frames}

    def sample(seed, n):
        return jax.random.normal(jax.random.PRNGKey(seed), (1, n, heads, 128), dtype=jnp.bfloat16)

    q = sample(0, 2 * half)
    for name, n, valid in (("video", 2 * half, np.int32(half)), ("text", 1024, None)):
        k, v = sample(1, n), sample(2, n)
        jax.block_until_ready((q, k, v))
        run = jax.jit(lambda q, k, v, count: ltx_attention(q, k, v, valid_tokens=count, backend=backend))
        start = time.perf_counter()
        compiled = run.lower(q, k, v, valid).compile()
        compile_s = time.perf_counter() - start
        y = compiled(q, k, v, valid).block_until_ready()
        error = _check_sample(q, k, v, y)
        del y
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            compiled(q, k, v, valid).block_until_ready()
            times.append(time.perf_counter() - start)
        memory = compiled.memory_analysis()
        report[name] = {
            "query_tokens": 2 * half,
            "key_tokens": n,
            "compile_s": round(compile_s, 4),
            "median_ms": round(statistics.median(times) * 1000, 3),
            "compiler_temp_bytes": getattr(memory, "temp_size_in_bytes", None),
            "sample_max_abs_error": error,
        }
        del k, v, compiled
    return report


def benchmark_attention(
    *,
    frames: int,
    height: int,
    width: int,
    heads: int,
    runs: int,
    backend: BenchmarkAttentionBackend,
):
    """Benchmark one LTX attention backend or compare all available backends ('all')."""
    if backend != "all":
        return _benchmark_single(
            frames=frames, height=height, width=width, heads=heads, runs=runs, backend=backend,
        )
    if min(frames, height, width, heads, runs) < 1:
        raise ValueError("frames, resolution, heads and runs must be positive")
    candidates: tuple[AttentionBackend, ...] = (
        ("pallas", "flash", "jax") if jax.default_backend() == "tpu" else ("jax",)
    )
    results: dict[str, dict] = {}
    for name in candidates:
        try:
            results[name] = _benchmark_single(
                frames=frames, height=height, width=width, heads=heads, runs=runs, backend=name,
            )
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    summary: dict[str, str] = {}
    for kind in ("video", "text"):
        ok = [(k, v[kind]["median_ms"]) for k, v in results.items() if kind in v]
        if ok:
            summary[f"fastest_{kind}"] = min(ok, key=lambda item: item[1])[0]
    return {
        "device": jax.devices()[0].device_kind,
        "frames": frames,
        "resolution": f"{width}x{height}",
        "heads": heads,
        "results": results,
        "summary": summary,
    }
