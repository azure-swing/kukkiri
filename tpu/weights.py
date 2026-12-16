"""Zero-PyTorch safetensors loader, LoRA merger, and weight download wrapper for TPU/JAX.

Reuses ``kukkiri.weights`` for Hugging Face downloads, SHA-256 verification, and
shared-file layout, while reading safetensors directly into NumPy/JAX arrays with
native BF16 support (via uint16 bitcast) and zero PyTorch dependency.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from kukkiri import weights as kweights

logger = logging.getLogger(__name__)

_ST_DTYPE_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "F64": np.float64,
    "I8": np.int8,
    "U8": np.uint8,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "BOOL": np.bool_,
    "BF16": np.uint16,  # bitcast to jnp.bfloat16 when converting to JAX
}


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Read only the JSON header and metadata of a safetensors file without loading data."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", None) or {}
    return header, meta, 8 + n


def read_safetensors_numpy(
    path: Path,
    *,
    prefix: str = "",
    keep_fn=None,
) -> tuple[dict[str, tuple[np.ndarray, str]], dict[str, Any]]:
    """Read tensors from safetensors into raw NumPy arrays (BF16 kept as uint16 views).

    Returns ``(tensors, metadata)`` where ``tensors[stripped_key] = (np_array, st_dtype_str)``.
    """
    header, meta, base = read_safetensors_header(path)
    out: dict[str, tuple[np.ndarray, str]] = {}
    with open(path, "rb") as f:
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if prefix and not name.startswith(prefix):
                continue
            stripped = name.removeprefix(prefix) if prefix else name
            if keep_fn is not None and not keep_fn(stripped):
                continue
            a, b = info["data_offsets"]
            dtype_str = info["dtype"]
            np_dtype = _ST_DTYPE_TO_NP[dtype_str]
            f.seek(base + a)
            raw = f.read(b - a)
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(info["shape"]).copy()
            out[stripped] = (arr, dtype_str)
    return out, meta


def raw_to_jax(arr: np.ndarray, dtype_str: str, target_dtype: jnp.dtype | None = None) -> jax.Array:
    """Convert a raw NumPy array + safetensors dtype tag into a JAX array."""
    if dtype_str == "BF16":
        x = jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
    else:
        x = jnp.asarray(arr)
    if target_dtype is not None and x.dtype != target_dtype:
        x = x.astype(target_dtype)
    return x


def raw_to_f32_np(arr: np.ndarray, dtype_str: str) -> np.ndarray:
    """Convert raw NumPy array (including uint16-encoded BF16) to FP32 NumPy array on CPU."""
    if dtype_str == "BF16":
        u32 = arr.astype(np.uint32) << 16
        return u32.view(np.float32)
    return arr.astype(np.float32, copy=False)


def merge_lora_into_state_numpy(
    state: dict[str, tuple[np.ndarray, str]],
    adapter_path: Path,
    extra: float,
) -> int:
    """Merge a kiyo-ltx LoRA adapter into INT8/BF16 weights in-place on host RAM.

    Matches ``kukkiri.ltx._merge_adapter`` and ``_merge_pair``:
    - Computes ``delta = (lora_B @ lora_A) * extra`` in FP32.
    - If target weight is INT8 with ``weight_scale``, dequantizes -> adds delta ->
      requantizes per-output-channel to INT8 with updated FP32 ``weight_scale``.
    - Uses JAX on TPU/accelerator for the matmul when available for high speed.
    """
    if extra == 0.0:
        return 0
    if not Path(adapter_path).is_file():
        raise RuntimeError(
            f"the kiyo-ltx adapter is missing ({adapter_path}); download it with the model weights"
        )
    lora_tensors, _ = read_safetensors_numpy(adapter_path)
    done = 0

    @jax.jit
    def _merge_int8_jit(w_i8, w_sc, lora_a, lora_b, scale_f):
        delta = jnp.matmul(lora_b.astype(jnp.float32), lora_a.astype(jnp.float32)) * scale_f
        full = w_i8.astype(jnp.float32) * w_sc.astype(jnp.float32)[:, None] + delta
        new_scale = jnp.maximum(jnp.max(jnp.abs(full), axis=1), 1e-12) / 127.0
        new_w = jnp.clip(jnp.round(full / new_scale[:, None]), -127.0, 127.0).astype(jnp.int8)
        return new_w, new_scale.astype(jnp.float32)

    @jax.jit
    def _merge_fp_jit(w_fp, lora_a, lora_b, scale_f):
        delta = jnp.matmul(lora_b.astype(jnp.float32), lora_a.astype(jnp.float32)) * scale_f
        return w_fp.astype(jnp.float32) + delta

    for a_key in [k for k in lora_tensors if k.endswith(".lora_A.weight")]:
        name = a_key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
        w_key = f"{name}.weight"
        sc_key = f"{name}.weight_scale"
        if w_key not in state:
            raise RuntimeError(f"the kiyo-ltx adapter does not fit this model ({name} missing)")
        b_key = a_key.replace("lora_A", "lora_B")
        a_jax = raw_to_jax(*lora_tensors[a_key])
        b_jax = raw_to_jax(*lora_tensors[b_key])

        w_arr, w_dt = state[w_key]
        if sc_key in state:
            sc_arr, sc_dt = state[sc_key]
            new_w, new_sc = _merge_int8_jit(
                jnp.asarray(w_arr, dtype=jnp.int8),
                raw_to_jax(sc_arr, sc_dt, jnp.float32),
                a_jax,
                b_jax,
                jnp.float32(extra),
            )
            state[w_key] = (np.asarray(new_w, dtype=np.int8), "I8")
            state[sc_key] = (np.asarray(new_sc, dtype=np.float32), "F32")
        else:
            merged = _merge_fp_jit(raw_to_jax(w_arr, w_dt), a_jax, b_jax, jnp.float32(extra))
            if w_dt == "BF16":
                bf = merged.astype(jnp.bfloat16)
                u16 = jax.lax.bitcast_convert_type(bf, jnp.uint16)
                state[w_key] = (np.asarray(u16, dtype=np.uint16), "BF16")
            else:
                state[w_key] = (np.asarray(merged, dtype=_ST_DTYPE_TO_NP[w_dt]), w_dt)
        done += 1

    if not done:
        raise RuntimeError("the kiyo-ltx adapter file holds no adapter pairs")
    logger.info("TPU weights: merged %d LoRA pairs (extra=%.3f)", done, extra)
    return done


def ensure_weights(
    weights_dir: Path | None,
    model: str = "kiyo-ltx-v1.1",
    *,
    download_missing: bool = True,
    log=print,
) -> tuple[Path, str]:
    """Ensure model weights exist on disk (downloading via kukkiri.weights if needed)."""
    version = kweights.version_of(model)
    dest = Path(weights_dir) if weights_dir else kweights.default_dir(version)
    if download_missing and kweights.missing(dest, version):
        kweights.download(dest, version=version, log=log)
    return dest, version


def detector_onnx_path(weights_dir: Path, version: str) -> Path:
    """Locate the official exported RF-DETR FP16 ONNX model for restoration."""
    rdir = kweights.restore_detector_dir(weights_dir)
    rel = kweights.onnx_name(version)
    cand = rdir / rel
    if cand.is_file():
        return cand
    cand2 = Path(weights_dir) / rel
    if cand2.is_file():
        return cand2
    # Fallback search for any .onnx inside restore_detector_dir or weights_dir
    for base in (rdir, Path(weights_dir)):
        found = sorted(base.rglob("*.onnx"))
        if found:
            return found[0]
    raise FileNotFoundError(
        f"No RF-DETR ONNX model found under {weights_dir}. Run `python -m tpu download-weights --model kiyo-{version}`."
    )
