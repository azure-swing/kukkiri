"""Pure JAX implementation of LTX-2.5 22B Distilled Video-Only DiT Transformer.

The 48 blocks share a single scan body. Weights stay INT8 with W8A16 or
W8A8 projections. The release prompt can be cached for both Euler sigmas.

Architecture details from ``ltx_core`` commit ``f0f2f860`` include
   - Split & Interleaved 3D RoPE with float64 frequency grid
   - Cross-attention AdaLN (9-param ``scale_shift_table`` + ``prompt_adaln_single``)
   - Per-head gated attention (``2.0 * sigmoid(to_gate_logits(x))``)
   - Keyframe absolute position embedding (``keyframes_abs_pos_embedding``)
   - ``ff_bias=False`` / ``True`` auto-detected from metadata
"""

from __future__ import annotations

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tpu.ltx_attention import (
    AttentionBackend,
    flash_attention_bhtd,
    flash_attention_prepadded,
    ltx_attention,
    pallas_adaln_rmsnorm_quant_btd,
    pallas_gate_quant_bhtd_to_btd,
    pallas_gelu_quant_btd,
    pallas_q_norm_bhtd,
    pallas_qkv_norm_rope_pad,
    prepare_flash_state,
)
from tpu.ops import (
    QuantMode,
    gelu_tanh,
    layer_norm_no_affine,
    linear,
    quantize_activations_i8,
    quantized_linear,
    quantized_linear_prequant,
    rms_norm,
    silu,
)
from tpu.weights import (
    merge_lora_into_state_numpy,
    merge_stacked_lora,
    raw_to_f32_np,
    raw_to_jax,
    read_safetensors_numpy,
)

logger = logging.getLogger(__name__)

PREFIX = "model.diffusion_model."


@dataclass(frozen=True)
class LtxTransformerConfig:
    num_attention_heads: int = 32
    attention_head_dim: int = 128
    in_channels: int = 128
    out_channels: int = 128
    num_layers: int = 48
    cross_attention_dim: int = 4096
    norm_eps: float = 1e-6
    positional_embedding_theta: float = 10000.0
    positional_embedding_max_pos: tuple[int, int, int] = (20, 2048, 2048)
    timestep_scale_multiplier: float = 1000.0
    use_middle_indices_grid: bool = True
    rope_type: str = "split"
    double_precision_rope: bool = True
    apply_gated_attention: bool = True
    cross_attention_adaln: bool = True
    use_prompt_adaln_single: bool = True
    ff_bias: bool = False
    use_keyframes_abs_pos_embedding: bool = True
    attention_backend: AttentionBackend = "auto"

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def adaln_coeff(self) -> int:
        return 9 if self.cross_attention_adaln else 6

    @classmethod
    def from_metadata(cls, meta: dict[str, Any]) -> "LtxTransformerConfig":
        cfg_raw = meta.get("config")
        if isinstance(cfg_raw, str):
            cfg_raw = json.loads(cfg_raw)
        tr = (cfg_raw or {}).get("transformer", {})
        if not tr:
            return cls()
        max_pos = tr.get("positional_embedding_max_pos", [20, 2048, 2048])
        return cls(
            num_attention_heads=int(tr.get("num_attention_heads", 32)),
            attention_head_dim=int(tr.get("attention_head_dim", 128)),
            in_channels=int(tr.get("in_channels", 128)),
            out_channels=int(tr.get("out_channels", 128)),
            num_layers=int(tr.get("num_layers", 48)),
            cross_attention_dim=int(tr.get("cross_attention_dim", 4096)),
            norm_eps=float(tr.get("norm_eps", 1e-6)),
            positional_embedding_theta=float(tr.get("positional_embedding_theta", 10000.0)),
            positional_embedding_max_pos=(int(max_pos[0]), int(max_pos[1]), int(max_pos[2])),
            timestep_scale_multiplier=float(tr.get("timestep_scale_multiplier", 1000.0)),
            use_middle_indices_grid=bool(tr.get("use_middle_indices_grid", True)),
            rope_type=str(tr.get("rope_type", "split")),
            double_precision_rope=tr.get("frequencies_precision", False) == "float64",
            apply_gated_attention=bool(tr.get("apply_gated_attention", False)),
            cross_attention_adaln=bool(tr.get("cross_attention_adaln", False)),
            use_prompt_adaln_single=bool(tr.get("use_prompt_adaln_single", True)),
            ff_bias=bool(tr.get("ff_bias", True)),
            use_keyframes_abs_pos_embedding=bool(tr.get("use_keyframes_abs_pos_embedding", False)),
        )


# ---------------------------------------------------------------------------
# Sinusoidal Timestep Embedding & AdaLN-Single
# ---------------------------------------------------------------------------


def get_timestep_embedding(
    timesteps: jax.Array,
    embedding_dim: int = 256,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> jax.Array:
    """Exact match to ``ltx_core.model.transformer.timestep_embedding.get_timestep_embedding``."""
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * jnp.arange(half_dim, dtype=jnp.float32)
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = jnp.exp(exponent)
    emb = timesteps.astype(jnp.float32)[:, None] * emb[None, :]
    emb = scale * emb
    if flip_sin_to_cos:
        return jnp.concatenate([jnp.cos(emb), jnp.sin(emb)], axis=-1)
    return jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)


def apply_adaln_single(
    timesteps_1d: jax.Array,
    p: dict[str, jax.Array],
    hidden_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    t_proj = get_timestep_embedding(timesteps_1d, embedding_dim=256, flip_sin_to_cos=True, downscale_freq_shift=0.0)
    h = linear(t_proj.astype(hidden_dtype), p["t_lin1_w"], p["t_lin1_b"])
    h = silu(h)
    emb = linear(h, p["t_lin2_w"], p["t_lin2_b"])
    mod = linear(silu(emb), p["lin_w"], p["lin_b"])
    return mod, emb


# ---------------------------------------------------------------------------
# 3D Rotary Position Embeddings (Split & Interleaved)
# ---------------------------------------------------------------------------


def precompute_rope_freqs(
    positions: jax.Array,
    cfg: LtxTransformerConfig,
    out_dtype: jnp.dtype = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Compute 3D RoPE ``(cos, sin)`` matching ``ltx_core.model.transformer.rope.precompute_freqs_cis``.

    Args:
        positions: ``(B, 3, T, 2)`` float32 pixel/time bounds ``[start, end)``.

    Returns:
        For ``rope_type == "split"``: ``(cos, sin)`` each shaped ``(B, T, H, D//2)``.
        For ``rope_type == "interleaved"``: ``(cos, sin)`` each shaped ``(B, T, inner_dim)``.
    """
    n_pos_dims = positions.shape[1]
    n_elem = 2 * n_pos_dims
    theta = cfg.positional_embedding_theta
    inner_dim = cfg.inner_dim
    num_freqs = inner_dim // n_elem

    # Match generate_freq_grid_np (float64) vs generate_freq_grid_pytorch (float32)
    if cfg.double_precision_rope:
        pow_idx = np.power(
            theta,
            np.linspace(0.0, 1.0, num_freqs, dtype=np.float64),
        )
        indices = jnp.asarray((pow_idx * (math.pi / 2.0)).astype(np.float32))
    else:
        lin = jnp.linspace(0.0, 1.0, num_freqs, dtype=jnp.float32)
        indices = (theta ** lin) * (math.pi / 2.0)

    if cfg.use_middle_indices_grid:
        grid = (positions[..., 0] + positions[..., 1]) * 0.5  # (B, 3, T)
    else:
        grid = positions[..., 0]

    max_pos = jnp.asarray(cfg.positional_embedding_max_pos, dtype=jnp.float32)[None, :, None]
    frac = jnp.transpose(grid.astype(jnp.float32) / max_pos, (0, 2, 1))  # (B, T, 3)

    # freqs: (B, T, 3, num_freqs) -> transpose(-1, -2) -> (B, T, num_freqs, 3) -> flatten -> (B, T, num_freqs*3)
    freqs = (indices[None, None, None, :] * (frac[..., None] * 2.0 - 1.0))
    freqs = jnp.transpose(freqs, (0, 1, 3, 2)).reshape(positions.shape[0], positions.shape[2], -1)

    if cfg.rope_type == "split":
        cos_f = jnp.cos(freqs)
        sin_f = jnp.sin(freqs)
        pad_size = (inner_dim // 2) - freqs.shape[-1]
        if pad_size > 0:
            b, t = cos_f.shape[:2]
            cos_f = jnp.concatenate([jnp.ones((b, t, pad_size), dtype=cos_f.dtype), cos_f], axis=-1)
            sin_f = jnp.concatenate([jnp.zeros((b, t, pad_size), dtype=sin_f.dtype), sin_f], axis=-1)
        b, t = cos_f.shape[:2]
        cos_f = cos_f.reshape(b, t, cfg.num_attention_heads, -1)
        sin_f = sin_f.reshape(b, t, cfg.num_attention_heads, -1)
        return cos_f.astype(out_dtype), sin_f.astype(out_dtype)

    cos_f = jnp.repeat(jnp.cos(freqs), 2, axis=-1)
    sin_f = jnp.repeat(jnp.sin(freqs), 2, axis=-1)
    pad_size = inner_dim % n_elem
    if pad_size > 0:
        b, t = cos_f.shape[:2]
        cos_f = jnp.concatenate([jnp.ones((b, t, pad_size), dtype=cos_f.dtype), cos_f], axis=-1)
        sin_f = jnp.concatenate([jnp.zeros((b, t, pad_size), dtype=sin_f.dtype), sin_f], axis=-1)
    return cos_f.astype(out_dtype), sin_f.astype(out_dtype)


def apply_rope(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    rope_type: str,
    heads: int,
) -> jax.Array:
    """Apply rotary embedding to ``x`` of shape ``(B, T, inner_dim)`` in FP32, casting back to ``x.dtype``.

    For split RoPE with ``head_dim == 128`` on TPU, we keep the trailing lane
    dimension at full 128 width via rotate-half multiplication instead of
    reshaping to ``(..., 2, 64)``, avoiding 64-lane sub-tile padding on MXU/VPU.
    """
    b, t, d = x.shape
    orig_dtype = x.dtype
    # The target and IC-LoRA reference share coordinates. Broadcast a single
    # frequency grid across the two halves without storing a second copy.
    length = cos.shape[1]
    x_f32 = x.astype(jnp.float32).reshape(b, -1, length, d)
    cos_f32 = cos.astype(jnp.float32)[:, None]
    sin_f32 = sin.astype(jnp.float32)[:, None]
    if rope_type == "split":
        hd = d // heads
        half = hd // 2
        if hd >= 128:
            xh = x_f32.reshape(b, -1, length, heads, hd)
            c_full = jnp.concatenate([cos_f32, cos_f32], axis=-1)
            s_full = jnp.concatenate([sin_f32, sin_f32], axis=-1)
            x_rot = jnp.concatenate([-xh[..., half:], xh[..., :half]], axis=-1)
            return (xh * c_full + x_rot * s_full).reshape(b, t, d).astype(orig_dtype)
        xh = x_f32.reshape(b, -1, length, heads, 2, half)
        x1 = xh[..., 0, :]
        x2 = xh[..., 1, :]
        o1 = x1 * cos_f32 - x2 * sin_f32
        o2 = x2 * cos_f32 + x1 * sin_f32
        return jnp.concatenate([o1, o2], axis=-1).reshape(b, t, d).astype(orig_dtype)
    # Interleaved
    xr = x_f32.reshape(b, -1, length, d // 2, 2)
    x_rot = jnp.stack([-xr[..., 1], xr[..., 0]], axis=-1).reshape(x_f32.shape)
    return (x_f32 * cos_f32 + x_rot * sin_f32).reshape(b, t, d).astype(orig_dtype)


# ---------------------------------------------------------------------------
# Block Forward (Designed for jax.lax.scan over 48 layers)
# ---------------------------------------------------------------------------


def _qlinear(
    x: jax.Array,
    layer_p: dict[str, jax.Array],
    quant_mode: QuantMode,
    prequant: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    if "weight_scale" in layer_p:
        if prequant is not None and quant_mode == "w8a8":
            return quantized_linear_prequant(
                prequant[0],
                prequant[1],
                layer_p["weight"],
                layer_p["weight_scale"],
                layer_p.get("bias"),
                out_dtype=x.dtype,
            )
        return quantized_linear(x, layer_p["weight"], layer_p["weight_scale"], layer_p.get("bias"), mode=quant_mode)
    return linear(x, layer_p["weight"], layer_p.get("bias"))


def _modulate_prompt(context, table, prompt_ts):
    mod = table.astype(context.dtype)[None, None, :, :]
    if prompt_ts is not None:
        mod = mod + prompt_ts.astype(context.dtype)
    return context * (1.0 + mod[:, :, 1]) + mod[:, :, 0]


def cache_prompt_kv(params, context, sigmas, cfg: LtxTransformerConfig, quant_mode: QuantMode):
    """Replace text-only projections with their outputs for a fixed restoration prompt.

    Compute a separate K/V pair for every layer and Euler sigma. For the released
    BF16 prompt this replaces 1.5 GiB of INT8 weights with 1.5 GiB of K/V, and
    releases the prompt modulator. Keep the regular path for larger contexts.
    """
    blocks = params["blocks"]
    attn = blocks["attn2"]
    if ("to_kv" not in attn or "caption_proj" in params or not cfg.cross_attention_adaln
            or "prompt_adaln_single" not in params):
        return params
    size = 2 * len(sigmas) * cfg.num_layers * math.prod(context.shape[:2]) * cfg.inner_dim * context.dtype.itemsize
    if size > attn["to_kv"]["weight"].nbytes:
        return params

    @jax.jit
    def project(ctx, prompt_adaln, tables, layers, norms):
        def step(sigma):
            scaled = jnp.full((ctx.shape[0],), sigma * cfg.timestep_scale_multiplier, jnp.float32)
            mod, _ = apply_adaln_single(scaled, prompt_adaln, ctx.dtype)
            prompt_ts = mod.reshape(ctx.shape[0], 1, 2, cfg.inner_dim)

            def layer(fields):
                table, kv, norm = fields
                x = _modulate_prompt(ctx, table, prompt_ts)
                k, v = jnp.split(_qlinear(x, kv, quant_mode), 2, axis=-1)
                k = rms_norm(k, norm, eps=cfg.norm_eps)
                # Pre-store in (B, H, T_ctx, D) layout to eliminate 192 runtime transposes in scan.
                b_c, t_c = ctx.shape[:2]
                kh = jnp.swapaxes(k.reshape(b_c, t_c, cfg.num_attention_heads, cfg.attention_head_dim), 1, 2)
                vh = jnp.swapaxes(v.reshape(b_c, t_c, cfg.num_attention_heads, cfg.attention_head_dim), 1, 2)
                return kh, vh

            return jax.lax.map(layer, (tables, layers, norms))

        return jax.lax.map(step, jnp.asarray(sigmas, jnp.float32))

    cached = jax.block_until_ready(project(
        context, params["prompt_adaln_single"], blocks["prompt_scale_shift_table"], attn["to_kv"], attn["k_norm"]
    ))
    trimmed = {key: val for key, val in params.items() if key != "prompt_adaln_single"}
    trimmed["blocks"] = {key: val for key, val in blocks.items() if key != "prompt_scale_shift_table"}
    trimmed["blocks"]["attn2"] = {key: val for key, val in attn.items() if key not in ("to_kv", "k_norm")}
    trimmed["prompt_kv"] = cached
    logger.info("TPU LTX: cached prompt K/V for %d steps and %d layers", len(sigmas), cfg.num_layers)
    return trimmed


def _prepare_rope_bhtd(
    pe: tuple[jax.Array, jax.Array],
    seq_len: int,
    dtype: jnp.dtype,
    rope_type: str,
    head_dim: int,
    *,
    use_bf16: bool = True,
) -> tuple[jax.Array, jax.Array] | None:
    """Hoist transposed, pre-mirrored split RoPE ``(cos, sin)`` outside the 48-layer scan.

    Returns ``(B, H, T, D//2)`` tensors so each layer executes ``2x64`` multiply-add
    directly on ``(B, H, T, D)`` without per-layer half-length broadcasts or
    ``slice_negate_fusion`` HBM spills.
    """
    if rope_type != "split" or head_dim < 128:
        return None
    cos, sin = pe  # (B, L, H, D//2)
    rope_dtype = dtype if use_bf16 else jnp.float32
    cos_h = jnp.swapaxes(cos, 1, 2).astype(rope_dtype)  # (B, H, L, D//2)
    sin_h = jnp.swapaxes(sin, 1, 2).astype(rope_dtype)
    reps = seq_len // cos_h.shape[2]
    if reps > 1:
        cos_h = jnp.concatenate([cos_h] * reps, axis=2)
        sin_h = jnp.concatenate([sin_h] * reps, axis=2)
    return cos_h, sin_h


def _prepare_rope_cs_bthd(
    pe: tuple[jax.Array, jax.Array],
    seq_len: int,
    dtype: jnp.dtype,
    rope_type: str,
    head_dim: int,
    *,
    use_bf16: bool = True,
    bt: int = 128,
) -> jax.Array | None:
    """Hoist packed ``(B, L, H, 128)`` ``[cos, sin]`` for Pallas QKV+Norm+RoPE+Pad.

    When ``L`` evenly divides ``seq_len`` and is a multiple of ``bt`` (e.g. half-length
    IC-LoRA reference/target mirroring), keeps ``cs`` at half length so Pallas wraps via
    ``ti % n_cs`` and halves RoPE HBM reads across all 48 layers.
    """
    if rope_type != "split" or head_dim != 128:
        return None
    cos, sin = pe  # (B, L, H, 64)
    rope_dtype = dtype if use_bf16 else jnp.float32
    cs = jnp.concatenate([cos.astype(rope_dtype), sin.astype(rope_dtype)], axis=-1)
    if cs.shape[1] != seq_len and (cs.shape[1] % bt != 0 or seq_len % cs.shape[1] != 0):
        reps = seq_len // cs.shape[1]
        if reps > 1:
            cs = jnp.concatenate([cs] * reps, axis=1)
    return cs


def _apply_rope_bhtd(
    x_bhtd: jax.Array,
    ch: jax.Array,
    sh: jax.Array,
    half: int,
) -> jax.Array:
    """Apply hoisted split RoPE directly on ``(B, H, T, D)`` using ``2x64`` halves."""
    orig_dtype = x_bhtd.dtype
    xf = x_bhtd.astype(ch.dtype)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    o1 = x1 * ch - x2 * sh
    o2 = x2 * ch + x1 * sh
    return jnp.concatenate([o1, o2], axis=-1).astype(orig_dtype)


def _attention_block(
    x: jax.Array,
    context: jax.Array | None,
    p: dict[str, Any],
    *,
    heads: int,
    norm_eps: float,
    rope_type: str,
    quant_mode: QuantMode,
    pe: tuple[jax.Array, jax.Array] | None = None,
    valid_tokens: jax.Array | None = None,
    backend: AttentionBackend = "auto",
    rope_bhtd: tuple[jax.Array, jax.Array] | None = None,
    rope_cs_bthd: jax.Array | None = None,
    flash_state=None,
    prequant: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    ctx = x if context is None else context
    b, t, inner_dim = x.shape
    head_dim = inner_dim // heads

    has_qkv_gate = context is None and "to_qkv_gate" in p
    has_q_gate = "to_q_gate" in p
    has_gate = has_qkv_gate or has_q_gate or ("to_gate_logits" in p)

    # In W8A8 mode, reuse pre-quantized `(q_x, act_scale)` from fused AdaLN+RMSNorm+Quant,
    # or quantize `x` once when shared across QKV/Q and separate gate_logits (or unfused Q/K/V).
    x_prequant: tuple[jax.Array, jax.Array] | None = prequant if quant_mode == "w8a8" else None
    if x_prequant is None and quant_mode == "w8a8" and (b * t) > 16:
        if has_qkv_gate:
            x_q_key = "to_qkv_gate"
        elif context is None and "to_qkv" in p:
            x_q_key = "to_qkv"
        elif has_q_gate:
            x_q_key = "to_q_gate"
        else:
            x_q_key = "to_q"
        x_quant_count = int("weight_scale" in p[x_q_key])
        if context is None and not has_qkv_gate and "to_qkv" not in p:
            x_quant_count += int("weight_scale" in p.get("to_k", {})) + int("weight_scale" in p.get("to_v", {}))
        if "to_gate_logits" in p and "weight_scale" in p["to_gate_logits"]:
            x_quant_count += 1
        if x_quant_count >= 2:
            x_prequant = quantize_activations_i8(x)

    use_pallas_qkv = (
        flash_state is not None
        and jax.default_backend() == "tpu"
        and head_dim == 128
        and heads % 8 == 0
        and t % 128 == 0
        and os.environ.get("KUKKIRI_PALLAS_QKV") != "0"
    )
    use_pallas_gate_quant = (
        use_pallas_qkv
        and heads <= 128
        and has_gate
        and quant_mode == "w8a8"
        and "weight_scale" in p["to_out"]
        and (b * t) > 16
    )
    out_raw_bhtd: jax.Array | None = None
    out_raw_mask: jax.Array | None = None
    fused_gates_128: jax.Array | None = None
    fused_gate_logits: jax.Array | None = None

    if (
        use_pallas_qkv
        and context is None
        and (has_qkv_gate or "to_qkv" in p)
        and rope_cs_bthd is not None
        and (t + flash_state[0]) % 128 == 0
    ):
        qkv_proj = _qlinear(x, p["to_qkv_gate" if has_qkv_gate else "to_qkv"], quant_mode, prequant=x_prequant)
        if has_qkv_gate:
            qh, kh, vh, fused_gates_128 = pallas_qkv_norm_rope_pad(
                qkv_proj,
                p["q_norm"],
                p["k_norm"],
                rope_cs_bthd,
                t + flash_state[0],
                heads=heads,
                norm_eps=norm_eps,
                fp32_rope=True,
                has_gate=True,
            )
        else:
            qh, kh, vh = pallas_qkv_norm_rope_pad(
                qkv_proj,
                p["q_norm"],
                p["k_norm"],
                rope_cs_bthd,
                t + flash_state[0],
                heads=heads,
                norm_eps=norm_eps,
                fp32_rope=True,
            )
        if use_pallas_gate_quant:
            from jax.experimental.pallas.ops.tpu.flash_attention import flash_attention

            _, _, seg_ids, block_sizes, active_mask, scale = flash_state
            out_raw_bhtd = flash_attention(
                qh, kh, vh, segment_ids=seg_ids, causal=False, sm_scale=scale, block_sizes=block_sizes
            ).astype(x.dtype)
            out_raw_mask = active_mask[:, 0, :, 0] if active_mask is not None else None
            out_bhtd = None
        else:
            out_bhtd = flash_attention_prepadded(qh, kh, vh, t, flash_state)
    elif use_pallas_qkv and "cached_kv" in p and flash_state[0] == 0 and flash_state[1] == 0:
        q_proj = _qlinear(x, p["to_q_gate" if has_q_gate else "to_q"], quant_mode, prequant=x_prequant)
        if has_q_gate:
            qh, fused_gates_128 = pallas_q_norm_bhtd(
                q_proj, p["q_norm"], heads=heads, norm_eps=norm_eps, has_gate=True
            )
        else:
            qh = pallas_q_norm_bhtd(q_proj, p["q_norm"], heads=heads, norm_eps=norm_eps)
        kh, vh = p["cached_kv"]
        if use_pallas_gate_quant:
            from jax.experimental.pallas.ops.tpu.flash_attention import flash_attention

            _, _, seg_ids, block_sizes, _, scale = flash_state
            out_raw_bhtd = flash_attention(
                qh, kh, vh, segment_ids=seg_ids, causal=False, sm_scale=scale, block_sizes=block_sizes
            ).astype(x.dtype)
            out_bhtd = None
        else:
            out_bhtd = flash_attention_prepadded(qh, kh, vh, t, flash_state)
    elif flash_state is not None:
        if has_qkv_gate:
            qkv_g = _qlinear(x, p["to_qkv_gate"], quant_mode, prequant=x_prequant)
            q = qkv_g[..., :inner_dim]
            k = qkv_g[..., inner_dim : 2 * inner_dim]
            v = qkv_g[..., 2 * inner_dim : 3 * inner_dim]
            fused_gate_logits = qkv_g[..., 3 * inner_dim : 3 * inner_dim + heads]
        elif context is None and "to_qkv" in p:
            qkv = _qlinear(x, p["to_qkv"], quant_mode, prequant=x_prequant)
            q, k, v = jnp.split(qkv, 3, axis=-1)
        elif "cached_kv" in p:
            if has_q_gate:
                qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
                q = qg[..., :inner_dim]
                fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
            else:
                q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
            k, v = p["cached_kv"]
        elif "to_kv" in p:
            if has_q_gate:
                qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
                q = qg[..., :inner_dim]
                fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
            else:
                q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
            kv = _qlinear(ctx, p["to_kv"], quant_mode)
            k, v = jnp.split(kv, 2, axis=-1)
        else:
            if has_q_gate:
                qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
                q = qg[..., :inner_dim]
                fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
            else:
                q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
            ctx_prequant = x_prequant if context is None else None
            k = _qlinear(ctx, p["to_k"], quant_mode, prequant=ctx_prequant)
            v = _qlinear(ctx, p["to_v"], quant_mode, prequant=ctx_prequant)

        q = rms_norm(q, p["q_norm"], eps=norm_eps)
        if "cached_kv" not in p:
            k = rms_norm(k, p["k_norm"], eps=norm_eps)

        qh = jnp.swapaxes(q.reshape(b, t, heads, head_dim), 1, 2)
        if "cached_kv" in p and k.ndim == 4:
            kh, vh = k, v
        else:
            kh = jnp.swapaxes(k.reshape(b, k.shape[1], heads, head_dim), 1, 2)
            vh = jnp.swapaxes(v.reshape(b, v.shape[1], heads, head_dim), 1, 2)
        if pe is not None:
            if rope_bhtd is not None:
                half = head_dim // 2
                qh = _apply_rope_bhtd(qh, rope_bhtd[0], rope_bhtd[1], half)
                kh = _apply_rope_bhtd(kh, rope_bhtd[0], rope_bhtd[1], half)
            else:
                q = apply_rope(q, pe[0], pe[1], rope_type, heads)
                k = apply_rope(k, pe[0], pe[1], rope_type, heads)
                qh = jnp.swapaxes(q.reshape(b, t, heads, head_dim), 1, 2)
                kh = jnp.swapaxes(k.reshape(b, k.shape[1], heads, head_dim), 1, 2)
        out_bhtd = flash_attention_bhtd(qh, kh, vh, t, flash_state)
    else:
        out_bhtd = None

    if out_raw_bhtd is not None:
        if fused_gates_128 is not None:
            q_btd, act_sc = pallas_gate_quant_bhtd_to_btd(
                out_raw_bhtd,
                fused_gates_128,
                t,
                active_mask_bt=out_raw_mask,
                gates_precomputed=True,
            )
        else:
            gate_logits = (
                fused_gate_logits
                if fused_gate_logits is not None
                else _qlinear(x, p["to_gate_logits"], quant_mode, prequant=x_prequant)
            )
            q_btd, act_sc = pallas_gate_quant_bhtd_to_btd(
                out_raw_bhtd, gate_logits, t, active_mask_bt=out_raw_mask
            )
        return quantized_linear_prequant(
            q_btd,
            act_sc,
            p["to_out"]["weight"],
            p["to_out"]["weight_scale"],
            p["to_out"].get("bias"),
            out_dtype=x.dtype,
        )

    if out_bhtd is not None:
        if fused_gates_128 is not None:
            out_bhtd = out_bhtd * jnp.swapaxes(fused_gates_128[..., :heads], 1, 2)[..., None]
        elif has_gate:
            gate_logits = (
                fused_gate_logits
                if fused_gate_logits is not None
                else _qlinear(x, p["to_gate_logits"], quant_mode, prequant=x_prequant)
            )
            gates = 2.0 * jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(out_bhtd.dtype)
            out_bhtd = out_bhtd * jnp.swapaxes(gates, 1, 2)[..., None]
        if quant_mode == "w8a8" and "weight_scale" in p["to_out"] and (b * t) > 16:
            # Quantize to INT8 in (B, H, T, D) BEFORE transposing to (B, T, H*D) so XLA
            # transposes 27 MB INT8 instead of 109 MB FP32 (~38.6 ms/clip saved, bit-exact).
            of32 = out_bhtd.astype(jnp.float32)
            max_abs = jnp.maximum(jnp.max(jnp.abs(of32), axis=(1, 3), keepdims=True), 1e-8)
            act_sc = max_abs[:, 0, :, :] * (1.0 / 127.0)  # (B, T, 1)
            q_bhtd = jnp.clip(jnp.round(of32 * (127.0 / max_abs)), -127.0, 127.0).astype(jnp.int8)
            q_btd = jnp.swapaxes(q_bhtd, 1, 2).reshape(b, t, inner_dim)
            return quantized_linear_prequant(
                q_btd,
                act_sc,
                p["to_out"]["weight"],
                p["to_out"]["weight_scale"],
                p["to_out"].get("bias"),
                out_dtype=x.dtype,
            )
        out = jnp.swapaxes(out_bhtd, 1, 2).reshape(b, t, inner_dim)
        return _qlinear(out, p["to_out"], quant_mode)

    if has_qkv_gate:
        qkv_g = _qlinear(x, p["to_qkv_gate"], quant_mode, prequant=x_prequant)
        q = qkv_g[..., :inner_dim]
        k = qkv_g[..., inner_dim : 2 * inner_dim]
        v = qkv_g[..., 2 * inner_dim : 3 * inner_dim]
        fused_gate_logits = qkv_g[..., 3 * inner_dim : 3 * inner_dim + heads]
    elif context is None and "to_qkv" in p:
        qkv = _qlinear(x, p["to_qkv"], quant_mode, prequant=x_prequant)
        q, k, v = jnp.split(qkv, 3, axis=-1)
    elif "cached_kv" in p:
        if has_q_gate:
            qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
            q = qg[..., :inner_dim]
            fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
        else:
            q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
        k, v = p["cached_kv"]
    elif "to_kv" in p:
        if has_q_gate:
            qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
            q = qg[..., :inner_dim]
            fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
        else:
            q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
        kv = _qlinear(ctx, p["to_kv"], quant_mode)
        k, v = jnp.split(kv, 2, axis=-1)
    else:
        if has_q_gate:
            qg = _qlinear(x, p["to_q_gate"], quant_mode, prequant=x_prequant)
            q = qg[..., :inner_dim]
            fused_gate_logits = qg[..., inner_dim : inner_dim + heads]
        else:
            q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
        ctx_prequant = x_prequant if context is None else None
        k = _qlinear(ctx, p["to_k"], quant_mode, prequant=ctx_prequant)
        v = _qlinear(ctx, p["to_v"], quant_mode, prequant=ctx_prequant)

    q = rms_norm(q, p["q_norm"], eps=norm_eps)
    if "cached_kv" not in p:
        k = rms_norm(k, p["k_norm"], eps=norm_eps)

    if pe is not None:
        q = apply_rope(q, pe[0], pe[1], rope_type, heads)
        k = apply_rope(k, pe[0], pe[1], rope_type, heads)

    qh = q.reshape(b, t, heads, head_dim)
    if "cached_kv" in p and k.ndim == 4:
        kh = jnp.swapaxes(k, 1, 2)
        vh = jnp.swapaxes(v, 1, 2)
    else:
        kh = k.reshape(b, k.shape[1], heads, head_dim)
        vh = v.reshape(b, v.shape[1], heads, head_dim)

    out = ltx_attention(qh, kh, vh, valid_tokens=valid_tokens, backend=backend)

    if has_gate:
        gate_logits = (
            fused_gate_logits
            if fused_gate_logits is not None
            else _qlinear(x, p["to_gate_logits"], quant_mode, prequant=x_prequant)
        )
        gates = 2.0 * jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(out.dtype)
        out = out * gates[..., None]

    out = out.reshape(b, t, inner_dim)
    return _qlinear(out, p["to_out"], quant_mode)


def _select_mod(
    sst: jax.Array,
    idx: int,
    ts_masks: tuple[jax.Array, jax.Array] | None,
) -> jax.Array:
    """Extract modulation tensor ``(B, T, D)`` from either dense or compact 3-segment ``sst``."""
    if ts_masks is None:
        return sst[:, :, idx]
    is_lead, is_ref = ts_masks
    seg0 = sst[:, 0:1, idx]  # lead tokens
    seg1 = sst[:, 1:2, idx]  # unconditioned target tokens
    seg2 = sst[:, 2:3, idx]  # clean reference tokens
    return jnp.where(is_ref, seg2, jnp.where(is_lead, seg0, seg1))


def _feed_forward(
    x,
    bp,
    quant_mode: QuantMode,
    *,
    max_tokens: int = 8192,
    prequant: tuple[jax.Array, jax.Array] | None = None,
):
    """Keep the 4x expanded FFN and FP32 dot outputs local to a token tile.

    A normal 512px clip (6656 tokens) uses one pair of matmuls. Full-frame
    video is split into nearly equal MXU-aligned tiles to bound live storage.
    On TPU W8A8, fuses ``gelu_tanh + per-token INT8 quant`` in Pallas VMEM to
    eliminate the second 218 MB/layer HBM read of the 4x expanded hidden state.
    """
    use_pallas_ffn = (
        quant_mode == "w8a8"
        and jax.default_backend() == "tpu"
        and "weight_scale" in bp["ff_out"]
        and bp["ff_out"]["weight"].shape[0] % 128 == 0
        and os.environ.get("KUKKIRI_PALLAS_FFN") != "0"
    )

    def project(block, block_prequant=None):
        h_raw = _qlinear(block, bp["ff_in"], quant_mode, prequant=block_prequant)
        t_blk = h_raw.shape[-2]
        if use_pallas_ffn and t_blk % 64 == 0 and math.prod(h_raw.shape[:-1]) > 16:
            q_h, sc_h = pallas_gelu_quant_btd(h_raw, bt=64)
            return quantized_linear_prequant(
                q_h,
                sc_h,
                bp["ff_out"]["weight"],
                bp["ff_out"]["weight_scale"],
                bp["ff_out"].get("bias"),
                out_dtype=h_raw.dtype,
            )
        h = gelu_tanh(h_raw)
        return _qlinear(h, bp["ff_out"], quant_mode)

    b, t, d = x.shape
    n = b * t
    if n <= max_tokens:
        return project(x, prequant)
    tiles = math.ceil(n / max_tokens)
    step = math.ceil(n / (tiles * 256)) * 256
    padded = jnp.pad(x.reshape(n, d), ((0, tiles * step - n), (0, 0)))
    y = jax.lax.map(project, padded.reshape(tiles, step, d))
    return y.reshape(-1, d)[:n].reshape(b, t, d)


def _transformer_block_forward(
    x: jax.Array,
    bp: dict[str, Any],
    *,
    context: jax.Array,
    ts_mod: jax.Array,
    ts_masks: tuple[jax.Array, jax.Array] | None,
    ts_bounds: tuple[int, int] | None,
    prompt_ts: jax.Array | None,
    pe: tuple[jax.Array, jax.Array],
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode,
    valid_tokens: jax.Array | None,
    rope_bhtd: tuple[jax.Array, jax.Array] | None = None,
    rope_cs_bthd: jax.Array | None = None,
    self_flash_state=None,
    cross_flash_state=None,
) -> jax.Array:
    """Single video transformer block forward (scanned 48x via ``jax.lax.scan``)."""
    # ts_mod: either dense (B, T, num_ada, D) or compact 3-segment (B, 3, num_ada, D)
    sst = bp["scale_shift_table"].astype(x.dtype)[None, None, :, :] + ts_mod.astype(x.dtype)
    b, t, d = x.shape

    use_pallas_adaln = (
        quant_mode == "w8a8"
        and ts_bounds is not None
        and jax.default_backend() == "tpu"
        and t % 128 == 0
        and d % 128 == 0
        and (b * t) > 16
        and os.environ.get("KUKKIRI_PALLAS_ADALN") != "0"
    )

    if use_pallas_adaln:
        n_lead, n_tgt = ts_bounds
        # 1. Self-attention: fused RMSNorm + AdaLN + INT8 quant
        q_msa, sc_msa = pallas_adaln_rmsnorm_quant_btd(
            x,
            sst[:, :, 0:2, :],
            n_lead=n_lead,
            n_tgt=n_tgt,
            delta=None,
            has_gate=False,
            has_adaln=True,
            norm_eps=cfg.norm_eps,
        )
        msa_out = _attention_block(
            x,
            None,
            bp["attn1"],
            heads=cfg.num_attention_heads,
            norm_eps=cfg.norm_eps,
            rope_type=cfg.rope_type,
            quant_mode=quant_mode,
            pe=pe,
            valid_tokens=valid_tokens,
            backend=cfg.attention_backend,
            rope_bhtd=rope_bhtd,
            rope_cs_bthd=rope_cs_bthd,
            flash_state=self_flash_state,
            prequant=(q_msa, sc_msa),
        )

        # 2. Text cross-attention: fused residual + gate_msa + RMSNorm + optional CA-AdaLN + INT8 quant
        if cfg.cross_attention_adaln:
            sst_ca = jnp.concatenate([sst[:, :, 2:3, :], sst[:, :, 6:8, :]], axis=2)
            x, q_ca, sc_ca = pallas_adaln_rmsnorm_quant_btd(
                x,
                sst_ca,
                n_lead=n_lead,
                n_tgt=n_tgt,
                delta=msa_out,
                has_gate=True,
                has_adaln=True,
                norm_eps=cfg.norm_eps,
            )
            kv_in = context
            if "cached_kv" not in bp["attn2"]:
                kv_in = _modulate_prompt(context, bp["prompt_scale_shift_table"], prompt_ts)
            ca_out = _attention_block(
                x,
                kv_in,
                bp["attn2"],
                heads=cfg.num_attention_heads,
                norm_eps=cfg.norm_eps,
                rope_type=cfg.rope_type,
                quant_mode=quant_mode,
                backend=cfg.attention_backend,
                flash_state=cross_flash_state,
                prequant=(q_ca, sc_ca),
            )
            # 3. Feed-forward: fused residual + gate_ca + RMSNorm + MLP AdaLN + INT8 quant
            sst_mlp = jnp.concatenate([sst[:, :, 8:9, :], sst[:, :, 3:5, :]], axis=2)
            x, q_mlp, sc_mlp = pallas_adaln_rmsnorm_quant_btd(
                x,
                sst_mlp,
                n_lead=n_lead,
                n_tgt=n_tgt,
                delta=ca_out,
                has_gate=True,
                has_adaln=True,
                norm_eps=cfg.norm_eps,
            )
        else:
            x, q_ca, sc_ca = pallas_adaln_rmsnorm_quant_btd(
                x,
                sst[:, :, 2:3, :],
                n_lead=n_lead,
                n_tgt=n_tgt,
                delta=msa_out,
                has_gate=True,
                has_adaln=False,
                norm_eps=cfg.norm_eps,
            )
            ca_out = _attention_block(
                x,
                context,
                bp["attn2"],
                heads=cfg.num_attention_heads,
                norm_eps=cfg.norm_eps,
                rope_type=cfg.rope_type,
                quant_mode=quant_mode,
                backend=cfg.attention_backend,
                flash_state=cross_flash_state,
                prequant=(q_ca, sc_ca),
            )
            x, q_mlp, sc_mlp = pallas_adaln_rmsnorm_quant_btd(
                x,
                sst[:, :, 3:5, :],
                n_lead=n_lead,
                n_tgt=n_tgt,
                delta=ca_out,
                has_gate=False,
                has_adaln=True,
                norm_eps=cfg.norm_eps,
            )

        gate_mlp = _select_mod(sst, 5, ts_masks)
        x = x + _feed_forward(x, bp, quant_mode, prequant=(q_mlp, sc_mlp)) * gate_mlp
        return x

    shift_msa = _select_mod(sst, 0, ts_masks)
    scale_msa = _select_mod(sst, 1, ts_masks)
    gate_msa = _select_mod(sst, 2, ts_masks)
    shift_mlp = _select_mod(sst, 3, ts_masks)
    scale_mlp = _select_mod(sst, 4, ts_masks)
    gate_mlp = _select_mod(sst, 5, ts_masks)

    # 1. Self-attention
    norm_x = rms_norm(x, eps=cfg.norm_eps) * (1.0 + scale_msa) + shift_msa
    msa_out = _attention_block(
        norm_x,
        None,
        bp["attn1"],
        heads=cfg.num_attention_heads,
        norm_eps=cfg.norm_eps,
        rope_type=cfg.rope_type,
        quant_mode=quant_mode,
        pe=pe,
        valid_tokens=valid_tokens,
        backend=cfg.attention_backend,
        rope_bhtd=rope_bhtd,
        rope_cs_bthd=rope_cs_bthd,
        flash_state=self_flash_state,
    )
    x = x + msa_out * gate_msa

    # 2. Text cross-attention (with optional cross-attention AdaLN)
    x_normed = rms_norm(x, eps=cfg.norm_eps)
    if cfg.cross_attention_adaln:
        shift_q = _select_mod(sst, 6, ts_masks)
        scale_q = _select_mod(sst, 7, ts_masks)
        gate_ca = _select_mod(sst, 8, ts_masks)
        q_in = x_normed * (1.0 + scale_q) + shift_q
        kv_in = context
        if "cached_kv" not in bp["attn2"]:
            kv_in = _modulate_prompt(context, bp["prompt_scale_shift_table"], prompt_ts)
        ca_out = _attention_block(
            q_in,
            kv_in,
            bp["attn2"],
            heads=cfg.num_attention_heads,
            norm_eps=cfg.norm_eps,
            rope_type=cfg.rope_type,
            quant_mode=quant_mode,
            backend=cfg.attention_backend,
            flash_state=cross_flash_state,
        )
        x = x + ca_out * gate_ca
    else:
        x = x + _attention_block(
            x_normed,
            context,
            bp["attn2"],
            heads=cfg.num_attention_heads,
            norm_eps=cfg.norm_eps,
            rope_type=cfg.rope_type,
            quant_mode=quant_mode,
            backend=cfg.attention_backend,
            flash_state=cross_flash_state,
        )

    # 3. Feed-forward (GELU-tanh)
    x_mlp = rms_norm(x, eps=cfg.norm_eps) * (1.0 + scale_mlp) + shift_mlp
    x = x + _feed_forward(x_mlp, bp, quant_mode) * gate_mlp
    return x


def ltx_video_forward(
    latent_tokens: jax.Array,
    positions: jax.Array,
    per_token_timesteps: jax.Array,
    sigma_scalar: jax.Array,
    context: jax.Array,
    keyframes_mask: jax.Array | None,
    params: dict[str, Any],
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode = "w8a16",
    ts_segments: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    pe: tuple[jax.Array, jax.Array] | None = None,
    valid_tokens: jax.Array | None = None,
    output_length: int | None = None,
    prompt_kv: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Full LTX-2.5 Video-Only Transformer forward pass returning velocity ``(B, T, out_channels)``.

    Uses ``jax.lax.scan`` over ``params["blocks"]`` so XLA compiles a single block body.
    When ``ts_segments=(ts_values_3, is_lead, is_ref)`` is supplied, AdaLN-Single is evaluated
    only on the 3 discrete IC-LoRA timestep buckets (~220 KB) instead of materializing a
    490 MB ``(B, T, 9, D)`` modulation tensor read 48 times from HBM.
    """
    b, t, _ = latent_tokens.shape
    dtype = latent_tokens.dtype

    # Patchify projection + optional keyframe absolute positional embedding
    x = linear(latent_tokens, params["patchify_w"], params["patchify_b"])
    if keyframes_mask is not None and "keyframes_abs_pos_embedding" in params:
        kf = (keyframes_mask > 0).astype(dtype)
        x = x + kf * params["keyframes_abs_pos_embedding"].astype(dtype)

    # Per-token AdaLN-Single timestep modulation (compact 3-segment fast path or dense fallback)
    ts_bounds: tuple[int, int] | None = None
    if ts_segments is not None:
        if len(ts_segments) == 5:
            ts_values_3, is_lead, is_ref, n_lead_val, n_tgt_val = ts_segments
            ts_bounds = (int(n_lead_val), int(n_tgt_val))
        else:
            ts_values_3, is_lead, is_ref = ts_segments
        scaled_ts = (ts_values_3 * cfg.timestep_scale_multiplier).reshape(-1)
        ts_mod_flat, emb_ts_flat = apply_adaln_single(scaled_ts, params["adaln_single"], dtype)
        ts_mod = ts_mod_flat.reshape(b, 3, cfg.adaln_coeff, cfg.inner_dim)
        emb_ts = emb_ts_flat.reshape(b, 3, cfg.inner_dim)
        ts_masks: tuple[jax.Array, jax.Array] | None = (is_lead, is_ref)
    else:
        scaled_ts = (per_token_timesteps * cfg.timestep_scale_multiplier).reshape(-1)
        ts_mod_flat, emb_ts_flat = apply_adaln_single(scaled_ts, params["adaln_single"], dtype)
        ts_mod = ts_mod_flat.reshape(b, t, cfg.adaln_coeff, cfg.inner_dim)
        emb_ts = emb_ts_flat.reshape(b, t, cfg.inner_dim)
        ts_masks = None

    # Optional prompt-side AdaLN-Single
    prompt_ts = None
    if cfg.cross_attention_adaln and "prompt_adaln_single" in params:
        sig_scaled = (sigma_scalar * cfg.timestep_scale_multiplier).reshape(-1)
        p_mod, _ = apply_adaln_single(sig_scaled, params["prompt_adaln_single"], dtype)
        prompt_ts = p_mod.reshape(b, 1, 2, cfg.inner_dim)

    # Optional caption projection (for 19B models; 22B has caption_proj_before_connector=True)
    ctx = context.astype(dtype)
    if "caption_proj" in params:
        cp = params["caption_proj"]
        ctx = linear(gelu_tanh(linear(ctx, cp["lin1_w"], cp["lin1_b"])), cp["lin2_w"], cp["lin2_b"])

    # 3D RoPE kept in FP32 (or reused when hoisted outside the Euler loop)
    if pe is None:
        pe = precompute_rope_freqs(positions, cfg, jnp.float32)

    # Hoist FlashAttention SegmentIds / active mask and transposed 128-wide RoPE
    # once outside all 48 transformer blocks.
    self_flash_state = prepare_flash_state(
        b, t, t, valid_tokens=valid_tokens, head_dim=cfg.attention_head_dim, backend=cfg.attention_backend
    )
    cross_flash_state = prepare_flash_state(
        b, t, ctx.shape[1], valid_tokens=None, head_dim=cfg.attention_head_dim, backend=cfg.attention_backend
    )
    use_bf16_rope = jax.default_backend() == "tpu" and os.environ.get("KUKKIRI_ROPE_FP32") != "1"
    use_pallas_qkv = (
        self_flash_state is not None
        and jax.default_backend() == "tpu"
        and cfg.rope_type == "split"
        and cfg.attention_head_dim == 128
        and cfg.num_attention_heads % 8 == 0
        and t % 128 == 0
        and (t + self_flash_state[0]) % 128 == 0
        and os.environ.get("KUKKIRI_PALLAS_QKV") != "0"
    )
    rope_cs_bthd = (
        _prepare_rope_cs_bthd(pe, t, dtype, cfg.rope_type, cfg.attention_head_dim, use_bf16=use_bf16_rope)
        if use_pallas_qkv
        else None
    )
    rope_bhtd = (
        _prepare_rope_bhtd(pe, t, dtype, cfg.rope_type, cfg.attention_head_dim, use_bf16=use_bf16_rope)
        if (self_flash_state is not None and rope_cs_bthd is None)
        else None
    )

    # Scan across all 48 transformer blocks
    def _scan_body(carry_x, block_params):
        next_x = _transformer_block_forward(
            carry_x,
            block_params,
            context=ctx,
            ts_mod=ts_mod,
            ts_masks=ts_masks,
            ts_bounds=ts_bounds,
            prompt_ts=prompt_ts,
            pe=pe,
            cfg=cfg,
            quant_mode=quant_mode,
            valid_tokens=valid_tokens,
            rope_bhtd=rope_bhtd,
            rope_cs_bthd=rope_cs_bthd,
            self_flash_state=self_flash_state,
            cross_flash_state=cross_flash_state,
        )
        return next_x, None

    blocks = params["blocks"]
    if prompt_kv is not None:
        blocks = {**blocks, "attn2": {**blocks["attn2"], "cached_kv": prompt_kv}}
    x, _ = jax.lax.scan(_scan_body, x, blocks)

    # The reference participates in all 48 blocks but needs no output projection.
    if output_length is not None:
        x = x[:, :output_length]
        if ts_masks is None:
            emb_ts = emb_ts[:, :output_length]
        else:
            ts_masks = (ts_masks[0][:, :output_length], ts_masks[1][:, :output_length])
    out_ss = params["scale_shift_table"].astype(dtype)[None, None, :, :] + emb_ts[:, :, None, :]
    shift_out = _select_mod(out_ss, 0, ts_masks)
    scale_out = _select_mod(out_ss, 1, ts_masks)
    x = layer_norm_no_affine(x, eps=cfg.norm_eps) * (1.0 + scale_out) + shift_out
    return linear(x, params["proj_out_w"], params["proj_out_b"])


def x0_predict(
    latent_tokens: jax.Array,
    positions: jax.Array,
    denoise_mask: jax.Array,
    sigma_scalar: jax.Array,
    context: jax.Array,
    keyframes_mask: jax.Array | None,
    params: dict[str, Any],
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode = "w8a16",
    ts_segments: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    pe: tuple[jax.Array, jax.Array] | None = None,
    valid_tokens: jax.Array | None = None,
    output_length: int | None = None,
    prompt_kv: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Exact match to ``ltx_core.model.transformer.model.X0Model.forward``."""
    # denoise_mask: (B, T, 1), sigma_scalar: (B,)
    ts = denoise_mask[..., 0].astype(jnp.float32) * sigma_scalar.astype(jnp.float32)[:, None]
    velocity = ltx_video_forward(
        latent_tokens,
        positions,
        ts,
        sigma_scalar,
        context,
        keyframes_mask,
        params,
        cfg,
        quant_mode=quant_mode,
        ts_segments=ts_segments,
        pe=pe,
        valid_tokens=valid_tokens,
        output_length=output_length,
        prompt_kv=prompt_kv,
    )
    target = latent_tokens[:, :output_length].astype(jnp.float32)
    denoised = target - velocity.astype(jnp.float32) * ts[:, :output_length, None]
    return denoised.astype(latent_tokens.dtype)


# ---------------------------------------------------------------------------
# Weight Loading & 48-Layer Host-Side Stacking for lax.scan
# ---------------------------------------------------------------------------


def _prepare_adapter(state, path: Path, strength: float, layers: int) -> float:
    """Stage complete sets of INT8 projections beside the memory-mapped base.

    Each scan field has one layout across all layers. Sparse or mixed adapters
    use the general merger before packing to preserve that invariant.
    """
    if not path.is_file():
        raise RuntimeError(f"the kiyo-ltx adapter is missing ({path})")
    raw, _ = read_safetensors_numpy(path, mmap=True)
    tensors = {k.removeprefix("diffusion_model."): v for k, v in raw.items()}
    names = {key.removesuffix(".lora_A.weight") for key in tensors if key.endswith(".lora_A.weight")}
    if not names:
        raise RuntimeError("the kiyo-ltx adapter file holds no adapter pairs")

    signatures = {}
    for name in names:
        w_key, a_key, b_key = f"{name}.weight", f"{name}.lora_A.weight", f"{name}.lora_B.weight"
        if w_key not in state or b_key not in tensors:
            raise RuntimeError(f"the kiyo-ltx adapter does not fit this model ({name})")
        w, wdt = state[w_key]
        a, adt = tensors[a_key]
        b, bdt = tensors[b_key]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or (b.shape[0], a.shape[1]) != w.shape:
            raise RuntimeError(f"incompatible kiyo-ltx adapter dimensions for {name}")
        parts = name.split(".", 2)
        if (len(parts) != 3 or parts[0] != "transformer_blocks" or wdt != "I8"
                or f"{name}.weight_scale" not in state):
            break
        signature = (a.shape, adt, b.shape, bdt)
        if signatures.setdefault(parts[2], signature) != signature:
            break
    else:
        expected = {f"transformer_blocks.{i}.{suffix}" for suffix in signatures for i in range(layers)}
        if names == expected:
            for name in names:
                for side in ("A", "B"):
                    key = f"{name}.lora_{side}.weight"
                    state[key] = tensors[key]
            logger.info("TPU LTX: merging %d LoRA pairs directly into scan weights", len(names))
            return strength

    merge_lora_into_state_numpy(state, path, strength)
    return 0.0


@dataclass(frozen=True)
class _FusedWeights:
    """Delay QKV concatenation until the final upload buffer is allocated."""

    pieces: tuple[np.ndarray, ...]
    st_dtype: str
    target_dtype: jnp.dtype


def _np_leaf(arr: np.ndarray, st_dtype: str, target_dtype: jnp.dtype | None) -> tuple[np.ndarray, str, jnp.dtype | None]:
    return (arr, st_dtype, target_dtype)


def _extract_qlinear_host(
    state: dict[str, tuple[np.ndarray, str]],
    name: str,
    dtype: jnp.dtype,
) -> dict[str, Any]:
    w_arr, w_dt = state[f"{name}.weight"]
    # Transpose (O, I) -> (I, O) on host CPU so weights stay off TPU HBM until stacked.
    w_t = w_arr.T
    if f"{name}.weight_scale" in state:
        sc_arr, sc_dt = state[f"{name}.weight_scale"]
        out: dict[str, Any] = {
            "weight": _np_leaf(w_t.astype(np.int8, copy=False), "I8", jnp.int8),
            "weight_scale": _np_leaf(raw_to_f32_np(sc_arr, sc_dt), "F32", jnp.float32),
        }
    else:
        out = {"weight": _np_leaf(w_t, w_dt, dtype)}
    if f"{name}.lora_A.weight" in state:
        for side in ("A", "B"):
            arr, st = state[f"{name}.lora_{side}.weight"]
            out[f"lora_{side}"] = _np_leaf(arr[None], st, None)
    if f"{name}.bias" in state:
        b_arr, b_dt = state[f"{name}.bias"]
        out["bias"] = _np_leaf(b_arr, b_dt, dtype)
    return out


def _fuse_qlinears_host(
    layers: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Fuse multiple linear layers sharing the same input (e.g. Q/K/V or K/V) along output dim."""
    has_scale = ["weight_scale" in layer for layer in layers]
    has_bias = ["bias" in layer for layer in layers]
    if len(set(has_scale)) != 1 or len(set(has_bias)) != 1:
        return None
    w_dts = {layer["weight"][1] for layer in layers}
    if len(w_dts) != 1:
        return None
    w_dt = next(iter(w_dts))
    w_tgt = layers[0]["weight"][2]
    fused: dict[str, Any] = {
        "weight": _FusedWeights(tuple(layer["weight"][0] for layer in layers), w_dt, w_tgt),
    }
    if any("lora_A" in layer for layer in layers):
        if not all("lora_A" in layer for layer in layers):
            return None
        for key in ("lora_A", "lora_B"):
            if len({(layer[key][0].shape, layer[key][1]) for layer in layers}) != 1:
                return None
            pieces = [layer[key][0] for layer in layers]
            fused[key] = _np_leaf(np.concatenate(pieces, axis=0), layers[0][key][1], None)
    if has_scale[0]:
        fused["weight_scale"] = _np_leaf(
            np.concatenate([layer["weight_scale"][0] for layer in layers], axis=0),
            "F32",
            jnp.float32,
        )
    if has_bias[0]:
        b_dts = {layer["bias"][1] for layer in layers}
        if len(b_dts) == 1:
            b_dt = next(iter(b_dts))
            fused["bias"] = _np_leaf(
                np.concatenate([layer["bias"][0] for layer in layers], axis=0),
                b_dt,
                layers[0]["bias"][2],
            )
        else:
            fused["bias"] = _np_leaf(
                np.concatenate([raw_to_f32_np(layer["bias"][0], layer["bias"][1]) for layer in layers], axis=0),
                "F32",
                layers[0]["bias"][2],
            )
    return fused


def _extract_adaln_single_np(
    state: dict[str, tuple[np.ndarray, str]],
    prefix: str,
    dtype: jnp.dtype,
) -> dict[str, jax.Array]:
    return {
        "t_lin1_w": jnp.transpose(raw_to_jax(*state[f"{prefix}.emb.timestep_embedder.linear_1.weight"], dtype), (1, 0)),
        "t_lin1_b": raw_to_jax(*state[f"{prefix}.emb.timestep_embedder.linear_1.bias"], dtype),
        "t_lin2_w": jnp.transpose(raw_to_jax(*state[f"{prefix}.emb.timestep_embedder.linear_2.weight"], dtype), (1, 0)),
        "t_lin2_b": raw_to_jax(*state[f"{prefix}.emb.timestep_embedder.linear_2.bias"], dtype),
        "lin_w": jnp.transpose(raw_to_jax(*state[f"{prefix}.linear.weight"], dtype), (1, 0)),
        "lin_b": raw_to_jax(*state[f"{prefix}.linear.bias"], dtype),
    }


def _extract_attn_host(
    state: dict[str, tuple[np.ndarray, str]],
    prefix: str,
    dtype: jnp.dtype,
    *,
    fuse_qkv: bool = False,
    fuse_kv: bool = False,
) -> dict[str, Any]:
    q_l = _extract_qlinear_host(state, f"{prefix}.to_q", dtype)
    k_l = _extract_qlinear_host(state, f"{prefix}.to_k", dtype)
    v_l = _extract_qlinear_host(state, f"{prefix}.to_v", dtype)
    out: dict[str, Any] = {
        "q_norm": _np_leaf(*state[f"{prefix}.q_norm.weight"], dtype),
        "k_norm": _np_leaf(*state[f"{prefix}.k_norm.weight"], dtype),
        "to_out": _extract_qlinear_host(state, f"{prefix}.to_out.0", dtype),
    }
    fused = _fuse_qlinears_host([q_l, k_l, v_l]) if fuse_qkv else None
    if fused is not None:
        out["to_qkv"] = fused
    else:
        fused_kv = _fuse_qlinears_host([k_l, v_l]) if fuse_kv else None
        if fused_kv is not None:
            out["to_q"] = q_l
            out["to_kv"] = fused_kv
        else:
            out["to_q"] = q_l
            out["to_k"] = k_l
            out["to_v"] = v_l
    if f"{prefix}.to_gate_logits.weight" in state:
        out["to_gate_logits"] = _extract_qlinear_host(state, f"{prefix}.to_gate_logits", dtype)
    return out


_MT_COPY_MIN_BYTES = 4 * 1024 * 1024
_TILE_COLS = 64

_ST_DTYPE_TO_JAX = {
    "F32": jnp.float32,
    "F16": jnp.float16,
    "F64": jnp.float64,
    "I8": jnp.int8,
    "U8": jnp.uint8,
    "I16": jnp.int16,
    "I32": jnp.int32,
    "I64": jnp.int64,
    "BOOL": jnp.bool_,
    "BF16": jnp.bfloat16,
}


def _copy_2d_maybe_tiled(dst: np.ndarray, src: np.ndarray, col_offset: int = 0) -> None:
    """Copy a (possibly transposed/strided) 2D weight matrix into a contiguous C-order destination."""
    if src.ndim == 2 and not src.flags.c_contiguous and src.shape[1] > _TILE_COLS:
        cols = src.shape[1]
        for cc in range(0, cols, _TILE_COLS):
            ce = min(cc + _TILE_COLS, cols)
            dst[:, col_offset + cc : col_offset + ce] = src[:, cc:ce]
    elif col_offset or (src.ndim == 2 and dst.shape[1] != src.shape[1]):
        dst[:, col_offset : col_offset + src.shape[1]] = src
    else:
        dst[...] = src


def _stack_host_blocks_to_device(
    blocks_host: list[Any],
    strength: float = 0.0,
    _pool: ThreadPoolExecutor | None = None,
) -> Any:
    """Stack per-layer NumPy leaves on CPU one field at a time and transfer directly to TPU.

    Uses multi-threaded cache-tiled copies for large transposed mmap weights (10x+ faster on
    multi-vCPU TPU VMs) while keeping peak HBM bounded to one projection at a time (~13.4 GB).
    """
    own_pool = _pool is None and len(blocks_host) >= 4
    if own_pool:
        workers = max(1, min(16, os.cpu_count() or 4, len(blocks_host)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return _stack_host_blocks_to_device(blocks_host, strength, _pool=pool)

    sample = blocks_host[0]
    if isinstance(sample, _FusedWeights):
        rows = sample.pieces[0].shape[0]
        cols = sum(w.shape[1] for w in sample.pieces)
        stacked = np.empty((len(blocks_host), rows, cols), dtype=sample.pieces[0].dtype)

        def _copy_fused(i: int) -> None:
            dst = stacked[i]
            col = 0
            for w in blocks_host[i].pieces:
                _copy_2d_maybe_tiled(dst, w, col)
                col += w.shape[1]

        if _pool is not None and stacked.nbytes >= _MT_COPY_MIN_BYTES:
            list(_pool.map(_copy_fused, range(len(blocks_host))))
        else:
            for i in range(len(blocks_host)):
                _copy_fused(i)
        return raw_to_jax(stacked, sample.st_dtype, sample.target_dtype)
    if isinstance(sample, tuple) and len(sample) == 3 and isinstance(sample[0], np.ndarray):
        st_dtype, target_dtype = sample[1], sample[2]
        # Force a contiguous destination for transposed memory-mapped views.
        stacked_np = np.empty((len(blocks_host), *sample[0].shape), dtype=sample[0].dtype)

        def _copy_leaf(i: int) -> None:
            _copy_2d_maybe_tiled(stacked_np[i], blocks_host[i][0])

        if _pool is not None and stacked_np.nbytes >= _MT_COPY_MIN_BYTES:
            list(_pool.map(_copy_leaf, range(len(blocks_host))))
        else:
            for i in range(len(blocks_host)):
                _copy_leaf(i)
        return raw_to_jax(stacked_np, st_dtype, target_dtype)
    if isinstance(sample, dict):
        result: dict[str, Any] = {}
        for k in list(sample.keys()):
            sub_list = [blk.pop(k) for blk in blocks_host]
            result[k] = _stack_host_blocks_to_device(sub_list, strength, _pool=_pool)
            del sub_list
        if "lora_A" in result:
            # Bound outstanding work to one projection's scratch space.
            result["weight"], result["weight_scale"] = jax.block_until_ready(merge_stacked_lora(
                result["weight"], result["weight_scale"],
                result.pop("lora_A"), result.pop("lora_B"), np.float32(strength),
            ))
        if "to_gate_logits" in result:
            base_key = "to_qkv" if "to_qkv" in result else ("to_q" if "to_q" in result else None)
            if base_key is not None:
                base_p = result[base_key]
                gate_p = result["to_gate_logits"]
                if (
                    ("weight_scale" in base_p) == ("weight_scale" in gate_p)
                    and ("bias" in base_p) == ("bias" in gate_p)
                    and base_p["weight"].dtype == gate_p["weight"].dtype
                ):
                    g_cols = gate_p["weight"].shape[-1]
                    g_pad = (-g_cols) % 128
                    g_w = gate_p["weight"]
                    if g_pad:
                        g_w = jnp.pad(g_w, ((0, 0), (0, 0), (0, g_pad)))
                    fused_p: dict[str, Any] = {
                        "weight": jax.block_until_ready(jnp.concatenate([base_p["weight"], g_w], axis=-1)),
                    }
                    if "weight_scale" in base_p:
                        g_sc = gate_p["weight_scale"]
                        if g_pad:
                            g_sc = jnp.pad(g_sc, ((0, 0), (0, g_pad)), constant_values=1.0)
                        fused_p["weight_scale"] = jax.block_until_ready(
                            jnp.concatenate([base_p["weight_scale"], g_sc], axis=-1)
                        )
                    if "bias" in base_p:
                        g_b = gate_p["bias"]
                        if g_pad:
                            g_b = jnp.pad(g_b, ((0, 0), (0, g_pad)))
                        fused_p["bias"] = jax.block_until_ready(
                            jnp.concatenate([base_p["bias"], g_b], axis=-1)
                        )
                    result.pop(base_key)
                    result.pop("to_gate_logits")
                    result[f"{base_key}_gate"] = fused_p
        return result
    raise TypeError(f"Unsupported block leaf type: {type(sample)}")


def build_abstract_ltx_params(
    header: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    *,
    prompt_shape: tuple[int, ...] | None = None,
    sigmas: tuple[float, ...] = (1.0, 0.725),
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[LtxTransformerConfig, dict[str, Any]]:
    """Construct an exact ``jax.ShapeDtypeStruct`` PyTree matching ``load_ltx_transformer_params`` + ``cache_prompt_kv``.

    Allocates zero bytes of host RAM or TPU HBM so XLA compilation can run in parallel
    while the 13+ GB safetensors weight file is still downloading.
    """
    state_meta: dict[str, tuple[tuple[int, ...], str]] = {
        k.removeprefix(PREFIX): (tuple(int(d) for d in v["shape"]), str(v["dtype"]))
        for k, v in header.items()
        if k.startswith(PREFIX)
    }
    cfg = LtxTransformerConfig.from_metadata(meta)
    has_ca_adaln = "transformer_blocks.0.prompt_scale_shift_table" in state_meta
    has_gated = "transformer_blocks.0.attn1.to_gate_logits.weight" in state_meta
    has_kf_pos = "keyframes_abs_pos_embedding" in state_meta
    if (
        cfg.cross_attention_adaln != has_ca_adaln
        or cfg.apply_gated_attention != has_gated
        or cfg.use_keyframes_abs_pos_embedding != has_kf_pos
    ):
        cfg = LtxTransformerConfig(
            **{
                **cfg.__dict__,
                "cross_attention_adaln": has_ca_adaln,
                "apply_gated_attention": has_gated,
                "use_keyframes_abs_pos_embedding": has_kf_pos,
            }
        )

    def _sds(key: str, target_dtype: jnp.dtype | None, *, transpose_2d: bool = False) -> jax.ShapeDtypeStruct:
        shape, st_dt = state_meta[key]
        if transpose_2d:
            shape = (shape[1], shape[0])
        dt = target_dtype if target_dtype is not None else _ST_DTYPE_TO_JAX[st_dt]
        return jax.ShapeDtypeStruct(shape, dt)

    def _adaln(prefix: str) -> dict[str, jax.ShapeDtypeStruct]:
        return {
            "t_lin1_w": _sds(f"{prefix}.emb.timestep_embedder.linear_1.weight", dtype, transpose_2d=True),
            "t_lin1_b": _sds(f"{prefix}.emb.timestep_embedder.linear_1.bias", dtype),
            "t_lin2_w": _sds(f"{prefix}.emb.timestep_embedder.linear_2.weight", dtype, transpose_2d=True),
            "t_lin2_b": _sds(f"{prefix}.emb.timestep_embedder.linear_2.bias", dtype),
            "lin_w": _sds(f"{prefix}.linear.weight", dtype, transpose_2d=True),
            "lin_b": _sds(f"{prefix}.linear.bias", dtype),
        }

    def _qlinear(name: str) -> dict[str, tuple[tuple[int, ...], str, jnp.dtype]]:
        w_shape, w_dt = state_meta[f"{name}.weight"]
        wt_shape = (w_shape[1], w_shape[0])
        if f"{name}.weight_scale" in state_meta:
            sc_shape, _ = state_meta[f"{name}.weight_scale"]
            out: dict[str, tuple[tuple[int, ...], str, jnp.dtype]] = {
                "weight": (wt_shape, "I8", jnp.int8),
                "weight_scale": (sc_shape, "F32", jnp.float32),
            }
        else:
            out = {"weight": (wt_shape, w_dt, dtype)}
        if f"{name}.bias" in state_meta:
            b_shape, b_dt = state_meta[f"{name}.bias"]
            out["bias"] = (b_shape, b_dt, dtype)
        return out

    def _fuse(layers: list[dict[str, tuple[tuple[int, ...], str, jnp.dtype]]]) -> dict[str, tuple[tuple[int, ...], str, jnp.dtype]] | None:
        has_scale = ["weight_scale" in ly for ly in layers]
        has_bias = ["bias" in ly for ly in layers]
        if len(set(has_scale)) != 1 or len(set(has_bias)) != 1:
            return None
        w_dts = {ly["weight"][1] for ly in layers}
        if len(w_dts) != 1:
            return None
        fused: dict[str, tuple[tuple[int, ...], str, jnp.dtype]] = {
            "weight": (
                (layers[0]["weight"][0][0], sum(ly["weight"][0][1] for ly in layers)),
                layers[0]["weight"][1],
                layers[0]["weight"][2],
            ),
        }
        if has_scale[0]:
            fused["weight_scale"] = ((sum(ly["weight_scale"][0][0] for ly in layers),), "F32", jnp.float32)
        if has_bias[0]:
            fused["bias"] = ((sum(ly["bias"][0][0] for ly in layers),), layers[0]["bias"][1], layers[0]["bias"][2])
        return fused

    def _attn(prefix: str, *, fuse_qkv: bool = False, fuse_kv: bool = False) -> dict[str, Any]:
        q_l = _qlinear(f"{prefix}.to_q")
        k_l = _qlinear(f"{prefix}.to_k")
        v_l = _qlinear(f"{prefix}.to_v")
        qn_shape, qn_dt = state_meta[f"{prefix}.q_norm.weight"]
        kn_shape, kn_dt = state_meta[f"{prefix}.k_norm.weight"]
        out: dict[str, Any] = {
            "q_norm": (qn_shape, qn_dt, dtype),
            "k_norm": (kn_shape, kn_dt, dtype),
            "to_out": _qlinear(f"{prefix}.to_out.0"),
        }
        fused = _fuse([q_l, k_l, v_l]) if fuse_qkv else None
        if fused is not None:
            out["to_qkv"] = fused
        else:
            fused_kv = _fuse([k_l, v_l]) if fuse_kv else None
            if fused_kv is not None:
                out["to_q"] = q_l
                out["to_kv"] = fused_kv
            else:
                out["to_q"] = q_l
                out["to_k"] = k_l
                out["to_v"] = v_l
        if f"{prefix}.to_gate_logits.weight" in state_meta:
            out["to_gate_logits"] = _qlinear(f"{prefix}.to_gate_logits")
        return out

    def _stack_meta(node: Any) -> Any:
        if isinstance(node, tuple) and len(node) == 3:
            shape, _, tgt = node
            return jax.ShapeDtypeStruct((cfg.num_layers, *shape), tgt)
        return {k: _stack_meta(v) for k, v in node.items()}

    params: dict[str, Any] = {
        "patchify_w": _sds("patchify_proj.weight", dtype, transpose_2d=True),
        "patchify_b": _sds("patchify_proj.bias", dtype),
        "proj_out_w": _sds("proj_out.weight", dtype, transpose_2d=True),
        "proj_out_b": _sds("proj_out.bias", dtype),
        "scale_shift_table": _sds("scale_shift_table", jnp.float32),
        "adaln_single": _adaln("adaln_single"),
    }
    if "prompt_adaln_single.linear.weight" in state_meta:
        params["prompt_adaln_single"] = _adaln("prompt_adaln_single")
    if "keyframes_abs_pos_embedding" in state_meta:
        params["keyframes_abs_pos_embedding"] = _sds("keyframes_abs_pos_embedding", dtype)
    if "caption_projection.linear_1.weight" in state_meta:
        params["caption_proj"] = {
            "lin1_w": _sds("caption_projection.linear_1.weight", dtype, transpose_2d=True),
            "lin1_b": _sds("caption_projection.linear_1.bias", dtype),
            "lin2_w": _sds("caption_projection.linear_2.weight", dtype, transpose_2d=True),
            "lin2_b": _sds("caption_projection.linear_2.bias", dtype),
        }

    bp = "transformer_blocks.0"
    blk0: dict[str, Any] = {
        "attn1": _attn(f"{bp}.attn1", fuse_qkv=True),
        "attn2": _attn(f"{bp}.attn2", fuse_kv=True),
        "ff_in": _qlinear(f"{bp}.ff.net.0.proj"),
        "ff_out": _qlinear(f"{bp}.ff.net.2"),
        "scale_shift_table": (state_meta[f"{bp}.scale_shift_table"][0], "F32", jnp.float32),
    }
    if f"{bp}.prompt_scale_shift_table" in state_meta:
        blk0["prompt_scale_shift_table"] = (state_meta[f"{bp}.prompt_scale_shift_table"][0], "F32", jnp.float32)

    blocks = _stack_meta(blk0)
    # Mirror _stack_host_blocks_to_device gate fusion into to_qkv_gate / to_q_gate.
    for attn_key in ("attn1", "attn2"):
        ap = blocks[attn_key]
        if "to_gate_logits" in ap:
            base_key = "to_qkv" if "to_qkv" in ap else ("to_q" if "to_q" in ap else None)
            if base_key is not None:
                base_p = ap[base_key]
                gate_p = ap["to_gate_logits"]
                if (
                    ("weight_scale" in base_p) == ("weight_scale" in gate_p)
                    and ("bias" in base_p) == ("bias" in gate_p)
                    and base_p["weight"].dtype == gate_p["weight"].dtype
                ):
                    g_cols = gate_p["weight"].shape[-1]
                    g_aligned = g_cols + ((-g_cols) % 128)
                    b_w = base_p["weight"]
                    fused_abs: dict[str, Any] = {
                        "weight": jax.ShapeDtypeStruct((*b_w.shape[:-1], b_w.shape[-1] + g_aligned), b_w.dtype),
                    }
                    if "weight_scale" in base_p:
                        b_sc = base_p["weight_scale"]
                        fused_abs["weight_scale"] = jax.ShapeDtypeStruct(
                            (*b_sc.shape[:-1], b_sc.shape[-1] + g_aligned), b_sc.dtype
                        )
                    if "bias" in base_p:
                        b_b = base_p["bias"]
                        fused_abs["bias"] = jax.ShapeDtypeStruct(
                            (*b_b.shape[:-1], b_b.shape[-1] + g_aligned), b_b.dtype
                        )
                    ap.pop(base_key)
                    ap.pop("to_gate_logits")
                    ap[f"{base_key}_gate"] = fused_abs
    params["blocks"] = blocks

    # Mirror cache_prompt_kv exactly so XLA compilation cache keys match 1:1.
    attn2 = blocks["attn2"]
    if (
        prompt_shape is not None
        and "to_kv" in attn2
        and "caption_proj" not in params
        and cfg.cross_attention_adaln
        and "prompt_adaln_single" in params
    ):
        kv_size = 2 * len(sigmas) * cfg.num_layers * math.prod(prompt_shape[:2]) * cfg.inner_dim * jnp.dtype(dtype).itemsize
        to_kv_w = attn2["to_kv"]["weight"]
        to_kv_bytes = math.prod(to_kv_w.shape) * jnp.dtype(to_kv_w.dtype).itemsize
        if kv_size <= to_kv_bytes:
            params.pop("prompt_adaln_single")
            blocks.pop("prompt_scale_shift_table")
            attn2.pop("to_kv")
            attn2.pop("k_norm")
            kv_shape = (
                len(sigmas),
                cfg.num_layers,
                prompt_shape[0],
                cfg.num_attention_heads,
                prompt_shape[1],
                cfg.attention_head_dim,
            )
            params["prompt_kv"] = (
                jax.ShapeDtypeStruct(kv_shape, dtype),
                jax.ShapeDtypeStruct(kv_shape, dtype),
            )
    return cfg, params


def load_ltx_transformer_params(
    transformer_path: Path,
    *,
    adapter: tuple[Path, float] | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[LtxTransformerConfig, dict[str, Any]]:
    """Load LTX-2.5 INT8 transformer safetensors, merge optional LoRA, fuse QKV/KV, and stack 48 blocks on host."""
    logger.info("TPU LTX: reading transformer weights from %s", transformer_path)
    state, meta = read_safetensors_numpy(Path(transformer_path), prefix=PREFIX, mmap=True)
    cfg = LtxTransformerConfig.from_metadata(meta)

    # Safeguard against incomplete metadata: cross-check key architectural flags against actual weights
    has_ca_adaln = "transformer_blocks.0.prompt_scale_shift_table" in state
    has_gated = "transformer_blocks.0.attn1.to_gate_logits.weight" in state
    has_kf_pos = "keyframes_abs_pos_embedding" in state
    if (
        cfg.cross_attention_adaln != has_ca_adaln
        or cfg.apply_gated_attention != has_gated
        or cfg.use_keyframes_abs_pos_embedding != has_kf_pos
    ):
        logger.warning(
            "TPU LTX: aligning config flags with checkpoint tensors (ca_adaln=%s, gated=%s, kf_pos=%s)",
            has_ca_adaln,
            has_gated,
            has_kf_pos,
        )
        cfg = LtxTransformerConfig(
            **{
                **cfg.__dict__,
                "cross_attention_adaln": has_ca_adaln,
                "apply_gated_attention": has_gated,
                "use_keyframes_abs_pos_embedding": has_kf_pos,
            }
        )

    strength = 0.0
    if adapter is not None and adapter[1] != 0.0:
        strength = _prepare_adapter(state, Path(adapter[0]), adapter[1], cfg.num_layers)

    params: dict[str, Any] = {
        "patchify_w": jnp.transpose(raw_to_jax(*state["patchify_proj.weight"], dtype), (1, 0)),
        "patchify_b": raw_to_jax(*state["patchify_proj.bias"], dtype),
        "proj_out_w": jnp.transpose(raw_to_jax(*state["proj_out.weight"], dtype), (1, 0)),
        "proj_out_b": raw_to_jax(*state["proj_out.bias"], dtype),
        "scale_shift_table": raw_to_jax(*state["scale_shift_table"], jnp.float32),
        "adaln_single": _extract_adaln_single_np(state, "adaln_single", dtype),
    }
    if "prompt_adaln_single.linear.weight" in state:
        params["prompt_adaln_single"] = _extract_adaln_single_np(state, "prompt_adaln_single", dtype)
    if "keyframes_abs_pos_embedding" in state:
        params["keyframes_abs_pos_embedding"] = raw_to_jax(*state["keyframes_abs_pos_embedding"], dtype)
    if "caption_projection.linear_1.weight" in state:
        params["caption_proj"] = {
            "lin1_w": jnp.transpose(raw_to_jax(*state["caption_projection.linear_1.weight"], dtype), (1, 0)),
            "lin1_b": raw_to_jax(*state["caption_projection.linear_1.bias"], dtype),
            "lin2_w": jnp.transpose(raw_to_jax(*state["caption_projection.linear_2.weight"], dtype), (1, 0)),
            "lin2_b": raw_to_jax(*state["caption_projection.linear_2.bias"], dtype),
        }

    # Extract each block into CPU NumPy buffers and immediately free consumed state keys
    block_list_host: list[dict[str, Any]] = []
    for i in range(cfg.num_layers):
        bp = f"transformer_blocks.{i}"
        blk: dict[str, Any] = {
            "attn1": _extract_attn_host(state, f"{bp}.attn1", dtype, fuse_qkv=True),
            "attn2": _extract_attn_host(state, f"{bp}.attn2", dtype, fuse_kv=True),
            "ff_in": _extract_qlinear_host(state, f"{bp}.ff.net.0.proj", dtype),
            "ff_out": _extract_qlinear_host(state, f"{bp}.ff.net.2", dtype),
            "scale_shift_table": _np_leaf(*state[f"{bp}.scale_shift_table"], jnp.float32),
        }
        if f"{bp}.prompt_scale_shift_table" in state:
            blk["prompt_scale_shift_table"] = _np_leaf(*state[f"{bp}.prompt_scale_shift_table"], jnp.float32)
        block_list_host.append(blk)
        for k in [k for k in state if k.startswith(f"{bp}.")]:
            del state[k]

    del state
    # Stack field-by-field on host CPU and upload once to TPU HBM (halves peak HBM from ~27 GB to ~13.4 GB)
    params["blocks"] = _stack_host_blocks_to_device(block_list_host, strength)
    del block_list_host
    logger.info(
        "TPU LTX: loaded %d-layer transformer (inner_dim=%d, heads=%d, gated=%s, ca_adaln=%s, qkv_fused=True)",
        cfg.num_layers,
        cfg.inner_dim,
        cfg.num_attention_heads,
        cfg.apply_gated_attention,
        cfg.cross_attention_adaln,
    )
    return cfg, params
