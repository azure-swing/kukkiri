"""Pure JAX implementation of LTX-2.5 22B Distilled Video-Only DiT Transformer.

Key TPU v6e (Trillium) optimizations:
1. ``jax.lax.scan`` over all 48 identical transformer blocks: stacks weights into a single
   ``(48, ...)`` PyTree so XLA compiles only 1 block (~15s vs ~5min unrolled).
2. Native INT8 weight residency (~13.4 GB HBM total, fitting comfortably inside a single
   32 GB TPU v6e chip with zero CPU offload and zero 3-pass staging).
3. Selectable ``w8a16`` (on-the-fly BF16 matmul, 918 TFLOPS) or ``w8a8`` (native INT8xINT8
   -> INT32 accumulation, 1836 TOPS on v6e MXU).
4. Exact parity with ``ltx_core`` commit ``f0f2f860``:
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tpu.ops import (
    QuantMode,
    gelu_tanh,
    layer_norm_no_affine,
    linear,
    quantize_activations_i8,
    quantized_linear,
    quantized_linear_prequant,
    rms_norm,
    sdpa,
    silu,
)
from tpu.weights import merge_lora_into_state_numpy, raw_to_f32_np, raw_to_jax, read_safetensors_numpy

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
    """Apply rotary embedding to ``x`` of shape ``(B, T, inner_dim)`` in FP32, casting back to ``x.dtype``."""
    b, t, d = x.shape
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    cos_f32 = cos.astype(jnp.float32)
    sin_f32 = sin.astype(jnp.float32)
    if rope_type == "split":
        hd = d // heads
        xh = x_f32.reshape(b, t, heads, 2, hd // 2)
        x1 = xh[..., 0, :]
        x2 = xh[..., 1, :]
        o1 = x1 * cos_f32 - x2 * sin_f32
        o2 = x2 * cos_f32 + x1 * sin_f32
        return jnp.concatenate([o1, o2], axis=-1).reshape(b, t, d).astype(orig_dtype)
    # Interleaved
    xr = x_f32.reshape(b, t, d // 2, 2)
    x_rot = jnp.stack([-xr[..., 1], xr[..., 0]], axis=-1).reshape(b, t, d)
    return (x_f32 * cos_f32 + x_rot * sin_f32).astype(orig_dtype)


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
    attn_bias: jax.Array | None = None,
) -> jax.Array:
    ctx = x if context is None else context
    b, t, inner_dim = x.shape
    head_dim = inner_dim // heads

    # In W8A8 mode, quantize `x` once when shared across QKV/Q and gate_logits (or unfused Q/K/V)
    x_prequant: tuple[jax.Array, jax.Array] | None = None
    if quant_mode == "w8a8" and (b * t) > 16:
        x_q_key = "to_qkv" if (context is None and "to_qkv" in p) else "to_q"
        x_quant_count = int("weight_scale" in p[x_q_key])
        if context is None and "to_qkv" not in p:
            x_quant_count += int("weight_scale" in p.get("to_k", {})) + int("weight_scale" in p.get("to_v", {}))
        if "to_gate_logits" in p and "weight_scale" in p["to_gate_logits"]:
            x_quant_count += 1
        if x_quant_count >= 2:
            x_prequant = quantize_activations_i8(x)

    if context is None and "to_qkv" in p:
        qkv = _qlinear(x, p["to_qkv"], quant_mode, prequant=x_prequant)
        q, k, v = jnp.split(qkv, 3, axis=-1)
    elif "to_kv" in p:
        q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
        kv = _qlinear(ctx, p["to_kv"], quant_mode)
        k, v = jnp.split(kv, 2, axis=-1)
    else:
        q = _qlinear(x, p["to_q"], quant_mode, prequant=x_prequant)
        ctx_prequant = x_prequant if context is None else None
        k = _qlinear(ctx, p["to_k"], quant_mode, prequant=ctx_prequant)
        v = _qlinear(ctx, p["to_v"], quant_mode, prequant=ctx_prequant)

    q = rms_norm(q, p["q_norm"], eps=norm_eps)
    k = rms_norm(k, p["k_norm"], eps=norm_eps)

    if pe is not None:
        q = apply_rope(q, pe[0], pe[1], rope_type, heads)
        k = apply_rope(k, pe[0], pe[1], rope_type, heads)

    qh = q.reshape(b, t, heads, head_dim)
    kh = k.reshape(b, ctx.shape[1], heads, head_dim)
    vh = v.reshape(b, ctx.shape[1], heads, head_dim)

    out = sdpa(qh, kh, vh, bias=attn_bias)

    if "to_gate_logits" in p:
        gate_logits = _qlinear(x, p["to_gate_logits"], quant_mode, prequant=x_prequant)  # (B, T, H)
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


def _transformer_block_forward(
    x: jax.Array,
    bp: dict[str, Any],
    *,
    context: jax.Array,
    ts_mod: jax.Array,
    ts_masks: tuple[jax.Array, jax.Array] | None,
    prompt_ts: jax.Array | None,
    pe: tuple[jax.Array, jax.Array],
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode,
) -> jax.Array:
    """Single video transformer block forward (scanned 48x via ``jax.lax.scan``)."""
    # ts_mod: either dense (B, T, num_ada, D) or compact 3-segment (B, 3, num_ada, D)
    sst = bp["scale_shift_table"].astype(x.dtype)[None, None, :, :] + ts_mod.astype(x.dtype)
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
    )
    x = x + msa_out * gate_msa

    # 2. Text cross-attention (with optional cross-attention AdaLN)
    x_normed = rms_norm(x, eps=cfg.norm_eps)
    if cfg.cross_attention_adaln:
        shift_q = _select_mod(sst, 6, ts_masks)
        scale_q = _select_mod(sst, 7, ts_masks)
        gate_ca = _select_mod(sst, 8, ts_masks)
        kv_mod = bp["prompt_scale_shift_table"].astype(x.dtype)[None, None, :, :]
        if prompt_ts is not None:
            kv_mod = kv_mod + prompt_ts.astype(x.dtype)
        shift_kv = kv_mod[:, :, 0]
        scale_kv = kv_mod[:, :, 1]
        q_in = x_normed * (1.0 + scale_q) + shift_q
        kv_in = context * (1.0 + scale_kv) + shift_kv
        ca_out = _attention_block(
            q_in,
            kv_in,
            bp["attn2"],
            heads=cfg.num_attention_heads,
            norm_eps=cfg.norm_eps,
            rope_type=cfg.rope_type,
            quant_mode=quant_mode,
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
        )

    # 3. Feed-forward (GELU-tanh)
    x_mlp = rms_norm(x, eps=cfg.norm_eps) * (1.0 + scale_mlp) + shift_mlp
    h = gelu_tanh(_qlinear(x_mlp, bp["ff_in"], quant_mode))
    x = x + _qlinear(h, bp["ff_out"], quant_mode) * gate_mlp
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
    if ts_segments is not None:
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

    # Scan across all 48 transformer blocks
    def _scan_body(carry_x, block_params):
        next_x = _transformer_block_forward(
            carry_x,
            block_params,
            context=ctx,
            ts_mod=ts_mod,
            ts_masks=ts_masks,
            prompt_ts=prompt_ts,
            pe=pe,
            cfg=cfg,
            quant_mode=quant_mode,
        )
        return next_x, None

    x, _ = jax.lax.scan(_scan_body, x, params["blocks"])

    # Output norm + scale/shift + projection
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
    )
    denoised = latent_tokens.astype(jnp.float32) - velocity.astype(jnp.float32) * ts[..., None]
    return denoised.astype(latent_tokens.dtype)


# ---------------------------------------------------------------------------
# Weight Loading & 48-Layer Host-Side Stacking for lax.scan
# ---------------------------------------------------------------------------


def _np_leaf(arr: np.ndarray, st_dtype: str, target_dtype: jnp.dtype) -> tuple[np.ndarray, str, jnp.dtype]:
    return (arr, st_dtype, target_dtype)


def _extract_qlinear_host(
    state: dict[str, tuple[np.ndarray, str]],
    name: str,
    dtype: jnp.dtype,
) -> dict[str, tuple[np.ndarray, str, jnp.dtype]]:
    w_arr, w_dt = state[f"{name}.weight"]
    # Transpose (O, I) -> (I, O) on host CPU so weights stay off TPU HBM until stacked.
    w_t = np.ascontiguousarray(w_arr.T)
    if f"{name}.weight_scale" in state:
        sc_arr, sc_dt = state[f"{name}.weight_scale"]
        out: dict[str, tuple[np.ndarray, str, jnp.dtype]] = {
            "weight": _np_leaf(w_t.astype(np.int8, copy=False), "I8", jnp.int8),
            "weight_scale": _np_leaf(raw_to_f32_np(sc_arr, sc_dt), "F32", jnp.float32),
        }
    else:
        out = {"weight": _np_leaf(w_t, w_dt, dtype)}
    if f"{name}.bias" in state:
        b_arr, b_dt = state[f"{name}.bias"]
        out["bias"] = _np_leaf(b_arr, b_dt, dtype)
    return out


def _fuse_qlinears_host(
    layers: list[dict[str, tuple[np.ndarray, str, jnp.dtype]]],
) -> dict[str, tuple[np.ndarray, str, jnp.dtype]] | None:
    """Fuse multiple linear layers sharing the same input (e.g. Q/K/V or K/V) along output dim."""
    has_scale = ["weight_scale" in l for l in layers]
    has_bias = ["bias" in l for l in layers]
    if len(set(has_scale)) != 1 or len(set(has_bias)) != 1:
        return None
    w_dts = {l["weight"][1] for l in layers}
    if len(w_dts) != 1:
        return None
    w_dt = next(iter(w_dts))
    w_tgt = layers[0]["weight"][2]
    fused: dict[str, tuple[np.ndarray, str, jnp.dtype]] = {
        "weight": _np_leaf(np.concatenate([l["weight"][0] for l in layers], axis=1), w_dt, w_tgt),
    }
    if has_scale[0]:
        fused["weight_scale"] = _np_leaf(
            np.concatenate([l["weight_scale"][0] for l in layers], axis=0),
            "F32",
            jnp.float32,
        )
    if has_bias[0]:
        b_dts = {l["bias"][1] for l in layers}
        if len(b_dts) == 1:
            b_dt = next(iter(b_dts))
            fused["bias"] = _np_leaf(
                np.concatenate([l["bias"][0] for l in layers], axis=0),
                b_dt,
                layers[0]["bias"][2],
            )
        else:
            fused["bias"] = _np_leaf(
                np.concatenate([raw_to_f32_np(l["bias"][0], l["bias"][1]) for l in layers], axis=0),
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


def _stack_host_blocks_to_device(blocks_host: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack per-layer NumPy leaves on CPU one field at a time and transfer directly to TPU.

    Avoids the 2x HBM peak (~27 GB) caused by placing 48 individual blocks on TPU HBM and
    then running ``jnp.stack`` on-device.
    """
    sample = blocks_host[0]
    if isinstance(sample, tuple) and len(sample) == 3 and isinstance(sample[0], np.ndarray):
        st_dtype, target_dtype = sample[1], sample[2]
        stacked_np = np.stack([b[0] for b in blocks_host], axis=0)
        return raw_to_jax(stacked_np, st_dtype, target_dtype)
    if isinstance(sample, dict):
        result: dict[str, Any] = {}
        for k in list(sample.keys()):
            sub_list = [blk.pop(k) for blk in blocks_host]
            result[k] = _stack_host_blocks_to_device(sub_list)
            del sub_list
        return result
    raise TypeError(f"Unsupported block leaf type: {type(sample)}")


def load_ltx_transformer_params(
    transformer_path: Path,
    *,
    adapter: tuple[Path, float] | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[LtxTransformerConfig, dict[str, Any]]:
    """Load LTX-2.5 INT8 transformer safetensors, merge optional LoRA, fuse QKV/KV, and stack 48 blocks on host."""
    logger.info("TPU LTX: reading transformer weights from %s", transformer_path)
    state, meta = read_safetensors_numpy(Path(transformer_path), prefix=PREFIX)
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

    if adapter is not None and adapter[1] != 0.0:
        merge_lora_into_state_numpy(state, adapter[0], adapter[1])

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
    params["blocks"] = _stack_host_blocks_to_device(block_list_host)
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
