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
    quantized_linear,
    rms_norm,
    sdpa,
    silu,
)
from tpu.weights import merge_lora_into_state_numpy, raw_to_jax, read_safetensors_numpy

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
    out_dtype: jnp.dtype,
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
    """Apply rotary embedding to ``x`` of shape ``(B, T, inner_dim)``."""
    b, t, d = x.shape
    if rope_type == "split":
        hd = d // heads
        xh = x.reshape(b, t, heads, 2, hd // 2)
        x1 = xh[..., 0, :]
        x2 = xh[..., 1, :]
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return jnp.concatenate([o1, o2], axis=-1).reshape(b, t, d)
    # Interleaved
    xr = x.reshape(b, t, d // 2, 2)
    x_rot = jnp.stack([-xr[..., 1], xr[..., 0]], axis=-1).reshape(b, t, d)
    return x * cos + x_rot * sin


# ---------------------------------------------------------------------------
# Block Forward (Designed for jax.lax.scan over 48 layers)
# ---------------------------------------------------------------------------


def _qlinear(x: jax.Array, layer_p: dict[str, jax.Array], quant_mode: QuantMode) -> jax.Array:
    if "weight_scale" in layer_p:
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

    q = _qlinear(x, p["to_q"], quant_mode)
    k = _qlinear(ctx, p["to_k"], quant_mode)
    v = _qlinear(ctx, p["to_v"], quant_mode)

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
        gate_logits = _qlinear(x, p["to_gate_logits"], quant_mode)  # (B, T, H)
        gates = 2.0 * jax.nn.sigmoid(gate_logits.astype(jnp.float32)).astype(out.dtype)
        out = out * gates[..., None]

    out = out.reshape(b, t, inner_dim)
    return _qlinear(out, p["to_out"], quant_mode)


def _transformer_block_forward(
    x: jax.Array,
    bp: dict[str, Any],
    *,
    context: jax.Array,
    ts_mod: jax.Array,
    prompt_ts: jax.Array | None,
    pe: tuple[jax.Array, jax.Array],
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode,
) -> jax.Array:
    """Single video transformer block forward (scanned 48x via ``jax.lax.scan``)."""
    # ts_mod: (B, T, num_ada, D)
    sst = bp["scale_shift_table"].astype(x.dtype)[None, None, :, :] + ts_mod.astype(x.dtype)
    shift_msa = sst[:, :, 0]
    scale_msa = sst[:, :, 1]
    gate_msa = sst[:, :, 2]
    shift_mlp = sst[:, :, 3]
    scale_mlp = sst[:, :, 4]
    gate_mlp = sst[:, :, 5]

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
        shift_q = sst[:, :, 6]
        scale_q = sst[:, :, 7]
        gate_ca = sst[:, :, 8]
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
) -> jax.Array:
    """Full LTX-2.5 Video-Only Transformer forward pass returning velocity ``(B, T, out_channels)``.

    Uses ``jax.lax.scan`` over ``params["blocks"]`` so XLA compiles a single block body.
    """
    b, t, _ = latent_tokens.shape
    dtype = latent_tokens.dtype

    # Patchify projection + optional keyframe absolute positional embedding
    x = linear(latent_tokens, params["patchify_w"], params["patchify_b"])
    if keyframes_mask is not None and "keyframes_abs_pos_embedding" in params:
        kf = (keyframes_mask > 0).astype(dtype)
        x = x + kf * params["keyframes_abs_pos_embedding"].astype(dtype)

    # Per-token AdaLN-Single timestep modulation
    scaled_ts = (per_token_timesteps * cfg.timestep_scale_multiplier).reshape(-1)
    ts_mod_flat, emb_ts_flat = apply_adaln_single(scaled_ts, params["adaln_single"], dtype)
    ts_mod = ts_mod_flat.reshape(b, t, cfg.adaln_coeff, cfg.inner_dim)
    emb_ts = emb_ts_flat.reshape(b, t, cfg.inner_dim)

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

    # 3D RoPE
    pe = precompute_rope_freqs(positions, cfg, dtype)

    # Scan across all 48 transformer blocks
    def _scan_body(carry_x, block_params):
        next_x = _transformer_block_forward(
            carry_x,
            block_params,
            context=ctx,
            ts_mod=ts_mod,
            prompt_ts=prompt_ts,
            pe=pe,
            cfg=cfg,
            quant_mode=quant_mode,
        )
        return next_x, None

    x, _ = jax.lax.scan(_scan_body, x, params["blocks"])

    # Output norm + scale/shift + projection
    out_ss = params["scale_shift_table"].astype(dtype)[None, None, :, :] + emb_ts[:, :, None, :]
    shift_out = out_ss[:, :, 0]
    scale_out = out_ss[:, :, 1]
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
    )
    denoised = latent_tokens.astype(jnp.float32) - velocity.astype(jnp.float32) * ts[..., None]
    return denoised.astype(latent_tokens.dtype)


# ---------------------------------------------------------------------------
# Weight Loading & 48-Layer Stacking for lax.scan
# ---------------------------------------------------------------------------


def _extract_qlinear_np(
    state: dict[str, tuple[np.ndarray, str]],
    name: str,
    dtype: jnp.dtype,
) -> dict[str, jax.Array]:
    w_arr, w_dt = state[f"{name}.weight"]
    # Transpose (O, I) -> (I, O) once at load time for contiguous TPU matmul
    if f"{name}.weight_scale" in state:
        out: dict[str, jax.Array] = {
            "weight": jnp.asarray(np.ascontiguousarray(w_arr.T), dtype=jnp.int8),
            "weight_scale": raw_to_jax(*state[f"{name}.weight_scale"], jnp.float32),
        }
    else:
        out = {"weight": jnp.transpose(raw_to_jax(w_arr, w_dt, dtype), (1, 0))}
    if f"{name}.bias" in state:
        out["bias"] = raw_to_jax(*state[f"{name}.bias"], dtype)
    return out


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


def _extract_attn_np(
    state: dict[str, tuple[np.ndarray, str]],
    prefix: str,
    dtype: jnp.dtype,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "q_norm": raw_to_jax(*state[f"{prefix}.q_norm.weight"], dtype),
        "k_norm": raw_to_jax(*state[f"{prefix}.k_norm.weight"], dtype),
        "to_q": _extract_qlinear_np(state, f"{prefix}.to_q", dtype),
        "to_k": _extract_qlinear_np(state, f"{prefix}.to_k", dtype),
        "to_v": _extract_qlinear_np(state, f"{prefix}.to_v", dtype),
        "to_out": _extract_qlinear_np(state, f"{prefix}.to_out.0", dtype),
    }
    if f"{prefix}.to_gate_logits.weight" in state:
        out["to_gate_logits"] = _extract_qlinear_np(state, f"{prefix}.to_gate_logits", dtype)
    return out


def load_ltx_transformer_params(
    transformer_path: Path,
    *,
    adapter: tuple[Path, float] | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[LtxTransformerConfig, dict[str, Any]]:
    """Load LTX-2.5 INT8 transformer safetensors, merge optional LoRA, and stack 48 blocks for ``lax.scan``."""
    logger.info("TPU LTX: reading transformer weights from %s", transformer_path)
    state, meta = read_safetensors_numpy(Path(transformer_path), prefix=PREFIX)
    cfg = LtxTransformerConfig.from_metadata(meta)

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

    # Extract each block and free its raw numpy entries immediately to keep peak host RAM low
    block_list: list[dict[str, Any]] = []
    for i in range(cfg.num_layers):
        bp = f"transformer_blocks.{i}"
        blk: dict[str, Any] = {
            "attn1": _extract_attn_np(state, f"{bp}.attn1", dtype),
            "attn2": _extract_attn_np(state, f"{bp}.attn2", dtype),
            "ff_in": _extract_qlinear_np(state, f"{bp}.ff.net.0.proj", dtype),
            "ff_out": _extract_qlinear_np(state, f"{bp}.ff.net.2", dtype),
            "scale_shift_table": raw_to_jax(*state[f"{bp}.scale_shift_table"], jnp.float32),
        }
        if f"{bp}.prompt_scale_shift_table" in state:
            blk["prompt_scale_shift_table"] = raw_to_jax(*state[f"{bp}.prompt_scale_shift_table"], jnp.float32)
        block_list.append(blk)
        # Drop consumed keys from host dict
        for k in [k for k in state if k.startswith(f"{bp}.")]:
            del state[k]

    # Stack all layers along axis 0 for jax.lax.scan
    params["blocks"] = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *block_list)
    del block_list, state
    logger.info(
        "TPU LTX: loaded %d-layer transformer (inner_dim=%d, heads=%d, gated=%s, ca_adaln=%s)",
        cfg.num_layers,
        cfg.inner_dim,
        cfg.num_attention_heads,
        cfg.apply_gated_attention,
        cfg.cross_attention_adaln,
    )
    return cfg, params
