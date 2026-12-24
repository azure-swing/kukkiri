"""Core JAX/TPU operators for LTX-2.5, BasicVSR++, and RF-DETR.

Design priorities for TPU v6e (Trillium):
- Native NDHWC / NHWC tensor layouts for 3D/2D convolutions (zero layout transposes).
- Native W8A8 (INT8 -> INT32 accumulation on v6e MXU) and W8A16 (INT8 weight storage,
  on-the-fly BF16 dequantization) quantized linear layers.
- LTX streaming attention lives in ``tpu.ltx_attention``.
- Pure JAX `grid_sample` and `deform_conv2d` (DCNv2) matching PyTorch / torchvision.
"""

from __future__ import annotations

import math
import os
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
from jax import lax

QuantMode = Literal["w8a16", "w8a8"]


# ---------------------------------------------------------------------------
# Normalization & Activations
# ---------------------------------------------------------------------------


def rms_norm(x: jax.Array, weight: jax.Array | None = None, eps: float = 1e-6) -> jax.Array:
    """Last-dim RMSNorm computed in FP32 for numerical stability."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    y = (x_f32 * inv_rms).astype(x.dtype)
    if weight is not None:
        y = y * weight.astype(x.dtype)
    return y


def layer_norm_no_affine(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Last-dim LayerNorm without elementwise affine (matches LTXModel.norm_out)."""
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean((x_f32 - mean) ** 2, axis=-1, keepdims=True)
    return ((x_f32 - mean) * lax.rsqrt(var + eps)).astype(x.dtype)


def pixel_norm(x: jax.Array, axis: int = -1, eps: float = 1e-8) -> jax.Array:
    """Per-location RMS normalization along channel axis (NDHWC default axis=-1)."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=axis, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype)


def group_norm_ndhwc(
    x: jax.Array,
    weight: jax.Array | None,
    bias: jax.Array | None,
    num_groups: int = 32,
    eps: float = 1e-6,
) -> jax.Array:
    """GroupNorm operating directly on channels-last (N, ..., C) tensors."""
    orig_shape = x.shape
    n = orig_shape[0]
    c = orig_shape[-1]
    x_f32 = x.astype(jnp.float32).reshape(n, -1, num_groups, c // num_groups)
    mean = jnp.mean(x_f32, axis=(1, 3), keepdims=True)
    var = jnp.mean((x_f32 - mean) ** 2, axis=(1, 3), keepdims=True)
    y = ((x_f32 - mean) * lax.rsqrt(var + eps)).reshape(orig_shape).astype(x.dtype)
    if weight is not None:
        y = y * weight.astype(x.dtype)
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


def gelu_tanh(x: jax.Array) -> jax.Array:
    """Exact match to PyTorch `F.gelu(x, approximate='tanh')`."""
    return jax.nn.gelu(x, approximate=True)


def silu(x: jax.Array) -> jax.Array:
    return jax.nn.silu(x)


def leaky_relu(x: jax.Array, negative_slope: float = 0.1) -> jax.Array:
    return jax.nn.leaky_relu(x, negative_slope=negative_slope)


# ---------------------------------------------------------------------------
# Linear & Quantized Linear (W8A16 / W8A8)
# ---------------------------------------------------------------------------


def linear(x: jax.Array, weight: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    """Dense projection with weight stored as (in_features, out_features) for contiguous TPU matmul."""
    y = lax.dot_general(
        x,
        weight.astype(x.dtype),
        dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


def quantize_activations_i8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Dynamic per-token symmetric INT8 quantization using reciprocal multiply (no elementwise division)."""
    x_f32 = x.astype(jnp.float32)
    max_abs = jnp.maximum(jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True), 1e-8)
    inv_scale = 127.0 / max_abs
    act_scale = max_abs * (1.0 / 127.0)
    q_x = jnp.clip(jnp.round(x_f32 * inv_scale), -127.0, 127.0).astype(jnp.int8)
    return q_x, act_scale


def quantized_linear_prequant(
    q_x: jax.Array,
    act_scale: jax.Array,
    weight_i8: jax.Array,
    weight_scale: jax.Array,
    bias: jax.Array | None = None,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """W8A8 linear layer reusing pre-quantized ``(q_x, act_scale)`` across shared projections."""
    y_i32 = lax.dot_general(
        q_x,
        weight_i8,
        dimension_numbers=(((q_x.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    y = (y_i32.astype(jnp.float32) * act_scale * weight_scale.astype(jnp.float32)).astype(out_dtype)
    if bias is not None:
        y = y + bias.astype(out_dtype)
    return y


def quantized_linear(
    x: jax.Array,
    weight_i8: jax.Array,
    weight_scale: jax.Array,
    bias: jax.Array | None = None,
    mode: QuantMode = "w8a16",
) -> jax.Array:
    """INT8-weight linear layer optimized for TPU v6e.

    Args:
        x: Activation tensor of shape ``(..., in_features)``.
        weight_i8: INT8 weight transposed to ``(in_features, out_features)``.
        weight_scale: FP32 per-output-channel scale of shape ``(out_features,)``.
        bias: Optional bias of shape ``(out_features,)``.
        mode:
            - ``"w8a16"``: Keep weights in INT8 (50% HBM savings), dequantize on the fly
              to ``x.dtype`` (BF16 on TPU v6e) inside the XLA fused matmul.
            - ``"w8a8"``: Dynamic per-token INT8 activation quantization + native
              INT8xINT8 -> INT32 dot_general,
              matching ``kukkiri.ltx.Int8Linear`` (falls back to W8A16 when token
              count ``<= 16`` to avoid VPU overhead and precision loss).
    """
    rows = math.prod(x.shape[:-1])
    if mode == "w8a8" and rows > 16:
        q_x, act_scale = quantize_activations_i8(x)
        return quantized_linear_prequant(q_x, act_scale, weight_i8, weight_scale, bias, out_dtype=x.dtype)
    # Post-multiply per-output-channel FP32 weight_scale after dot_general so XLA can fuse
    # int8->bf16 weight dequantization on TPU MXU without losing scale precision to BF16.
    y = lax.dot_general(
        x,
        weight_i8.astype(x.dtype),
        dimension_numbers=(((x.ndim - 1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    y = (y * weight_scale.astype(jnp.float32)).astype(x.dtype)
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


# ---------------------------------------------------------------------------
# Scaled Dot-Product Attention
# ---------------------------------------------------------------------------


def sdpa(q: jax.Array, k: jax.Array, v: jax.Array, bias: jax.Array | None = None) -> jax.Array:
    """Compatibility entry point. LTX calls its masked, tiled operator directly."""
    if bias is not None:
        return jax.nn.dot_product_attention(q, k, v, bias=bias)
    from tpu.ltx_attention import ltx_attention

    return ltx_attention(q, k, v)


# ---------------------------------------------------------------------------
# Convolutions (Native NDHWC / NHWC for TPU)
# ---------------------------------------------------------------------------


def conv2d_nhwc(
    x: jax.Array,
    weight_hwio: jax.Array,
    bias: jax.Array | None = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (1, 1),
    dilation: tuple[int, int] = (1, 1),
    groups: int = 1,
) -> jax.Array:
    """2D convolution on NHWC tensors with HWIO kernel."""
    ph, pw = padding
    y = lax.conv_general_dilated(
        lhs=x,
        rhs=weight_hwio.astype(x.dtype),
        window_strides=stride,
        padding=((ph, ph), (pw, pw)),
        rhs_dilation=dilation,
        feature_group_count=groups,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


_CONV2D_T_MAX_BYTES = 2 * 1024 * 1024 * 1024


def _use_conv2d_t_fastpath(
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    stride: tuple[int, int, int],
    dilation: tuple[int, int, int],
    itemsize: int,
    *,
    force: bool = False,
) -> bool:
    """Fold temporal kernel ``kt`` into channels as a 4D NHWC 2D conv on TPU.

    XLA TPU's 4D NHWC 2D convolution compiler achieves significantly higher MXU
    utilization than 5D NDHWC 3D convolution (e.g. ``3*128 = 384`` fills the v6e
    256x256 MXU while cutting compile time ~2x) with bit-exact results.
    """
    kt = w_shape[0]
    if kt <= 1 or stride != (1, 1, 1) or dilation != (1, 1, 1):
        return False
    if not force and (jax.default_backend() != "tpu" or os.environ.get("KUKKIRI_VAE_CONV2D_T") == "0"):
        return False
    b, f, h, w, c = x_shape
    if not force and f < 16:
        return False
    return (b * f * h * w * kt * c * itemsize) <= _CONV2D_T_MAX_BYTES


def _conv3d_via_2d_concat_t(
    x_tpad: jax.Array,
    weight_dhwio: jax.Array,
    f_out: int,
    spatial_padding_mode: str,
    preferred_element_type: jnp.dtype,
) -> jax.Array:
    """Bit-exact 3D conv via 4D NHWC 2D conv with ``kt`` temporal slices packed along channels."""
    b, _, h, w, c_in = x_tpad.shape
    kt, kh, kw, _, c_out = weight_dhwio.shape
    x_cat = jnp.concatenate([x_tpad[:, t : t + f_out] for t in range(kt)], axis=-1).reshape(b * f_out, h, w, kt * c_in)
    ph, pw = kh // 2, kw // 2
    if spatial_padding_mode == "zeros":
        conv_pad = ((ph, ph), (pw, pw))
    else:
        pad_mode = "reflect" if spatial_padding_mode == "reflect" else "edge"
        if ph > 0 or pw > 0:
            x_cat = jnp.pad(x_cat, ((0, 0), (ph, ph), (pw, pw), (0, 0)), mode=pad_mode)
        conv_pad = ((0, 0), (0, 0))
    w_2d = jnp.transpose(weight_dhwio, (1, 2, 0, 3, 4)).reshape(kh, kw, kt * c_in, c_out)
    y_2d = lax.conv_general_dilated(
        lhs=x_cat,
        rhs=w_2d,
        window_strides=(1, 1),
        padding=conv_pad,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
        preferred_element_type=preferred_element_type,
    )
    return y_2d.reshape(b, f_out, h, w, c_out)


def causal_conv3d_ndhwc(
    x: jax.Array,
    weight_dhwio: jax.Array,
    bias: jax.Array | None = None,
    stride: tuple[int, int, int] = (1, 1, 1),
    dilation: tuple[int, int, int] = (1, 1, 1),
    causal: bool = True,
    spatial_padding_mode: str = "zeros",
) -> jax.Array:
    """Exact JAX NDHWC equivalent of ``ltx_core.model.video_vae.convolution.CausalConv3d``.

    Matches PyTorch's edge-frame temporal replication and spatial padding mode
    (zeros / reflect / replicate).
    """
    kt, kh, kw = weight_dhwio.shape[:3]
    front = (kt - 1) if causal else (kt - 1) // 2
    back = 0 if causal else front
    f_out = x.shape[1]

    use_2d = _use_conv2d_t_fastpath(x.shape, weight_dhwio.shape, stride, dilation, jnp.dtype(x.dtype).itemsize)
    if front > 0 or back > 0:
        x = jnp.pad(x, ((0, 0), (front, back), (0, 0), (0, 0), (0, 0)), mode="edge")

    if use_2d:
        y = _conv3d_via_2d_concat_t(
            x, weight_dhwio.astype(x.dtype), f_out, spatial_padding_mode, jnp.float32
        ).astype(x.dtype)
    else:
        ph, pw = kh // 2, kw // 2
        if spatial_padding_mode == "zeros":
            conv_pad = ((0, 0), (ph, ph), (pw, pw))
        else:
            pad_mode = "reflect" if spatial_padding_mode == "reflect" else "edge"
            if ph > 0 or pw > 0:
                x = jnp.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw), (0, 0)), mode=pad_mode)
            conv_pad = ((0, 0), (0, 0), (0, 0))

        y = lax.conv_general_dilated(
            lhs=x,
            rhs=weight_dhwio.astype(x.dtype),
            window_strides=stride,
            padding=conv_pad,
            rhs_dilation=dilation,
            dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
            preferred_element_type=jnp.float32,
        ).astype(x.dtype)
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


def causal_conv3d_w8a8_ndhwc(
    x: jax.Array,
    weight_i8_dhwio: jax.Array,
    weight_scale: jax.Array,
    bias: jax.Array | None = None,
    stride: tuple[int, int, int] = (1, 1, 1),
    dilation: tuple[int, int, int] = (1, 1, 1),
    causal: bool = True,
    spatial_padding_mode: str = "zeros",
) -> jax.Array:
    """Native INT8xINT8 -> INT32 3D causal convolution on TPU v6e MXU.

    Quantizes activations per-tensor symmetrically before temporal/spatial padding
    (halving HBM pad copy bandwidth) and rescales with per-output-channel FP32
    ``weight_scale`` after INT32 accumulation.
    """
    kt, kh, kw = weight_i8_dhwio.shape[:3]
    front = (kt - 1) if causal else (kt - 1) // 2
    back = 0 if causal else front
    f_out = x.shape[1]

    x_f32 = x.astype(jnp.float32)
    max_abs = jnp.maximum(jnp.max(jnp.abs(x_f32), keepdims=True), 1e-8)
    act_scale = max_abs * (1.0 / 127.0)
    x_i8 = jnp.clip(jnp.round(x_f32 * (127.0 / max_abs)), -127.0, 127.0).astype(jnp.int8)

    use_2d = _use_conv2d_t_fastpath(x_i8.shape, weight_i8_dhwio.shape, stride, dilation, 1)
    if front > 0 or back > 0:
        x_i8 = jnp.pad(x_i8, ((0, 0), (front, back), (0, 0), (0, 0), (0, 0)), mode="edge")

    if use_2d:
        y_i32 = _conv3d_via_2d_concat_t(x_i8, weight_i8_dhwio, f_out, spatial_padding_mode, jnp.int32)
    else:
        ph, pw = kh // 2, kw // 2
        if spatial_padding_mode == "zeros":
            conv_pad = ((0, 0), (ph, ph), (pw, pw))
        else:
            pad_mode = "reflect" if spatial_padding_mode == "reflect" else "edge"
            if ph > 0 or pw > 0:
                x_i8 = jnp.pad(x_i8, ((0, 0), (0, 0), (ph, ph), (pw, pw), (0, 0)), mode=pad_mode)
            conv_pad = ((0, 0), (0, 0), (0, 0))

        y_i32 = lax.conv_general_dilated(
            lhs=x_i8,
            rhs=weight_i8_dhwio,
            window_strides=stride,
            padding=conv_pad,
            rhs_dilation=dilation,
            dimension_numbers=("NDHWC", "DHWIO", "NDHWC"),
            preferred_element_type=jnp.int32,
        )
    y = (y_i32.astype(jnp.float32) * act_scale * weight_scale.astype(jnp.float32)[None, None, None, None, :]).astype(
        x.dtype
    )
    if bias is not None:
        y = y + bias.astype(x.dtype)
    return y


# ---------------------------------------------------------------------------
# Bilinear grid_sample & Deformable Convolution v2 (for BasicVSR++)
# ---------------------------------------------------------------------------


def grid_sample_nhwc(
    x: jax.Array,
    grid: jax.Array,
    padding_mode: Literal["zeros", "border"] = "zeros",
    align_corners: bool = True,
) -> jax.Array:
    """Pure JAX bilinear ``grid_sample`` on NHWC tensors matching ``torch.nn.functional.grid_sample``.

    Args:
        x: Input tensor ``(N, H, W, C)``.
        grid: Normalized coordinates ``(N, H_out, W_out, 2)`` in ``[-1, 1]`` ordered ``(x, y)``.
        padding_mode: ``"zeros"`` or ``"border"``.
        align_corners: Same semantics as PyTorch.
    """
    n, h, w, c = x.shape
    gx = grid[..., 0].astype(jnp.float32)
    gy = grid[..., 1].astype(jnp.float32)

    if align_corners:
        ix = ((gx + 1.0) * 0.5) * max(w - 1, 0)
        iy = ((gy + 1.0) * 0.5) * max(h - 1, 0)
    else:
        ix = ((gx + 1.0) * w - 1.0) * 0.5
        iy = ((gy + 1.0) * h - 1.0) * 0.5

    if padding_mode == "border":
        ix = jnp.clip(ix, 0.0, max(w - 1, 0))
        iy = jnp.clip(iy, 0.0, max(h - 1, 0))

    ix0 = jnp.floor(ix).astype(jnp.int32)
    iy0 = jnp.floor(iy).astype(jnp.int32)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    fx = ix - ix0.astype(jnp.float32)
    fy = iy - iy0.astype(jnp.float32)

    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy

    def _gather(iy_idx: jax.Array, ix_idx: jax.Array) -> jax.Array:
        if padding_mode == "border":
            iy_c = jnp.clip(iy_idx, 0, h - 1)
            ix_c = jnp.clip(ix_idx, 0, w - 1)
            batch_idx = jnp.arange(n, dtype=jnp.int32)[:, None, None]
            return x[batch_idx, iy_c, ix_c].astype(jnp.float32)
        valid = (iy_idx >= 0) & (iy_idx < h) & (ix_idx >= 0) & (ix_idx < w)
        iy_c = jnp.clip(iy_idx, 0, h - 1)
        ix_c = jnp.clip(ix_idx, 0, w - 1)
        batch_idx = jnp.arange(n, dtype=jnp.int32)[:, None, None]
        vals = x[batch_idx, iy_c, ix_c].astype(jnp.float32)
        return jnp.where(valid[..., None], vals, 0.0)

    v00 = _gather(iy0, ix0)
    v01 = _gather(iy0, ix1)
    v10 = _gather(iy1, ix0)
    v11 = _gather(iy1, ix1)

    out = (
        v00 * w00[..., None]
        + v01 * w01[..., None]
        + v10 * w10[..., None]
        + v11 * w11[..., None]
    )
    return out.astype(x.dtype)


def deform_conv2d_nhwc(
    x: jax.Array,
    offset: jax.Array,
    mask: jax.Array,
    weight_oihw: jax.Array,
    bias: jax.Array | None = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (1, 1),
    dilation: tuple[int, int] = (1, 1),
    deform_groups: int = 16,
) -> jax.Array:
    """Pure JAX modulated deformable 2D convolution matching ``torchvision.ops.deform_conv2d``.

    Args:
        x: Input tensor ``(N, H, W, C_in)``.
        offset: Offset tensor ``(N, H_out, W_out, 2 * deform_groups * kH * kW)`` where
            channel ordering matches PyTorch: ``(deform_groups, kH, kW, 2)`` with ``(dy, dx)``.
        mask: Modulation mask ``(N, H_out, W_out, deform_groups * kH * kW)`` ordered
            ``(deform_groups, kH, kW)``.
        weight_oihw: Convolution weight ``(C_out, C_in, kH, kW)`` (PyTorch layout).
        bias: Optional bias ``(C_out,)``.
    """
    n, h_in, w_in, c_in = x.shape
    c_out, c_in_w, kh, kw = weight_oihw.shape
    assert c_in == c_in_w, f"Channel mismatch: {c_in} vs {c_in_w}"
    c_per_g = c_in // deform_groups
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    h_out, w_out = offset.shape[1], offset.shape[2]
    k_area = kh * kw

    # Reshape offset to (N, H_out, W_out, G, K, 2) -> (dy, dx)
    off = offset.astype(jnp.float32).reshape(n, h_out, w_out, deform_groups, k_area, 2)
    msk = mask.astype(jnp.float32).reshape(n, h_out, w_out, deform_groups, k_area)

    # Base output grid coordinates (H_out, W_out)
    oh = jnp.arange(h_out, dtype=jnp.float32) * sh - ph
    ow = jnp.arange(w_out, dtype=jnp.float32) * sw - pw
    # Kernel tap coordinates (K,)
    ky = (jnp.arange(kh, dtype=jnp.float32) * dh)[:, None]
    kx = (jnp.arange(kw, dtype=jnp.float32) * dw)[None, :]
    ky_flat = jnp.broadcast_to(ky, (kh, kw)).reshape(k_area)
    kx_flat = jnp.broadcast_to(kx, (kh, kw)).reshape(k_area)

    # Sample positions: (N, H_out, W_out, G, K)
    py = oh[None, :, None, None, None] + ky_flat[None, None, None, None, :] + off[..., 0]
    px = ow[None, None, :, None, None] + kx_flat[None, None, None, None, :] + off[..., 1]

    # Bilinear interpolation (zeros out-of-bounds, exact match to torchvision DCNv2)
    y0 = jnp.floor(py).astype(jnp.int32)
    x0 = jnp.floor(px).astype(jnp.int32)
    y1 = y0 + 1
    x1 = x0 + 1

    ly = py - y0.astype(jnp.float32)
    lx = px - x0.astype(jnp.float32)
    hy = 1.0 - ly
    hx = 1.0 - lx

    # Group x channels: (N, H_in, W_in, G, C_per_g)
    x_g = x.reshape(n, h_in, w_in, deform_groups, c_per_g).astype(jnp.float32)
    b_idx = jnp.arange(n, dtype=jnp.int32)[:, None, None, None, None]
    g_idx = jnp.arange(deform_groups, dtype=jnp.int32)[None, None, None, :, None]

    def _sample(yi: jax.Array, xi: jax.Array) -> jax.Array:
        valid = (yi >= 0) & (yi < h_in) & (xi >= 0) & (xi < w_in)
        yc = jnp.clip(yi, 0, h_in - 1)
        xc = jnp.clip(xi, 0, w_in - 1)
        vals = x_g[b_idx, yc, xc, g_idx]  # (N, H_out, W_out, G, K, C_per_g)
        return jnp.where(valid[..., None], vals, 0.0)

    sampled = (
        _sample(y0, x0) * (hy * hx)[..., None]
        + _sample(y0, x1) * (hy * lx)[..., None]
        + _sample(y1, x0) * (ly * hx)[..., None]
        + _sample(y1, x1) * (ly * lx)[..., None]
    )
    sampled = sampled * msk[..., None]  # (N, H_out, W_out, G, K, C_per_g)
    # Reorder to match weight layout (C_out, G, C_per_g, K) -> flatten (G * C_per_g * K)
    # Cast inputs to x.dtype (BF16 on TPU) with FP32 accumulation so matmul runs on the BF16 MXU.
    cols = jnp.transpose(sampled, (0, 1, 2, 3, 5, 4)).reshape(n, h_out, w_out, c_in * k_area).astype(x.dtype)
    w_mat = weight_oihw.reshape(c_out, c_in * k_area).T.astype(x.dtype)
    out = lax.dot_general(
        cols,
        w_mat,
        dimension_numbers=(((3,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)
    if bias is not None:
        out = out + bias.astype(x.dtype)
    return out


# ---------------------------------------------------------------------------
# Resizing utilities (matching PyTorch bilinear/bicubic/area)
# ---------------------------------------------------------------------------


def resize_nhwc(
    x: jax.Array,
    size: tuple[int, int],
    method: str = "bilinear",
    antialias: bool = False,
) -> jax.Array:
    """Resize NHWC tensor ``(N, H, W, C)`` to ``(N, size[0], size[1], C)``."""
    n, _, _, c = x.shape
    return jax.image.resize(x, (n, size[0], size[1], c), method=method, antialias=antialias)


def resize_bilinear_align_corners_nhwc(x: jax.Array, size: tuple[int, int]) -> jax.Array:
    """Exact match to ``F.interpolate(..., mode='bilinear', align_corners=True)`` on NHWC."""
    n, h_in, w_in, c = x.shape
    h_out, w_out = size
    gy = jnp.linspace(-1.0, 1.0, h_out, dtype=jnp.float32)
    gx = jnp.linspace(-1.0, 1.0, w_out, dtype=jnp.float32)
    yy, xx = jnp.meshgrid(gy, gx, indexing="ij")
    grid = jnp.stack([xx, yy], axis=-1)[None]
    grid = jnp.broadcast_to(grid, (n, h_out, w_out, 2))
    return grid_sample_nhwc(x, grid, padding_mode="border", align_corners=True)


def avg_pool2d_nhwc(x: jax.Array, window: Sequence[int] = (2, 2), strides: Sequence[int] = (2, 2)) -> jax.Array:
    """2D average pooling on NHWC tensors."""
    return lax.reduce_window(
        x.astype(jnp.float32),
        0.0,
        lax.add,
        window_dimensions=(1, window[0], window[1], 1),
        window_strides=(1, strides[0], strides[1], 1),
        padding="VALID",
    ).astype(x.dtype) / float(window[0] * window[1])
