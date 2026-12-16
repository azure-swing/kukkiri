"""Unit and numerical parity tests for JAX/TPU operators and model forward passes.

Run on Colab TPU or locally (with ``jax`` installed):
    pytest tpu/tests/test_ops_and_models.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tpu.ltx_transformer import LtxTransformerConfig, apply_rope, ltx_video_forward, precompute_rope_freqs
from tpu.ltx_vae import LtxVaeConfig, _patchify_ndhwc, _unpatchify_ndhwc, vae_decode_ndhwc, vae_encode_ndhwc
from tpu.ops import (
    causal_conv3d_ndhwc,
    deform_conv2d_nhwc,
    grid_sample_nhwc,
    pixel_norm,
    quantized_linear,
    rms_norm,
    sdpa,
)
from tpu.runtime import DEFAULT_LTX_FRAME_BUCKETS, select_bucket


def test_bucket_selection():
    assert select_bucket(9, DEFAULT_LTX_FRAME_BUCKETS) == 17
    assert select_bucket(33, DEFAULT_LTX_FRAME_BUCKETS) == 33
    assert select_bucket(70, DEFAULT_LTX_FRAME_BUCKETS) == 81
    assert select_bucket(97, DEFAULT_LTX_FRAME_BUCKETS) == 97
    assert select_bucket(100, DEFAULT_LTX_FRAME_BUCKETS) == 105


def test_quantized_linear_w8a16_vs_w8a8():
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal((2, 32, 64)).astype(np.float32))
    w_i8 = jnp.asarray(rng.integers(-127, 127, size=(64, 48), dtype=np.int8))
    w_sc = jnp.asarray(rng.uniform(0.01, 0.05, size=(48,)).astype(np.float32))
    bias = jnp.asarray(rng.standard_normal((48,)).astype(np.float32))

    y_w8a16 = quantized_linear(x, w_i8, w_sc, bias, mode="w8a16")
    y_w8a8 = quantized_linear(x, w_i8, w_sc, bias, mode="w8a8")
    assert y_w8a16.shape == (2, 32, 48)
    assert y_w8a8.shape == (2, 32, 48)
    rel_err = float(jnp.mean(jnp.abs(y_w8a16 - y_w8a8)) / (jnp.mean(jnp.abs(y_w8a16)) + 1e-6))
    assert rel_err < 0.03


def test_patchify_unpatchify_roundtrip():
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.standard_normal((1, 9, 32, 32, 3)).astype(np.float32))
    p = _patchify_ndhwc(x, 4)
    assert p.shape == (1, 9, 8, 8, 48)
    u = _unpatchify_ndhwc(p, 4)
    assert np.allclose(np.asarray(x), np.asarray(u), atol=1e-6)


def test_split_rope_shapes_and_norm_preservation():
    cfg = LtxTransformerConfig(num_attention_heads=4, attention_head_dim=32, num_layers=1)
    pos = jnp.zeros((1, 3, 16, 2), dtype=jnp.float32)
    cos, sin = precompute_rope_freqs(pos, cfg, jnp.float32)
    assert cos.shape == (1, 16, 4, 16)
    x = jnp.ones((1, 16, 128), dtype=jnp.float32)
    y = apply_rope(x, cos, sin, "split", 4)
    assert y.shape == x.shape
    assert np.allclose(np.linalg.norm(np.asarray(x), axis=-1), np.linalg.norm(np.asarray(y), axis=-1), atol=1e-4)


def test_grid_sample_and_deform_conv_vs_pytorch():
    torch = pytest.importorskip("torch")
    tv_ops = pytest.importorskip("torchvision.ops")
    rng = np.random.default_rng(42)

    # 1. grid_sample parity
    x_np = rng.standard_normal((2, 8, 10, 4)).astype(np.float32)
    grid_np = rng.uniform(-1.2, 1.2, size=(2, 8, 10, 2)).astype(np.float32)
    y_jax = np.asarray(grid_sample_nhwc(jnp.asarray(x_np), jnp.asarray(grid_np), padding_mode="zeros", align_corners=True))
    y_pt = (
        torch.nn.functional.grid_sample(
            torch.from_numpy(x_np).permute(0, 3, 1, 2),
            torch.from_numpy(grid_np),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        .permute(0, 2, 3, 1)
        .numpy()
    )
    assert np.allclose(y_jax, y_pt, atol=1e-5)

    # 2. deform_conv2d parity (deform_groups=4, 3x3 kernel)
    n, h, w, cin, cout, g = 1, 8, 8, 8, 6, 4
    x_d = rng.standard_normal((n, h, w, cin)).astype(np.float32)
    off_d = rng.uniform(-2.0, 2.0, size=(n, h, w, 2 * g * 9)).astype(np.float32)
    msk_d = rng.uniform(0.0, 1.0, size=(n, h, w, g * 9)).astype(np.float32)
    wt_d = rng.standard_normal((cout, cin, 3, 3)).astype(np.float32)
    b_d = rng.standard_normal((cout,)).astype(np.float32)

    out_jax = np.asarray(
        deform_conv2d_nhwc(
            jnp.asarray(x_d),
            jnp.asarray(off_d),
            jnp.asarray(msk_d),
            jnp.asarray(wt_d),
            jnp.asarray(b_d),
            stride=(1, 1),
            padding=(1, 1),
            dilation=(1, 1),
            deform_groups=g,
        )
    )
    out_pt = (
        tv_ops.deform_conv2d(
            torch.from_numpy(x_d).permute(0, 3, 1, 2),
            torch.from_numpy(off_d).permute(0, 3, 1, 2),
            torch.from_numpy(wt_d),
            torch.from_numpy(b_d),
            stride=(1, 1),
            padding=(1, 1),
            dilation=(1, 1),
            mask=torch.from_numpy(msk_d).permute(0, 3, 1, 2),
        )
        .permute(0, 2, 3, 1)
        .numpy()
    )
    assert np.allclose(out_jax, out_pt, atol=1e-4)


def test_tiny_ltx_transformer_scan_forward():
    """Verify full 2-layer LTX Transformer lax.scan forward with CA-AdaLN + Gated Attention."""
    cfg = LtxTransformerConfig(
        num_attention_heads=4,
        attention_head_dim=16,
        in_channels=8,
        out_channels=8,
        num_layers=2,
        cross_attention_dim=64,
        apply_gated_attention=True,
        cross_attention_adaln=True,
        use_prompt_adaln_single=True,
        ff_bias=False,
        use_keyframes_abs_pos_embedding=True,
    )
    d = cfg.inner_dim  # 64

    def _ql(ci, co, bias=True):
        out = {
            "weight": jnp.zeros((ci, co), dtype=jnp.int8),
            "weight_scale": jnp.ones((co,), dtype=jnp.float32),
        }
        if bias:
            out["bias"] = jnp.zeros((co,), dtype=jnp.float32)
        return out

    def _adaln(coeff):
        return {
            "t_lin1_w": jnp.zeros((256, d), dtype=jnp.float32),
            "t_lin1_b": jnp.zeros((d,), dtype=jnp.float32),
            "t_lin2_w": jnp.zeros((d, d), dtype=jnp.float32),
            "t_lin2_b": jnp.zeros((d,), dtype=jnp.float32),
            "lin_w": jnp.zeros((d, coeff * d), dtype=jnp.float32),
            "lin_b": jnp.zeros((coeff * d,), dtype=jnp.float32),
        }

    def _attn():
        return {
            "q_norm": jnp.ones((d,), dtype=jnp.float32),
            "k_norm": jnp.ones((d,), dtype=jnp.float32),
            "to_q": _ql(d, d),
            "to_k": _ql(d, d),
            "to_v": _ql(d, d),
            "to_out": _ql(d, d),
            "to_gate_logits": _ql(d, cfg.num_attention_heads),
        }

    blk = {
        "attn1": _attn(),
        "attn2": _attn(),
        "ff_in": _ql(d, 4 * d, bias=False),
        "ff_out": _ql(4 * d, d, bias=False),
        "scale_shift_table": jnp.zeros((9, d), dtype=jnp.float32),
        "prompt_scale_shift_table": jnp.zeros((2, d), dtype=jnp.float32),
    }
    params = {
        "patchify_w": jnp.zeros((8, d), dtype=jnp.float32),
        "patchify_b": jnp.zeros((d,), dtype=jnp.float32),
        "proj_out_w": jnp.zeros((d, 8), dtype=jnp.float32),
        "proj_out_b": jnp.zeros((8,), dtype=jnp.float32),
        "scale_shift_table": jnp.zeros((2, d), dtype=jnp.float32),
        "adaln_single": _adaln(9),
        "prompt_adaln_single": _adaln(2),
        "keyframes_abs_pos_embedding": jnp.zeros((1, d), dtype=jnp.float32),
        "blocks": jax.tree_util.tree_map(lambda x: jnp.stack([x, x], axis=0), blk),
    }

    tokens = jnp.ones((1, 16, 8), dtype=jnp.float32)
    pos = jnp.zeros((1, 3, 16, 2), dtype=jnp.float32)
    ts = jnp.ones((1, 16), dtype=jnp.float32)
    sigma = jnp.ones((1,), dtype=jnp.float32)
    ctx = jnp.ones((1, 8, d), dtype=jnp.float32)
    kf = jnp.zeros((1, 16, 1), dtype=jnp.float32)

    out = jax.jit(lambda: ltx_video_forward(tokens, pos, ts, sigma, ctx, kf, params, cfg, "w8a16"))()
    assert out.shape == (1, 16, 8)
    assert bool(jnp.all(jnp.isfinite(out)))
