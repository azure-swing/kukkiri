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
    quantize_activations_i8,
    quantized_linear,
    quantized_linear_prequant,
    rms_norm,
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


def test_ltx_transformer_compact_ts_and_qkv_fusion_parity():
    """Verify fused QKV/KV weights and compact 3-segment AdaLN match the unfused dense reference."""
    rng = np.random.default_rng(7)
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
            "weight": jnp.asarray(rng.integers(-60, 60, size=(ci, co), dtype=np.int8)),
            "weight_scale": jnp.asarray(rng.uniform(0.005, 0.02, size=(co,)).astype(np.float32)),
        }
        if bias:
            out["bias"] = jnp.asarray(rng.standard_normal((co,)).astype(np.float32) * 0.05)
        return out

    def _adaln(coeff):
        return {
            "t_lin1_w": jnp.asarray(rng.standard_normal((256, d)).astype(np.float32) * 0.05),
            "t_lin1_b": jnp.asarray(rng.standard_normal((d,)).astype(np.float32) * 0.05),
            "t_lin2_w": jnp.asarray(rng.standard_normal((d, d)).astype(np.float32) * 0.05),
            "t_lin2_b": jnp.asarray(rng.standard_normal((d,)).astype(np.float32) * 0.05),
            "lin_w": jnp.asarray(rng.standard_normal((d, coeff * d)).astype(np.float32) * 0.05),
            "lin_b": jnp.asarray(rng.standard_normal((coeff * d,)).astype(np.float32) * 0.05),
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

    blks_unfused = []
    blks_fused = []
    for _ in range(cfg.num_layers):
        a1 = _attn()
        a2 = _attn()
        ff_in = _ql(d, 4 * d, bias=False)
        ff_out = _ql(4 * d, d, bias=False)
        sst = jnp.asarray(rng.standard_normal((9, d)).astype(np.float32) * 0.05)
        psst = jnp.asarray(rng.standard_normal((2, d)).astype(np.float32) * 0.05)
        blks_unfused.append(
            {
                "attn1": a1,
                "attn2": a2,
                "ff_in": ff_in,
                "ff_out": ff_out,
                "scale_shift_table": sst,
                "prompt_scale_shift_table": psst,
            }
        )
        a1_f = {
            "q_norm": a1["q_norm"],
            "k_norm": a1["k_norm"],
            "to_out": a1["to_out"],
            "to_gate_logits": a1["to_gate_logits"],
            "to_qkv": {
                "weight": jnp.concatenate([a1["to_q"]["weight"], a1["to_k"]["weight"], a1["to_v"]["weight"]], axis=1),
                "weight_scale": jnp.concatenate(
                    [a1["to_q"]["weight_scale"], a1["to_k"]["weight_scale"], a1["to_v"]["weight_scale"]], axis=0
                ),
                "bias": jnp.concatenate([a1["to_q"]["bias"], a1["to_k"]["bias"], a1["to_v"]["bias"]], axis=0),
            },
        }
        a2_f = {
            "q_norm": a2["q_norm"],
            "k_norm": a2["k_norm"],
            "to_q": a2["to_q"],
            "to_out": a2["to_out"],
            "to_gate_logits": a2["to_gate_logits"],
            "to_kv": {
                "weight": jnp.concatenate([a2["to_k"]["weight"], a2["to_v"]["weight"]], axis=1),
                "weight_scale": jnp.concatenate([a2["to_k"]["weight_scale"], a2["to_v"]["weight_scale"]], axis=0),
                "bias": jnp.concatenate([a2["to_k"]["bias"], a2["to_v"]["bias"]], axis=0),
            },
        }
        blks_fused.append(
            {
                "attn1": a1_f,
                "attn2": a2_f,
                "ff_in": ff_in,
                "ff_out": ff_out,
                "scale_shift_table": sst,
                "prompt_scale_shift_table": psst,
            }
        )

    base = {
        "patchify_w": jnp.asarray(rng.standard_normal((8, d)).astype(np.float32) * 0.1),
        "patchify_b": jnp.zeros((d,), dtype=jnp.float32),
        "proj_out_w": jnp.asarray(rng.standard_normal((d, 8)).astype(np.float32) * 0.1),
        "proj_out_b": jnp.zeros((8,), dtype=jnp.float32),
        "scale_shift_table": jnp.asarray(rng.standard_normal((2, d)).astype(np.float32) * 0.05),
        "adaln_single": _adaln(9),
        "prompt_adaln_single": _adaln(2),
        "keyframes_abs_pos_embedding": jnp.asarray(rng.standard_normal((1, d)).astype(np.float32) * 0.05),
    }
    params_unfused = {**base, "blocks": jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *blks_unfused)}
    params_fused = {**base, "blocks": jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *blks_fused)}

    tokens = jnp.asarray(rng.standard_normal((1, 16, 8)).astype(np.float32))
    pos = jnp.zeros((1, 3, 16, 2), dtype=jnp.float32)
    sigma = jnp.asarray([0.725], dtype=jnp.float32)
    # 4 lead tokens (0.15*sigma), 4 target tokens (sigma), 8 ref tokens (0.0)
    ts_dense = jnp.asarray([[0.15 * 0.725] * 4 + [0.725] * 4 + [0.0] * 8], dtype=jnp.float32)
    ts_values_3 = jnp.asarray([[0.15 * 0.725, 0.725, 0.0]], dtype=jnp.float32)
    is_lead = (jnp.arange(16) < 4)[None, :, None]
    is_ref = (jnp.arange(16) >= 8)[None, :, None]
    ctx = jnp.asarray(rng.standard_normal((1, 6, d)).astype(np.float32))
    kf = (jnp.arange(16) < 2).astype(jnp.float32)[None, :, None]

    ref_out = ltx_video_forward(tokens, pos, ts_dense, sigma, ctx, kf, params_unfused, cfg, "w8a16")
    opt_out = ltx_video_forward(
        tokens, pos, ts_dense, sigma, ctx, kf, params_fused, cfg, "w8a16", ts_segments=(ts_values_3, is_lead, is_ref)
    )
    assert np.allclose(np.asarray(ref_out), np.asarray(opt_out), atol=1e-4, rtol=1e-4)

    # Run both denoising steps. Both target and reference padding must be
    # invisible even if a padded latent contains large nonzero values.
    from tpu.ltx_restorer import _denoise_core

    @jax.jit
    def run(ref, valid, strength, weights):
        return _denoise_core(
            ref, ref[:, :1], strength, jax.random.PRNGKey(42), ctx,
            weights, cfg, "w8a16", valid_tokens=valid,
        )

    from tpu.ltx_transformer import cache_prompt_kv

    cached = cache_prompt_kv(params_fused, ctx, (1.0, 0.725), cfg, "w8a16")
    assert "to_kv" not in cached["blocks"]["attn2"]
    assert cached["prompt_kv"][0].shape == (2, 2, 1, cfg.num_attention_heads, 6, cfg.attention_head_dim)
    assert not np.array_equal(cached["prompt_kv"][0][0], cached["prompt_kv"][0][1])
    ref = tokens[:, :8].reshape(1, 2, 2, 2, 8)
    padded = jnp.pad(ref, ((0, 0), (0, 3), (0, 0), (0, 0), (0, 0)), constant_values=500)
    for strength in (0.0, 0.85):
        expected = run(ref, 8, strength, params_fused)
        actual = run(padded, 8, strength, params_fused)[:, :2]
        np.testing.assert_allclose(run(ref, 8, strength, cached), expected, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_vae_temporal_tiling_exact_alignment():
    """Verify temporal tiling enforces 8k+1 encode lengths and exact 0-frame-shift decode alignment."""
    from tpu.ltx_vae import JaxLtxVae

    vae = object.__new__(JaxLtxVae)
    vae.cfg = LtxVaeConfig(latent_channels=4)
    vae.dtype = jnp.float32
    vae.params = {}

    seen_enc_lens: list[int] = []

    def _mock_enc(v, _p):
        f_in = int(v.shape[1])
        assert (f_in - 1) % 8 == 0, f"Causal VAE tile must be 8k+1, got {f_in}"
        seen_enc_lens.append(f_in)
        f_lat = (f_in - 1) // 8 + 1
        # Map frame 0 -> latent 0, and frames [8k-7..8k] -> mean at latent k
        outs = [v[:, 0:1, :1, :1, :1]]
        for k in range(1, f_lat):
            outs.append(jnp.mean(v[:, 8 * k - 7 : 8 * k + 1, :1, :1, :1], axis=1, keepdims=True))
        z = jnp.concatenate(outs, axis=1)
        return jnp.broadcast_to(z, (v.shape[0], f_lat, v.shape[2] // 32, v.shape[3] // 32, 4))

    def _mock_dec(z, _p):
        # Inverse ramp: each latent value encodes its frame timestamp; interpolate linearly across 8 frames
        f_lat = int(z.shape[1])
        f_out = (f_lat - 1) * 8 + 1
        # Place z[:, 0] at pixel 0, and z[:, k] at pixel 8*k, linearly interpolating in between
        vals = [z[:, 0:1, :1, :1, :1]]
        for k in range(1, f_lat):
            prev_v = z[:, k - 1 : k, :1, :1, :1]
            cur_v = z[:, k : k + 1, :1, :1, :1]
            for s in range(1, 9):
                vals.append(prev_v + (cur_v - prev_v) * (s / 8.0))
        vid = jnp.concatenate(vals, axis=1)
        assert vid.shape[1] == f_out
        return jnp.broadcast_to(vid, (z.shape[0], f_out, z.shape[2] * 32, z.shape[3] * 32, 3))

    vae._encode_jit = _mock_enc
    vae._decode_jit = _mock_dec

    # 97-frame clip with tile_frames=40 -> f_lat=13, tile_lat=5
    f_total = 97
    t_vals = jnp.arange(f_total, dtype=jnp.float32)[None, :, None, None, None]
    vid_in = jnp.broadcast_to(t_vals, (1, f_total, 32, 32, 3))

    z_full = _mock_enc(vid_in, {})
    z_tiled = vae._tiled_encode_temporal(vid_in, tile_frames=40, overlap_frames=16)
    assert all((n - 1) % 8 == 0 for n in seen_enc_lens)
    assert np.allclose(np.asarray(z_full), np.asarray(z_tiled), atol=1e-5)

    # Decode exact linear timestamp latents [0, 8, 16, ..., 96] -> must reconstruct [0, 1, ..., 96] exactly!
    lat_ts = (jnp.arange(13, dtype=jnp.float32) * 8.0)[None, :, None, None, None]
    z_in = jnp.broadcast_to(lat_ts, (1, 13, 1, 1, 4))
    vid_tiled = vae._tiled_decode_temporal(z_in, tile_latents=6, overlap_latents=2)
    expected = np.arange(97, dtype=np.float32)
    actual = np.asarray(vid_tiled[0, :, 0, 0, 0])
    assert np.allclose(actual, expected, atol=1e-4)


def test_onnx_reshape_allowzero_and_extended_ops():
    """Verify ONNX->JAX compiler handles Reshape(0), reverse Slice, and extended logical/scatter ops."""
    from tpu.detector_jax import _eval_onnx_node

    x = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
    # allowzero=0 (ONNX default): 0 copies dimension from input
    [r] = _eval_onnx_node("Reshape", [x, np.array([0, -1], dtype=np.int64)], {}, jnp.float32)
    assert r.shape == (2, 12)

    # Reverse slice with negative step
    arr = jnp.arange(6, dtype=jnp.float32)
    [rev] = _eval_onnx_node(
        "Slice",
        [arr, np.array([5]), np.array([-999999]), np.array([0]), np.array([-1])],
        {},
        jnp.float32,
    )
    assert np.allclose(np.asarray(rev), np.array([5, 4, 3, 2, 1, 0], dtype=np.float32))

    # Logical / comparison / scatter ops
    [le] = _eval_onnx_node("LessOrEqual", [jnp.array([1.0, 2.0, 3.0]), jnp.array([2.0])], {}, jnp.float32)
    assert np.array_equal(np.asarray(le), np.array([True, True, False]))

    data = jnp.zeros((4,), dtype=jnp.float32)
    [sc] = _eval_onnx_node(
        "ScatterND",
        [data, np.array([[1], [3]], dtype=np.int64), jnp.array([5.0, 7.0], dtype=jnp.float32)],
        {},
        jnp.float32,
    )
    assert np.allclose(np.asarray(sc), np.array([0.0, 5.0, 0.0, 7.0], dtype=np.float32))


def test_quantized_linear_prequant_and_small_row_fallback():
    rng = np.random.default_rng(11)
    w_i8 = jnp.asarray(rng.integers(-100, 100, size=(32, 24), dtype=np.int8))
    w_sc = jnp.asarray(rng.uniform(0.01, 0.05, size=(24,)).astype(np.float32))
    bias = jnp.asarray(rng.standard_normal((24,)).astype(np.float32))

    # rows > 16: prequant path matches quantized_linear(mode="w8a8") identically
    x_big = jnp.asarray(rng.standard_normal((1, 20, 32)).astype(np.float32))
    q_x, act_sc = quantize_activations_i8(x_big)
    y_pre = quantized_linear_prequant(q_x, act_sc, w_i8, w_sc, bias, out_dtype=x_big.dtype)
    y_w8a8 = quantized_linear(x_big, w_i8, w_sc, bias, mode="w8a8")
    assert np.allclose(np.asarray(y_pre), np.asarray(y_w8a8), atol=1e-6)

    # rows <= 16: w8a8 automatically falls back to exact w8a16 path
    x_small = jnp.asarray(rng.standard_normal((1, 8, 32)).astype(np.float32))
    y_s_w8a8 = quantized_linear(x_small, w_i8, w_sc, bias, mode="w8a8")
    y_s_w8a16 = quantized_linear(x_small, w_i8, w_sc, bias, mode="w8a16")
    assert np.allclose(np.asarray(y_s_w8a8), np.asarray(y_s_w8a16), atol=1e-6)


def test_vae_stacked_res_x_scan_parity():
    """Verify lax.scan-stacked res_x stage matches unrolled ResBlock execution."""
    from tpu.ltx_vae import _pack_res_x_stage

    rng = np.random.default_rng(19)
    cfg = LtxVaeConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        patch_size=1,
        encoder_blocks=(("res_x", {"num_layers": 3}),),
        decoder_blocks=(("res_x", {"num_layers": 3}),),
    )

    def _mk_res():
        return {
            "conv1_w": jnp.asarray(rng.standard_normal((3, 3, 3, 4, 4)).astype(np.float32) * 0.05),
            "conv1_b": jnp.asarray(rng.standard_normal((4,)).astype(np.float32) * 0.05),
            "conv2_w": jnp.asarray(rng.standard_normal((3, 3, 3, 4, 4)).astype(np.float32) * 0.05),
            "conv2_b": jnp.asarray(rng.standard_normal((4,)).astype(np.float32) * 0.05),
        }

    res_list = [_mk_res() for _ in range(3)]
    stats = {"mean": jnp.zeros((4,), dtype=jnp.float32), "std": jnp.ones((4,), dtype=jnp.float32)}
    base_enc = {
        "conv_in_w": jnp.asarray(rng.standard_normal((3, 3, 3, 3, 4)).astype(np.float32) * 0.1),
        "conv_in_b": jnp.zeros((4,), dtype=jnp.float32),
        "conv_out_w": jnp.asarray(rng.standard_normal((3, 3, 3, 4, 4)).astype(np.float32) * 0.1),
        "conv_out_b": jnp.zeros((4,), dtype=jnp.float32),
    }
    p_unrolled = {"stats": stats, "encoder": {**base_enc, "blocks": [{"type": "res_x", "res_blocks": res_list}]}}
    p_stacked = {"stats": stats, "encoder": {**base_enc, "blocks": [_pack_res_x_stage(res_list)]}}
    assert "res_blocks_stacked" in p_stacked["encoder"]["blocks"][0]

    vid = jnp.asarray(rng.standard_normal((1, 5, 4, 4, 3)).astype(np.float32))
    z_unrolled = vae_encode_ndhwc(vid, p_unrolled, cfg)
    z_stacked = vae_encode_ndhwc(vid, p_stacked, cfg)
    assert np.allclose(np.asarray(z_unrolled), np.asarray(z_stacked), atol=1e-5)


def test_batched_lora_merge_matches_reference(tmp_path):
    """Verify shape-grouped jax.vmap LoRA merge matches exact per-layer FP32 reference."""
    import json
    from tpu.weights import merge_lora_into_state_numpy

    rng = np.random.default_rng(23)
    state: dict[str, tuple[np.ndarray, str]] = {}
    lora_tensors: dict[str, np.ndarray] = {}
    expected: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    extra = 0.75

    # 3 INT8 layers of identical shape (16, 12) + 2 FP32 layers of shape (8, 12)
    for i in range(3):
        w = rng.integers(-80, 80, size=(16, 12), dtype=np.int8)
        sc = rng.uniform(0.01, 0.05, size=(16,)).astype(np.float32)
        la = rng.standard_normal((4, 12)).astype(np.float32) * 0.1
        lb = rng.standard_normal((16, 4)).astype(np.float32) * 0.1
        state[f"blk.{i}.weight"] = (w.copy(), "I8")
        state[f"blk.{i}.weight_scale"] = (sc.copy(), "F32")
        lora_tensors[f"diffusion_model.blk.{i}.lora_A.weight"] = la
        lora_tensors[f"diffusion_model.blk.{i}.lora_B.weight"] = lb

        full = w.astype(np.float32) * sc[:, None] + (lb @ la) * extra
        exp_sc = np.maximum(np.max(np.abs(full), axis=1), 1e-12) / 127.0
        exp_w = np.clip(np.round(full / exp_sc[:, None]), -127.0, 127.0).astype(np.int8)
        expected[f"blk.{i}"] = (exp_w, exp_sc)

    for i in range(2):
        w = rng.standard_normal((8, 12)).astype(np.float32)
        la = rng.standard_normal((4, 12)).astype(np.float32) * 0.1
        lb = rng.standard_normal((8, 4)).astype(np.float32) * 0.1
        state[f"fp.{i}.weight"] = (w.copy(), "F32")
        lora_tensors[f"diffusion_model.fp.{i}.lora_A.weight"] = la
        lora_tensors[f"diffusion_model.fp.{i}.lora_B.weight"] = lb
        expected[f"fp.{i}"] = (w + (lb @ la) * extra, None)

    # Write minimal safetensors adapter file
    header = {}
    body = bytearray()
    for k, arr in lora_tensors.items():
        raw = arr.tobytes()
        start = len(body)
        body.extend(raw)
        header[k] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [start, len(body)]}
    h_bytes = json.dumps(header).encode("utf-8")
    adapter_path = tmp_path / "lora.safetensors"
    with open(adapter_path, "wb") as f:
        f.write(len(h_bytes).to_bytes(8, "little"))
        f.write(h_bytes)
        f.write(body)

    merged_count = merge_lora_into_state_numpy(state, adapter_path, extra)
    assert merged_count == 5
    for i in range(3):
        exp_w, exp_sc = expected[f"blk.{i}"]
        got_w, dt_w = state[f"blk.{i}.weight"]
        got_sc, dt_sc = state[f"blk.{i}.weight_scale"]
        assert dt_w == "I8" and dt_sc == "F32"
        assert np.allclose(got_sc, exp_sc, atol=1e-6)
        assert np.max(np.abs(got_w.astype(np.int32) - exp_w.astype(np.int32))) <= 1
    for i in range(2):
        exp_w, _ = expected[f"fp.{i}"]
        got_w, dt_w = state[f"fp.{i}.weight"]
        assert dt_w == "F32"
        assert np.allclose(got_w, exp_w, atol=1e-5)


def test_consume_stream_async_ltx_overlap_and_lead_order():
    """Verify _consume_stream_tpu enqueues clip[k+1] encode BEFORE finishing clip[k] decode while preserving lead."""
    from kukkiri.geometry import CLIP, SEAM, seam_weights
    from tpu.pipeline import Track, _JobSource, _consume_stream_tpu

    n_frames = CLIP + (CLIP - SEAM)
    raw_frames = [np.full((64, 64, 3), i % 200, dtype=np.uint8) for i in range(n_frames)]

    class _FakeFrames:
        hw = (64, 64)

        def __getitem__(self, idx):
            return raw_frames[idx]

        def release(self, idx):
            pass

    tr = Track(track_id=1)
    for fi in range(n_frames):
        tr.boxes[fi] = (8, 8, 56, 56)

    sp0 = list(range(0, CLIP))
    sp1 = list(range(CLIP - SEAM, n_frames))
    src = _JobSource(n_frames)
    src.put((sp0[-1], tr, sp0, seam_weights(sp0, False, True, SEAM)))
    src.put((sp1[-1], tr, sp1, seam_weights(sp1, True, False, SEAM)))
    src.close(n_frames)

    events: list[str] = []
    seen_leads: list[bool] = []

    class _AsyncFakeLtx:
        canvas = 64

        def __init__(self):
            self._id = 0

        def encode_canvas_async(self, crops):
            cid = self._id
            self._id += 1
            events.append(f"enc:{cid}")
            return (cid, crops.copy())

        def denoise_decode_async(self, enc, lead=None):
            cid, crops = enc
            events.append(f"den:{cid}")
            seen_leads.append(lead is not None)
            # Mark clip 0 output distinctly (value 222) so clip 1's lead proves keep_lead ran first.
            val = 222 if cid == 0 else 111
            return (cid, np.full_like(crops, val))

        def finish_restore_async(self, pending):
            cid, out = pending
            events.append(f"fin:{cid}")
            return out

    written: dict[int, np.ndarray] = {}
    touched = _consume_stream_tpu(
        src,
        _FakeFrames(),
        vsr=None,
        ltx=_AsyncFakeLtx(),
        sink=lambda fi, f: written.__setitem__(fi, f.copy()),
        ltx_min_size=0.0,
        vsr_batch=4,
        max_ahead=n_frames + 16,
        tpu_lock=None,
    )
    assert len(written) == n_frames
    assert len(touched) == n_frames
    assert seen_leads == [False, True]
    # Clip 1's encode MUST be enqueued BEFORE clip 0's finish_restore_async blocks!
    assert events == ["enc:0", "den:0", "enc:1", "fin:0", "den:1", "fin:1"]


def test_vae_compress_w8a8_downsample_upsample_parity():
    """Verify W8A8 space-to-depth downsample and depth-to-space upsample match BF16/FP32."""
    from tpu.ltx_vae import (
        _depth_to_space_upsample,
        _quantize_conv3d_weight_i8,
        _space_to_depth_downsample,
    )

    rng = np.random.default_rng(121)
    cfg = LtxVaeConfig(spatial_padding_mode="zeros")

    # Downsample compress_space_res: (1, 5, 8, 8, 16) -> conv 16->8 -> s2d (1, 5, 4, 4, 32)
    x_down = jnp.asarray(rng.standard_normal((1, 5, 8, 8, 16)).astype(np.float32))
    w_down = jnp.asarray((rng.standard_normal((3, 3, 3, 16, 8)) * 0.05).astype(np.float32))
    b_down = jnp.asarray((rng.standard_normal((8,)) * 0.01).astype(np.float32))
    wd_i8, wd_sc = _quantize_conv3d_weight_i8(w_down)

    ref_d = _space_to_depth_downsample(x_down, {"conv_w": w_down, "conv_b": b_down}, (1, 2, 2), 2, cfg)
    got_d = _space_to_depth_downsample(
        x_down, {"conv_w_i8": wd_i8, "conv_w_sc": wd_sc, "conv_b": b_down}, (1, 2, 2), 2, cfg
    )
    assert got_d.shape == ref_d.shape
    assert float(np.abs(np.asarray(got_d) - np.asarray(ref_d)).mean()) < 0.01

    # Upsample compress_space: (1, 5, 4, 4, 16) -> conv 16->32 -> d2s (1, 5, 8, 8, 8)
    x_up = jnp.asarray(rng.standard_normal((1, 5, 4, 4, 16)).astype(np.float32))
    w_up = jnp.asarray((rng.standard_normal((3, 3, 3, 16, 32)) * 0.05).astype(np.float32))
    b_up = jnp.asarray((rng.standard_normal((32,)) * 0.01).astype(np.float32))
    wu_i8, wu_sc = _quantize_conv3d_weight_i8(w_up)

    ref_u = _depth_to_space_upsample(x_up, {"conv_w": w_up, "conv_b": b_up}, (1, 2, 2), False, 2, cfg, causal=False)
    got_u = _depth_to_space_upsample(
        x_up, {"conv_w_i8": wu_i8, "conv_w_sc": wu_sc, "conv_b": b_up}, (1, 2, 2), False, 2, cfg, causal=False
    )
    assert got_u.shape == ref_u.shape
    assert float(np.abs(np.asarray(got_u) - np.asarray(ref_u)).mean()) < 0.01


def test_vae_u8_patchify_unpatchify_bit_exact():
    """Verify uint8-first patchify and uint8-before-unpatchify match FP32 path bit-for-bit."""
    from tpu.ltx_vae import _to_bgr_u8

    rng = np.random.default_rng(122)
    u8 = jnp.asarray(rng.integers(0, 256, (1, 5, 16, 16, 3), dtype=np.uint8))

    # Encoder path: uint8 patchify -> float scale vs float scale -> patchify
    ref_enc = _patchify_ndhwc((u8[..., ::-1].astype(jnp.float32) * (1.0 / 127.5) - 1.0).astype(jnp.bfloat16), 4)
    got_enc = (_patchify_ndhwc(u8[..., ::-1], 4).astype(jnp.float32) * (1.0 / 127.5) - 1.0).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(got_enc), np.asarray(ref_enc))

    # Decoder path: quantize to uint8 before unpatchify vs unpatchify then _to_bgr_u8
    x_patched = jnp.asarray((rng.standard_normal((1, 5, 4, 4, 48)) * 0.8).astype(np.float32), jnp.bfloat16)
    vid_ref = _unpatchify_ndhwc(x_patched, 4).astype(jnp.float32)
    u8_ref = _to_bgr_u8(vid_ref).reshape(1, 5, 16, 16 * 3)

    xf = x_patched.astype(jnp.float32)
    u8_p = jnp.clip((xf + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(jnp.uint8)
    b, f, h, w, ch = u8_p.shape
    c = ch // 16
    u8_got = jnp.transpose(u8_p.reshape(b, f, h, w, c, 4, 4)[..., ::-1, :, :], (0, 1, 2, 6, 3, 5, 4)).reshape(
        b, f, h * 4, w * 4 * c
    )
    np.testing.assert_array_equal(np.asarray(u8_got), np.asarray(u8_ref))


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("pad_mode", ["zeros", "reflect"])
def test_conv3d_via_2d_concat_t_matches_5d_exact(monkeypatch, causal, pad_mode):
    """Verify 4D NHWC concat-T 3D-to-2D conv matches 5D NDHWC conv3d for both FP32 and INT8."""
    from tpu.ltx_vae import _quantize_conv3d_weight_i8
    from tpu.ops import causal_conv3d_ndhwc, causal_conv3d_w8a8_ndhwc

    rng = np.random.default_rng(124)
    x = jnp.asarray(rng.standard_normal((2, 16, 5, 6, 8)).astype(np.float32))
    w = jnp.asarray((rng.standard_normal((3, 3, 3, 8, 12)) * 0.1).astype(np.float32))
    b = jnp.asarray((rng.standard_normal((12,)) * 0.01).astype(np.float32))
    wi8, wsc = _quantize_conv3d_weight_i8(w)

    monkeypatch.setenv("KUKKIRI_VAE_CONV2D_T", "0")
    ref_f = causal_conv3d_ndhwc(x, w, b, causal=causal, spatial_padding_mode=pad_mode)
    ref_i = causal_conv3d_w8a8_ndhwc(x, wi8, wsc, b, causal=causal, spatial_padding_mode=pad_mode)

    monkeypatch.delenv("KUKKIRI_VAE_CONV2D_T", raising=False)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    got_f = causal_conv3d_ndhwc(x, w, b, causal=causal, spatial_padding_mode=pad_mode)
    got_i = causal_conv3d_w8a8_ndhwc(x, wi8, wsc, b, causal=causal, spatial_padding_mode=pad_mode)

    np.testing.assert_allclose(np.asarray(got_f), np.asarray(ref_f), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_i), np.asarray(ref_i), atol=1e-5, rtol=1e-5)
