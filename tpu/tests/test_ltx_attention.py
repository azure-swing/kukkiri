"""Numerical and allocation checks for the LTX streaming attention kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu.ltx_attention import _flash_segment_ids, ltx_attention
from tpu.ltx_restorer import JaxLtxRestorer
from tpu.ltx_transformer import LtxTransformerConfig, _feed_forward, apply_rope


@pytest.mark.parametrize("backend", ["jax", "pallas"])
@pytest.mark.parametrize("tq,tk,valid", [(666, 666, 183), (2050, 2050, 7), (313, 1024, None), (55, 131, None)])
def test_streaming_attention_matches_dense(backend, tq, tk, valid):
    """Exercise both sides of a split, empty interior tiles and unaligned text tails."""
    rng = np.random.default_rng(11)
    q, k, v = [jnp.asarray(rng.standard_normal((1, n, 2, 128)), jnp.bfloat16) for n in (tq, tk, tk)]
    rows = np.arange(tq) if valid is None else np.flatnonzero(np.arange(tq) % (tk // 2) < valid)
    cols = np.arange(tk) if valid is None else rows
    if valid is not None:
        pad = np.arange(tk) % (tk // 2) >= valid
        # Invalid keys would dominate softmax if either half were unmasked.
        k = k.at[:, pad].set(500)
        v = v.at[:, pad].set(500)
    q32, k32, v32 = [x.astype(jnp.float32) for x in (q[:, rows], k[:, cols], v[:, cols])]
    scores = jnp.einsum("bthd,bshd->bhts", q32, k32) / np.sqrt(128.0)
    ref = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(scores, -1), v32)

    @jax.jit
    def run(q, k, v, count):
        return ltx_attention(q, k, v, valid_tokens=count, backend=backend, interpret=backend == "pallas")

    out = run(q, k, v, valid)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(out[:, rows].astype(jnp.float32), ref, atol=0.008, rtol=0.01)
    if valid is not None:
        # All queries may attend to the other half, even across a wholly skipped KV tile.
        np.testing.assert_array_equal(run(q, k, v, 0), 0)


@pytest.mark.parametrize("backend", ["jax", "pallas"])
def test_online_rescaling_large_logits(backend):
    q = jnp.ones((1, 9, 1, 128), jnp.float32)
    k = jnp.full((1, 1024, 1, 128), -100.0).at[:, 512:].set(100.0)
    v = jnp.full_like(k, 10.0).at[:, 512:].set(-3.0)
    y = ltx_attention(q, k, v, backend=backend, interpret=backend == "pallas")
    np.testing.assert_allclose(y, -3.0, atol=1e-5)


@pytest.mark.parametrize("length", [6656, 53040])
def test_release_attention_lowering_has_no_dense_scores(length):
    """Check storage shapes for 97-frame 512px and padded 1080p inputs without allocating them."""
    q = jax.ShapeDtypeStruct((1, length, 32, 128), jnp.bfloat16)
    count = jax.ShapeDtypeStruct((), jnp.int32)
    run = jax.jit(lambda q, k, v, n: ltx_attention(q, k, v, valid_tokens=n, backend="jax"))
    hlo = run.lower(q, q, q, count).as_text()
    assert f"{length}x{length}x" not in hlo
    assert "256x512xf32" in hlo


@pytest.mark.parametrize("rope_type", ["split", "interleaved"])
def test_broadcast_rope_matches_explicit_mirroring(rope_type):
    rng = np.random.default_rng(49)
    x = jnp.asarray(rng.standard_normal((2, 34, 64)), jnp.float32)
    shape = (2, 17, 4, 8) if rope_type == "split" else (2, 17, 64)
    pe = [jnp.asarray(rng.standard_normal(shape), jnp.float32) for _ in range(2)]
    mirrored = [jnp.concatenate([p, p], axis=1) for p in pe]
    np.testing.assert_array_equal(apply_rope(x, *pe, rope_type, 4), apply_rope(x, *mirrored, rope_type, 4))


@pytest.mark.parametrize("mode", ["w8a16", "w8a8"])
def test_chunked_ffn_matches_full_projection(mode):
    rng = np.random.default_rng(50)
    x = jnp.asarray(rng.standard_normal((2, 547, 16)), jnp.float32)

    def weight(ci, co):
        return {
            "weight": jnp.asarray(rng.integers(-80, 80, (ci, co), dtype=np.int8)),
            "weight_scale": jnp.full((co,), 0.01, jnp.float32),
        }

    bp = {"ff_in": weight(16, 64), "ff_out": weight(64, 16)}
    full = _feed_forward(x, bp, mode)
    chunked = _feed_forward(x, bp, mode, max_tokens=512)
    np.testing.assert_allclose(chunked, full, atol=1e-5, rtol=1e-5)


def test_only_auto_retries_pallas_lowering_errors(monkeypatch):
    model = object.__new__(JaxLtxRestorer)
    model.cfg = LtxTransformerConfig(attention_backend="pallas")
    model._rng_key = model.context = model.tr_params = None

    def failed(*args, **kwargs):
        raise ValueError("Cannot lower pallas_call on platform tpu")

    model._denoise_jit = failed
    model._auto_attention = False
    with pytest.raises(ValueError, match="pallas_call"):
        model._denoise(None, None, None, 1)

    def switch(backend):
        model._denoise_jit = lambda *args, **kwargs: (backend, kwargs["valid_tokens"])

    model._auto_attention = True
    monkeypatch.setattr(model, "_set_attention_backend", switch)
    assert model._denoise(None, None, None, 1) == ("jax", 1)

    def unrelated(*args, **kwargs):
        raise RuntimeError("bad weights")

    model._denoise_jit = unrelated
    with pytest.raises(RuntimeError, match="bad weights"):
        model._denoise(None, None, None, 1)


def test_auto_attention_tpu_fallback_chain_flash_pallas_jax(monkeypatch):
    model = object.__new__(JaxLtxRestorer)
    model.cfg = LtxTransformerConfig(attention_backend="flash")
    model._rng_key = model.context = model.tr_params = None
    model._auto_attention = True
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")

    tried = []

    def fail_flash(*args, **kwargs):
        tried.append(model.cfg.attention_backend)
        raise ModuleNotFoundError("No module named 'jax.experimental.pallas.ops.tpu.flash_attention'")

    def switch(backend):
        model.cfg = LtxTransformerConfig(attention_backend=backend)
        if backend == "pallas":
            def fail_pallas(*args, **kwargs):
                tried.append("pallas")
                raise ValueError("Cannot lower pallas_call on platform tpu")
            model._denoise_jit = fail_pallas
        else:
            model._denoise_jit = lambda *args, **kwargs: (backend, kwargs["valid_tokens"])

    model._denoise_jit = fail_flash
    monkeypatch.setattr(model, "_set_attention_backend", switch)
    assert model._denoise(None, None, None, 5) == ("jax", 5)
    assert tried == ["flash", "pallas"]


def test_restorer_validates_flash_backend_requires_tpu(tmp_path):
    with pytest.raises(ValueError, match="--attention flash requires a TPU"):
        JaxLtxRestorer(tmp_path, attention_backend="flash")
    with pytest.raises(ValueError, match="Unknown LTX attention backend"):
        JaxLtxRestorer(tmp_path, attention_backend="bogus")


@pytest.mark.parametrize("tq,tk,valid", [(666, 666, 183), (2050, 2050, 7), (313, 1024, None), (55, 131, None)])
def test_flash_segment_ids_and_dense_parity(monkeypatch, tq, tk, valid):
    """Verify official TPU flash_attention wrapper pads to 128 and matches dense attention via SegmentIds."""
    import sys
    import types
    from dataclasses import dataclass

    @dataclass
    class _FakeBlockSizes:
        block_q: int
        block_k_major: int
        block_k: int
        block_b: int

    @dataclass
    class _FakeSegmentIds:
        q: jax.Array
        kv: jax.Array

    def _fake_flash_attention(q, k, v, *, segment_ids=None, causal=False, sm_scale=1.0, block_sizes=None):
        assert q.shape[2] % 128 == 0 and k.shape[2] % 128 == 0
        assert not causal and block_sizes is not None
        scores = jnp.einsum("bhtd,bhsd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) * sm_scale
        if segment_ids is not None:
            mask = segment_ids.q[:, None, :, None] == segment_ids.kv[:, None, None, :]
            scores = jnp.where(mask, scores, -1e9)
        probs = jax.nn.softmax(scores, axis=-1)
        return jnp.einsum("bhts,bhsd->bhtd", probs, v.astype(jnp.float32)).astype(q.dtype)

    fake_mod = types.SimpleNamespace(
        BlockSizes=_FakeBlockSizes,
        SegmentIds=_FakeSegmentIds,
        flash_attention=_fake_flash_attention,
    )
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.ops.tpu.flash_attention", fake_mod)

    rng = np.random.default_rng(23)
    q, k, v = [jnp.asarray(rng.standard_normal((1, n, 2, 128)), jnp.bfloat16) for n in (tq, tk, tk)]
    rows = np.arange(tq) if valid is None else np.flatnonzero(np.arange(tq) % (tk // 2) < valid)
    cols = np.arange(tk) if valid is None else rows
    if valid is not None:
        pad = np.arange(tk) % (tk // 2) >= valid
        k = k.at[:, pad].set(500)
        v = v.at[:, pad].set(500)
    q32, k32, v32 = [x.astype(jnp.float32) for x in (q[:, rows], k[:, cols], v[:, cols])]
    ref = jnp.einsum("bhts,bshd->bthd", jax.nn.softmax(jnp.einsum("bthd,bshd->bhts", q32, k32) / np.sqrt(128.0), -1), v32)

    out = ltx_attention(q, k, v, valid_tokens=valid, backend="flash")
    assert out.shape == q.shape and out.dtype == q.dtype
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(out[:, rows].astype(jnp.float32), ref, atol=0.008, rtol=0.01)


@pytest.mark.parametrize("tq,tk,valid", [(6656, 6656, 3328), (6656, 6656, 2048), (6656, 1024, None)])
def test_flash_v6e_1024_tile_padding_and_parity(monkeypatch, tq, tk, valid):
    """Verify TPU v6e selects 1024x1024 tiles and pads sequences to 1024 multiples with exact parity."""
    import sys
    import types
    from dataclasses import dataclass

    @dataclass
    class _FakeBlockSizes:
        block_q: int
        block_k_major: int
        block_k: int
        block_b: int

    @dataclass
    class _FakeSegmentIds:
        q: jax.Array
        kv: jax.Array

    seen = {}

    def _fake_flash_attention(q, k, v, *, segment_ids=None, causal=False, sm_scale=1.0, block_sizes=None):
        seen["q_len"] = q.shape[2]
        seen["k_len"] = k.shape[2]
        seen["block_sizes"] = block_sizes
        if valid is not None:
            assert q.shape[2] % 1024 == 0 and k.shape[2] % 1024 == 0
            assert block_sizes.block_q == 1024 and block_sizes.block_k == 1024
        else:
            # Cross-attention 6656x1024 keeps zero-pad (512, 1024, 512) on v6e.
            assert q.shape[2] == 6656 and k.shape[2] == 1024
            assert block_sizes.block_q == 512 and block_sizes.block_k_major == 1024 and block_sizes.block_k == 512
        return jnp.zeros_like(q)

    fake_mod = types.SimpleNamespace(
        BlockSizes=_FakeBlockSizes,
        SegmentIds=_FakeSegmentIds,
        flash_attention=_fake_flash_attention,
    )
    fake_dev = types.SimpleNamespace(device_kind="TPU v6 lite")
    monkeypatch.setattr(jax, "devices", lambda: [fake_dev])
    monkeypatch.setitem(sys.modules, "jax.experimental.pallas.ops.tpu.flash_attention", fake_mod)

    q = jnp.zeros((1, tq, 2, 128), jnp.bfloat16)
    k = jnp.zeros((1, tk, 2, 128), jnp.bfloat16)
    v = jnp.zeros((1, tk, 2, 128), jnp.bfloat16)
    out = ltx_attention(q, k, v, valid_tokens=valid, backend="flash")
    assert out.shape == q.shape
    assert seen["q_len"] == (7168 if valid is not None else 6656)
    assert seen["k_len"] == (7168 if valid is not None else 1024)
    if valid is not None:
        np.testing.assert_array_equal(ltx_attention(q, k, v, valid_tokens=0, backend="flash"), 0)
    else:
        tq_pad = tq + (-tq) % 128
        tk_pad = tk + (-tk) % 128
        seg = _flash_segment_ids(1, tq_pad, tk_pad, tk, jnp.int32(tk), 0)
        assert (seg is None) == (tk_pad == tk)


def test_causal_conv3d_w8a8_matches_fp32():
    """Verify native INT8 3D causal/noncausal conv closely matches BF16/FP32 conv3d."""
    from tpu.ltx_vae import _quantize_conv3d_weight_i8
    from tpu.ops import causal_conv3d_ndhwc, causal_conv3d_w8a8_ndhwc

    rng = np.random.default_rng(77)
    x = jnp.asarray(rng.standard_normal((1, 5, 8, 8, 16)).astype(np.float32))
    w = jnp.asarray((rng.standard_normal((3, 3, 3, 16, 16)) * 0.05).astype(np.float32))
    b = jnp.asarray((rng.standard_normal((16,)) * 0.01).astype(np.float32))
    wi8, wsc = _quantize_conv3d_weight_i8(w)
    for causal in (True, False):
        ref = causal_conv3d_ndhwc(x, w, b, causal=causal, spatial_padding_mode="zeros")
        got = causal_conv3d_w8a8_ndhwc(x, wi8, wsc, b, causal=causal, spatial_padding_mode="zeros")
        assert got.shape == ref.shape and got.dtype == ref.dtype
        diff = np.abs(np.asarray(got) - np.asarray(ref))
        assert float(diff.mean()) < 0.01
        assert float(diff.max()) < 0.05


def test_rope_bhtd_mirrored_matches_apply_rope():
    """Verify hoisted pre-mirrored 2x64 BHTD RoPE matches apply_rope exactly."""
    from tpu.ltx_transformer import _apply_rope_bhtd, _prepare_rope_bhtd

    rng = np.random.default_rng(88)
    b, l, h, hd = 1, 16, 4, 128
    x = jnp.asarray(rng.standard_normal((b, 2 * l, h * hd)).astype(np.float32))
    cos = jnp.asarray(rng.standard_normal((b, l, h, hd // 2)).astype(np.float32))
    sin = jnp.asarray(rng.standard_normal((b, l, h, hd // 2)).astype(np.float32))
    ref = apply_rope(x, cos, sin, "split", h)
    rope_bhtd = _prepare_rope_bhtd((cos, sin), 2 * l, jnp.float32, "split", hd, use_bf16=False)
    assert rope_bhtd is not None and rope_bhtd[0].shape == (b, h, 2 * l, hd // 2)
    xh = jnp.swapaxes(x.reshape(b, 2 * l, h, hd), 1, 2)
    got_h = _apply_rope_bhtd(xh, rope_bhtd[0], rope_bhtd[1], hd // 2)
    got = jnp.swapaxes(got_h, 1, 2).reshape(b, 2 * l, h * hd)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-5, rtol=1e-5)


def test_pallas_qkv_norm_rope_pad_and_q_norm_match_reference():
    """Verify Pallas fused QKV+Norm+RoPE+Pad and Cross-Q Norm+Transpose match reference via interpret=True."""
    from tpu.ltx_attention import pallas_q_norm_bhtd, pallas_qkv_norm_rope_pad
    from tpu.ltx_transformer import _prepare_rope_cs_bthd
    from tpu.ops import rms_norm

    rng = np.random.default_rng(91)
    b, t, t_pad, h, d = 1, 256, 384, 8, 128
    qkv = jnp.asarray(rng.standard_normal((b, t, 3 * h * d)).astype(np.float32), jnp.bfloat16)
    q_nw = jnp.asarray(rng.standard_normal((h * d,)).astype(np.float32), jnp.bfloat16)
    k_nw = jnp.asarray(rng.standard_normal((h * d,)).astype(np.float32), jnp.bfloat16)
    cos = jnp.asarray(rng.standard_normal((b, t // 2, h, d // 2)).astype(np.float32))
    sin = jnp.asarray(rng.standard_normal((b, t // 2, h, d // 2)).astype(np.float32))

    q_ref, k_ref, v_ref = jnp.split(qkv, 3, axis=-1)
    q_normed = rms_norm(q_ref, q_nw, eps=1e-6)
    k_normed = rms_norm(k_ref, k_nw, eps=1e-6)
    qh_ref = jnp.pad(jnp.swapaxes(apply_rope(q_normed, cos, sin, "split", h).reshape(b, t, h, d), 1, 2), ((0, 0), (0, 0), (0, t_pad - t), (0, 0)))
    kh_ref = jnp.pad(jnp.swapaxes(apply_rope(k_normed, cos, sin, "split", h).reshape(b, t, h, d), 1, 2), ((0, 0), (0, 0), (0, t_pad - t), (0, 0)))
    vh_ref = jnp.pad(jnp.swapaxes(v_ref.reshape(b, t, h, d), 1, 2), ((0, 0), (0, 0), (0, t_pad - t), (0, 0)))

    cs = _prepare_rope_cs_bthd((cos, sin), t, jnp.float32, "split", d, use_bf16=False)
    qh, kh, vh = pallas_qkv_norm_rope_pad(qkv, q_nw, k_nw, cs, t_pad, heads=h, norm_eps=1e-6, fp32_rope=True, bt=128, interpret=True)
    np.testing.assert_allclose(np.asarray(qh.astype(jnp.float32)), np.asarray(qh_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)
    np.testing.assert_allclose(np.asarray(kh.astype(jnp.float32)), np.asarray(kh_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)
    np.testing.assert_array_equal(np.asarray(vh), np.asarray(vh_ref))

    cq_got = pallas_q_norm_bhtd(q_ref, q_nw, heads=h, norm_eps=1e-6, bt=128, interpret=True)
    cq_ref = jnp.swapaxes(q_normed.reshape(b, t, h, d), 1, 2)
    np.testing.assert_allclose(np.asarray(cq_got.astype(jnp.float32)), np.asarray(cq_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)

    from tpu.ltx_attention import pallas_gate_quant_bhtd_to_btd

    out_pad = jnp.asarray(rng.standard_normal((b, h, t_pad, d)).astype(np.float32), jnp.bfloat16)
    gl = jnp.asarray(rng.standard_normal((b, t, h)).astype(np.float32), jnp.bfloat16)
    mask_bt = (jnp.arange(t) < 200)[None, :]
    q_got, sc_got = pallas_gate_quant_bhtd_to_btd(out_pad, gl, t, active_mask_bt=mask_bt, bt=128, interpret=True)

    o_ref = jnp.where(mask_bt[:, None, :, None], out_pad[:, :, :t], jnp.zeros((), jnp.bfloat16))
    gates = (2.0 * jax.nn.sigmoid(gl.astype(jnp.float32))).astype(jnp.bfloat16)
    o_ref = o_ref.astype(jnp.float32) * jnp.swapaxes(gates, 1, 2)[..., None].astype(jnp.float32)
    ma = jnp.maximum(jnp.max(jnp.abs(o_ref), axis=(1, 3), keepdims=True), 1e-8)
    q_ref_i8 = jnp.swapaxes(jnp.clip(jnp.round(o_ref * (127.0 / ma)), -127.0, 127.0).astype(jnp.int8), 1, 2).reshape(b, t, h * d)
    sc_ref = ma[:, 0, :, :] * (1.0 / 127.0)
    np.testing.assert_array_equal(np.asarray(q_got), np.asarray(q_ref_i8))
    np.testing.assert_allclose(np.asarray(sc_got), np.asarray(sc_ref), atol=1e-6, rtol=1e-6)


def test_pallas_gelu_quant_btd_matches_reference():
    """Verify Pallas fused gelu_tanh + per-token INT8 quant matches reference in 3D and 2D."""
    from tpu.ltx_attention import pallas_gelu_quant_btd
    from tpu.ops import gelu_tanh, quantize_activations_i8

    rng = np.random.default_rng(101)
    h3 = jnp.asarray(rng.standard_normal((1, 192, 512)).astype(np.float32), jnp.bfloat16)
    q_got, sc_got = pallas_gelu_quant_btd(h3, bt=64, interpret=True)

    y_ref = gelu_tanh(h3).astype(jnp.float32)
    q_ref, sc_ref = quantize_activations_i8(y_ref)
    assert q_got.shape == q_ref.shape and q_got.dtype == jnp.int8
    assert sc_got.shape == sc_ref.shape and sc_got.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(sc_got), np.asarray(sc_ref), atol=1e-4, rtol=5e-3)
    assert int(np.max(np.abs(np.asarray(q_got, dtype=np.int32) - np.asarray(q_ref, dtype=np.int32)))) <= 1

    # 2D input path (used when _feed_forward tiles via lax.map)
    q2, sc2 = pallas_gelu_quant_btd(h3[0], bt=64, interpret=True)
    np.testing.assert_array_equal(np.asarray(q2), np.asarray(q_got[0]))
    np.testing.assert_array_equal(np.asarray(sc2), np.asarray(sc_got[0]))


@pytest.mark.parametrize(
    "has_delta,has_gate,has_adaln",
    [
        (False, False, True),   # Site 1: pre-attn1
        (True, True, True),     # Site 2 & 3 with cross_attention_adaln=True
        (True, True, False),    # Site 2 with cross_attention_adaln=False
        (True, False, True),    # Site 3 with cross_attention_adaln=False
    ],
)
def test_pallas_adaln_rmsnorm_quant_non_aligned_bounds(has_delta, has_gate, has_adaln):
    """Verify fused [residual+gate]+RMSNorm+3-seg AdaLN+INT8 quant with non-128-aligned n_lead/n_tgt."""
    from tpu.ltx_attention import pallas_adaln_rmsnorm_quant_btd
    from tpu.ops import quantize_activations_i8, rms_norm

    rng = np.random.default_rng(102)
    b, t, d = 1, 384, 256
    # Deliberately non-multiples of bt=128 to exercise intra-tile row masking
    n_lead, n_tgt = 53, 197
    x = jnp.asarray(rng.standard_normal((b, t, d)).astype(np.float32), jnp.bfloat16)
    delta = jnp.asarray(rng.standard_normal((b, t, d)).astype(np.float32), jnp.bfloat16) if has_delta else None
    k_mod = int(has_gate) + (2 if has_adaln else 0)
    sst_3 = jnp.asarray((rng.standard_normal((b, 3, k_mod, d)) * 0.2).astype(np.float32), jnp.bfloat16)

    res = pallas_adaln_rmsnorm_quant_btd(
        x,
        sst_3,
        n_lead=n_lead,
        n_tgt=n_tgt,
        delta=delta,
        has_gate=has_gate,
        has_adaln=has_adaln,
        norm_eps=1e-6,
        bt=128,
        interpret=True,
    )

    row_idx = jnp.arange(t, dtype=jnp.int32)
    is_lead = (row_idx < n_lead)[None, :, None]
    is_ref = (row_idx >= n_tgt)[None, :, None]

    def sel(slot):
        return jnp.where(is_ref, sst_3[:, 2:3, slot], jnp.where(is_lead, sst_3[:, 0:1, slot], sst_3[:, 1:2, slot]))

    slot = 0
    if has_delta:
        if has_gate:
            x_ref = (x.astype(jnp.float32) + delta.astype(jnp.float32) * sel(slot).astype(jnp.float32)).astype(x.dtype)
            slot += 1
        else:
            x_ref = (x.astype(jnp.float32) + delta.astype(jnp.float32)).astype(x.dtype)
        x_got, q_got, sc_got = res
        np.testing.assert_array_equal(np.asarray(x_got), np.asarray(x_ref))
    else:
        x_ref = x
        q_got, sc_got = res

    xf = x_ref.astype(jnp.float32)
    xn_f32 = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    if has_adaln:
        y_ref = xn_f32 * (1.0 + sel(slot + 1).astype(jnp.float32)) + sel(slot).astype(jnp.float32)
    else:
        y_ref = xn_f32
    q_ref, sc_ref = quantize_activations_i8(y_ref)
    np.testing.assert_allclose(np.asarray(sc_got), np.asarray(sc_ref), atol=1e-5, rtol=1e-5)
    assert int(np.max(np.abs(np.asarray(q_got, dtype=np.int32) - np.asarray(q_ref, dtype=np.int32)))) <= 1


def test_pallas_qkv_gate_and_half_rope_match_reference():
    """Verify fused QKV+gate, half-length RoPE wrapping, Q+gate, and precomputed gates."""
    from tpu.ltx_attention import (
        pallas_gate_quant_bhtd_to_btd,
        pallas_q_norm_bhtd,
        pallas_qkv_norm_rope_pad,
    )
    from tpu.ltx_transformer import _prepare_rope_cs_bthd
    from tpu.ops import rms_norm

    rng = np.random.default_rng(103)
    b, t, t_pad, h, d = 1, 256, 384, 8, 128
    inner = h * d
    gate_pad = 128
    qkv = jnp.asarray(rng.standard_normal((b, t, 3 * inner)).astype(np.float32), jnp.bfloat16)
    gl = jnp.asarray(rng.standard_normal((b, t, h)).astype(np.float32), jnp.bfloat16)
    gl_pad = jnp.pad(gl, ((0, 0), (0, 0), (0, gate_pad - h)))
    qkv_gate = jnp.concatenate([qkv, gl_pad], axis=-1)

    q_nw = jnp.asarray(rng.standard_normal((inner,)).astype(np.float32), jnp.bfloat16)
    k_nw = jnp.asarray(rng.standard_normal((inner,)).astype(np.float32), jnp.bfloat16)
    cos = jnp.asarray(rng.standard_normal((b, t // 2, h, d // 2)).astype(np.float32))
    sin = jnp.asarray(rng.standard_normal((b, t // 2, h, d // 2)).astype(np.float32))

    # Half-length cs_bthd (no doubling since t // 2 == 128 is divisible by bt=128)
    cs_half = _prepare_rope_cs_bthd((cos, sin), t, jnp.float32, "split", d, use_bf16=False)
    assert cs_half is not None and cs_half.shape == (b, t // 2, h, d)

    qh, kh, vh, gates_128 = pallas_qkv_norm_rope_pad(
        qkv_gate, q_nw, k_nw, cs_half, t_pad, heads=h, norm_eps=1e-6, fp32_rope=True, has_gate=True, bt=128, interpret=True
    )
    q_ref, k_ref, v_ref = jnp.split(qkv, 3, axis=-1)
    qh_ref = jnp.pad(
        jnp.swapaxes(apply_rope(rms_norm(q_ref, q_nw, eps=1e-6), cos, sin, "split", h).reshape(b, t, h, d), 1, 2),
        ((0, 0), (0, 0), (0, t_pad - t), (0, 0)),
    )
    kh_ref = jnp.pad(
        jnp.swapaxes(apply_rope(rms_norm(k_ref, k_nw, eps=1e-6), cos, sin, "split", h).reshape(b, t, h, d), 1, 2),
        ((0, 0), (0, 0), (0, t_pad - t), (0, 0)),
    )
    vh_ref = jnp.pad(jnp.swapaxes(v_ref.reshape(b, t, h, d), 1, 2), ((0, 0), (0, 0), (0, t_pad - t), (0, 0)))
    gates_ref = (2.0 * jax.nn.sigmoid(gl.astype(jnp.float32))).astype(jnp.bfloat16)

    np.testing.assert_allclose(np.asarray(qh.astype(jnp.float32)), np.asarray(qh_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)
    np.testing.assert_allclose(np.asarray(kh.astype(jnp.float32)), np.asarray(kh_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)
    np.testing.assert_array_equal(np.asarray(vh), np.asarray(vh_ref))
    np.testing.assert_array_equal(np.asarray(gates_128[:, :, :h]), np.asarray(gates_ref))

    # Cross-attention Q+gate fused kernel
    q_gate = jnp.concatenate([q_ref, gl_pad], axis=-1)
    cq_got, cg_got = pallas_q_norm_bhtd(q_gate, q_nw, heads=h, norm_eps=1e-6, has_gate=True, bt=128, interpret=True)
    cq_ref = jnp.swapaxes(rms_norm(q_ref, q_nw, eps=1e-6).reshape(b, t, h, d), 1, 2)
    np.testing.assert_allclose(np.asarray(cq_got.astype(jnp.float32)), np.asarray(cq_ref.astype(jnp.float32)), atol=0.02, rtol=0.01)
    np.testing.assert_array_equal(np.asarray(cg_got[:, :, :h]), np.asarray(gates_ref))

    # Precomputed gates_128 path in pallas_gate_quant_bhtd_to_btd
    out_pad = jnp.asarray(rng.standard_normal((b, h, t_pad, d)).astype(np.float32), jnp.bfloat16)
    mask_bt = (jnp.arange(t) < 200)[None, :]
    q_pre, sc_pre = pallas_gate_quant_bhtd_to_btd(
        out_pad, gates_128, t, active_mask_bt=mask_bt, gates_precomputed=True, bt=128, interpret=True
    )
    q_raw, sc_raw = pallas_gate_quant_bhtd_to_btd(
        out_pad, gl, t, active_mask_bt=mask_bt, gates_precomputed=False, bt=128, interpret=True
    )
    np.testing.assert_array_equal(np.asarray(q_pre), np.asarray(q_raw))
    np.testing.assert_array_equal(np.asarray(sc_pre), np.asarray(sc_raw))

    # Zero-pad fast path (t_pad == t, used for all 6 LTX buckets under ResKV)
    qh0, kh0, vh0, g0 = pallas_qkv_norm_rope_pad(
        qkv_gate, q_nw, k_nw, cs_half, t, heads=h, norm_eps=1e-6, fp32_rope=True, has_gate=True, bt=128, interpret=True
    )
    np.testing.assert_array_equal(np.asarray(qh0), np.asarray(qh[:, :, :t]))
    np.testing.assert_array_equal(np.asarray(kh0), np.asarray(kh[:, :, :t]))
    np.testing.assert_array_equal(np.asarray(vh0), np.asarray(vh[:, :, :t]))
    np.testing.assert_array_equal(np.asarray(g0), np.asarray(gates_128))


@pytest.mark.parametrize(
    "tq,tk,bq,bk,valid",
    [
        (256, 256, 256, 256, None),  # Single-step unmasked (cross-attention style)
        (384, 384, 128, 256, None),  # Multi-step unmasked with non-dividing tail (256 + 128)
        (512, 512, 128, 256, 147),   # Partial valid_tokens via 1D additive kv_bias
        (512, 512, 128, 256, 256),   # Full valid_tokens (all active)
    ],
)
def test_pallas_reskv_attention_matches_dense(tq, tk, bq, bk, valid):
    """Verify VMEM-resident KV Pallas attention matches dense FP32 attention in interpret mode."""
    from tpu.ltx_attention import _active, _reskv_bias, pallas_reskv_attention

    rng = np.random.default_rng(109)
    b, h, d = 1, 2, 128
    q = jnp.asarray(rng.standard_normal((b, h, tq, d)).astype(np.float32), jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((b, h, tk, d)).astype(np.float32), jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((b, h, tk, d)).astype(np.float32), jnp.bfloat16)

    split = tk // 2 if valid is not None else 0
    rows = np.arange(tq) if valid is None else np.flatnonzero(np.arange(tq) % split < valid)
    cols = np.arange(tk) if valid is None else rows
    if valid is not None:
        pad = np.arange(tk) % split >= valid
        k = k.at[:, :, pad].set(500)
        v = v.at[:, :, pad].set(500)
        kv_bias = _reskv_bias(b, tk, jnp.int32(valid), split)
    else:
        kv_bias = None

    q32 = q[:, :, rows].astype(jnp.float32)
    k32 = k[:, :, cols].astype(jnp.float32)
    v32 = v[:, :, cols].astype(jnp.float32)
    scores = jnp.einsum("bhtd,bhsd->bhts", q32, k32) / np.sqrt(float(d))
    ref = jnp.einsum("bhts,bhsd->bhtd", jax.nn.softmax(scores, axis=-1), v32)

    out = pallas_reskv_attention(q, k, v, kv_bias=kv_bias, bq=bq, bk=bk, interpret=True)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(out[:, :, rows].astype(jnp.float32), ref, atol=0.008, rtol=0.01)

    if valid is not None:
        # valid_tokens == 0 must stay finite (no NaNs) and zero cleanly under active_mask
        zero_bias = _reskv_bias(b, tk, jnp.int32(0), split)
        out_zero = pallas_reskv_attention(q, k, v, kv_bias=zero_bias, bq=bq, bk=bk, interpret=True)
        assert bool(jnp.all(jnp.isfinite(out_zero)))
        mask = _active(jnp.arange(tq, dtype=jnp.int32), jnp.int32(0), split)[None, None, :, None]
        np.testing.assert_array_equal(jnp.where(mask, out_zero, jnp.zeros((), out_zero.dtype)), 0)


def test_reskv_tile_sizes_all_ltx_buckets():
    """Verify ResKV tile sizes divide all 6 LTX buckets with 128-aligned steps and bounded VMEM."""
    from tpu.ltx_attention import _reskv_tile_sizes

    buckets_tokens = [1536, 2560, 3584, 4608, 5632, 6656]
    for t in buckets_tokens:
        bq_s, bk_s = _reskv_tile_sizes(t, t)
        assert bq_s % 128 == 0 and t % bq_s == 0
        assert bk_s % 128 == 0 and (t % bk_s) % 128 == 0
        assert bq_s * min(bk_s, t) <= 2_097_152

        bq_c, bk_c = _reskv_tile_sizes(t, 1024)
        assert bq_c % 128 == 0 and t % bq_c == 0
        assert bk_c == 1024
        assert bq_c * bk_c <= 2_097_152


@pytest.mark.parametrize(
    "has_delta,has_gate,has_adaln",
    [
        (False, False, True),
        (True, True, True),
        (True, True, False),
        (True, False, True),
    ],
)
def test_pallas_adaln_aligned_index_map_fast_path(has_delta, has_gate, has_adaln):
    """Verify bt=256 aligned BlockSpec index_map AdaLN fast path matches non-aligned path bit-for-bit."""
    from tpu.ltx_attention import pallas_adaln_rmsnorm_quant_btd

    rng = np.random.default_rng(125)
    b, t, d = 1, 768, 256
    n_lead, n_tgt = 256, 512
    x = jnp.asarray(rng.standard_normal((b, t, d)).astype(np.float32), jnp.bfloat16)
    delta = jnp.asarray(rng.standard_normal((b, t, d)).astype(np.float32), jnp.bfloat16) if has_delta else None
    k_mod = int(has_gate) + (2 if has_adaln else 0)
    sst_3 = jnp.asarray((rng.standard_normal((b, 3, k_mod, d)) * 0.2).astype(np.float32), jnp.bfloat16)

    # Auto-selects bt=256 aligned index_map fast path
    res = pallas_adaln_rmsnorm_quant_btd(
        x, sst_3, n_lead=n_lead, n_tgt=n_tgt, delta=delta, has_gate=has_gate, has_adaln=has_adaln, interpret=True
    )
    # Reference using exact dense math
    row_idx = jnp.arange(t, dtype=jnp.int32)
    is_lead = (row_idx < n_lead)[None, :, None]
    is_ref = (row_idx >= n_tgt)[None, :, None]

    def sel(slot):
        return jnp.where(is_ref, sst_3[:, 2:3, slot], jnp.where(is_lead, sst_3[:, 0:1, slot], sst_3[:, 1:2, slot]))

    slot = 0
    if has_delta:
        if has_gate:
            x_ref = (x.astype(jnp.float32) + delta.astype(jnp.float32) * sel(slot).astype(jnp.float32)).astype(x.dtype)
            slot += 1
        else:
            x_ref = (x.astype(jnp.float32) + delta.astype(jnp.float32)).astype(x.dtype)
        x_got, q_got, sc_got = res
        np.testing.assert_array_equal(np.asarray(x_got), np.asarray(x_ref))
    else:
        x_ref = x
        q_got, sc_got = res

    xf = x_ref.astype(jnp.float32)
    xn_f32 = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    y_ref = xn_f32 * (1.0 + sel(slot + 1).astype(jnp.float32)) + sel(slot).astype(jnp.float32) if has_adaln else xn_f32
    from tpu.ops import quantize_activations_i8

    q_ref, sc_ref = quantize_activations_i8(y_ref)
    np.testing.assert_allclose(np.asarray(sc_got), np.asarray(sc_ref), atol=1e-5, rtol=1e-5)
    assert int(np.max(np.abs(np.asarray(q_got, dtype=np.int32) - np.asarray(q_ref, dtype=np.int32)))) <= 1
