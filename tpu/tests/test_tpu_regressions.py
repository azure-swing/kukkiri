"""Release-shaped regression fixtures that require no model downloads."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file

from tpu.detector_jax import _eval_onnx_node, _selected_masks
from tpu.ltx_transformer import (
    _extract_qlinear_host,
    _fuse_qlinears_host,
    _prepare_adapter,
    _stack_host_blocks_to_device,
)
from tpu.ltx_vae import JaxLtxVae


def test_onnx_where_keeps_expand_shape_static():
    @jax.jit
    def expand(x):
        shape = np.array([2, 3], np.int64)
        [dims] = _eval_onnx_node("Where", [shape > 1, shape, np.ones(2, np.int64)], {}, jnp.float32)
        [out] = _eval_onnx_node("Expand", [x, dims], {}, jnp.float32)
        return out

    np.testing.assert_array_equal(expand(jnp.arange(3)), [[0, 1, 2], [0, 1, 2]])


def test_mask_pages_preserve_order_gaps_and_all_hits():
    rng = np.random.default_rng(100)
    logits = rng.integers(-2, 3, (4, 200, 7, 5)).astype(np.float32)
    # Three real frames and one padded frame. A mask has a partial final byte.
    keep = rng.random((3, 200)) > 0.4
    assert np.count_nonzero(keep) > 256
    expected = logits[:3][keep] > 0
    for masks in (logits, jnp.asarray(logits)):
        selected = list(_selected_masks(masks, keep))
        np.testing.assert_array_equal(selected, expected)
        assert not list(_selected_masks(masks, np.zeros_like(keep)))
        assert len(list(_selected_masks(None, keep))) == len(expected)


def test_real_vae_block_layout_is_jittable(tmp_path):
    """The entire encoder/decoder tree is passed as dynamic arguments to JIT."""
    cfg = {
        "latent_channels": 4,
        "patch_size": 1,
        "encoder_blocks": [["res_x", 2], ["compress_time_res", {"multiplier": 1}]],
        "decoder_blocks": [["res_x", 2], ["compress_time", {"multiplier": 1, "residual": True}]],
    }
    arrays = {
        "per_channel_statistics.mean-of-means": np.zeros(4, np.float32),
        "per_channel_statistics.std-of-means": np.ones(4, np.float32),
    }
    rng = np.random.default_rng(78)

    def conv(name, ci, co):
        arrays[f"{name}.weight"] = rng.normal(0, 0.05, (co, ci, 1, 1, 1)).astype(np.float32)
        arrays[f"{name}.bias"] = np.zeros(co, np.float32)

    for module, ci, co, stage in (("encoder", 3, 4, "down_blocks.0"), ("decoder", 4, 3, "up_blocks.1")):
        conv(f"{module}.conv_in.conv", ci, 4)
        conv(f"{module}.conv_out.conv", 4, co)
        for i in range(2):
            for j in (1, 2):
                conv(f"{module}.{stage}.res_blocks.{i}.conv{j}.conv", 4, 4)
    conv("encoder.down_blocks.1.conv.conv", 4, 2)
    conv("decoder.up_blocks.0.conv.conv", 4, 8)
    path = tmp_path / "vae.safetensors"
    save_file(arrays, str(path), metadata={"config": json.dumps({"vae": cfg})})
    model = JaxLtxVae(path, dtype=jnp.float32)
    assert all(isinstance(x, jax.Array) for x in jax.tree_util.tree_leaves(model.params))
    x = rng.integers(0, 256, (1, 9, 4, 4, 3), np.uint8)
    latent = model.encode_bgr_u8(x)
    assert latent.shape == (1, 5, 4, 4, 4)
    y, finite = model.decode_bgr_u8(latent)
    assert finite and y.shape == x.shape and y.dtype == np.uint8


@pytest.mark.parametrize("count", [1, 2, 3])
def test_merge_in_final_scan_layout_matches_per_channel_reference(tmp_path, count):
    rng = np.random.default_rng(37)
    state, adapter = {}, {}
    expected_w, expected_sc = [], []
    strength = -0.75
    for layer in range(3):
        for proj in range(count):
            name = f"transformer_blocks.{layer}.projection_{proj}"
            weight = rng.integers(-127, 128, (24, 16), dtype=np.int8)
            scale = rng.uniform(0.01, 0.1, 24).astype(np.float32)
            state[name + ".weight"] = (weight, "I8")
            state[name + ".weight_scale"] = (scale, "F32")
            a = rng.normal(0, 0.3, (4, 16)).astype(np.float32)
            b = rng.normal(0, 0.3, (24, 4)).astype(np.float32)
            adapter[f"diffusion_model.{name}.lora_A.weight"] = a
            adapter[f"diffusion_model.{name}.lora_B.weight"] = b
            full = weight * scale[:, None] + (b @ a) * strength
            sc = np.max(np.abs(full), axis=1) / 127.0
            expected_sc.append(sc)
            expected_w.append(np.round(full / sc[:, None]).astype(np.int8))
    path = tmp_path / "adapter.safetensors"
    save_file(adapter, str(path))
    assert _prepare_adapter(state, path, strength, 3) == strength
    layers = []
    for layer in range(3):
        pieces = [
            _extract_qlinear_host(state, f"transformer_blocks.{layer}.projection_{i}", jnp.bfloat16)
            for i in range(count)
        ]
        layers.append(pieces[0] if count == 1 else _fuse_qlinears_host(pieces))
    result = _stack_host_blocks_to_device(layers, strength)
    assert result.keys() == {"weight", "weight_scale"}
    np.testing.assert_allclose(result["weight_scale"], np.asarray(expected_sc).reshape(3, -1), atol=1e-7)
    np.testing.assert_array_equal(result["weight"], np.asarray(expected_w).reshape(3, -1, 16).transpose(0, 2, 1))


def test_backward_scan_resets_first_and_second_order_history(monkeypatch):
    from tpu import basicvsrpp_jax as vsr

    monkeypatch.setattr(vsr, "_flow_warp_nhwc", lambda x, flow, **kw: x)
    monkeypatch.setattr(vsr, "_deform_align_forward", lambda x, *args: x.sum(-1, keepdims=True))
    monkeypatch.setattr(vsr, "_resblocks_with_input_conv", lambda x, p: x[..., :1])
    lengths = [1, 2, 3, 5, 6]
    data = jnp.arange(6 * len(lengths), dtype=jnp.float32).reshape(6, len(lengths), 1, 1, 1)
    flow = jnp.zeros((5, len(lengths), 1, 1, 2))
    out = vsr._propagate_branch(data, [], flow, {}, {}, True, jnp.asarray(lengths))
    for i, n in enumerate(lengths):
        ref = vsr._propagate_branch(data[:n, i : i + 1], [], flow[: n - 1, i : i + 1], {}, {}, True)
        np.testing.assert_array_equal(out[:n, i], ref[:, 0])


def test_full_frame_uses_available_ltx_weights_without_detector_download(tmp_path, monkeypatch):
    from kukkiri import weights
    from tpu.weights import ensure_weights

    version = "ltx-v1.1"
    for path in (*weights.ltx_paths(tmp_path, version), weights.lora_path(tmp_path, version)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    def unexpected_download(*args, **kwargs):
        pytest.fail("a complete LTX setup should run offline")

    monkeypatch.setattr(weights, "download", unexpected_download)
    assert ensure_weights(tmp_path, ltx_only=True) == (tmp_path, version)


def test_custom_strength_requests_separate_v1_adapter(tmp_path, monkeypatch):
    from kukkiri import weights
    from tpu.weights import ensure_weights

    calls = []
    monkeypatch.setattr(weights, "missing", lambda *args: [])
    monkeypatch.setattr(weights, "fetch_lora", lambda dest, ver, log: calls.append((dest, ver)))
    ensure_weights(tmp_path, "kiyo-ltx-v1", strength=1.0)
    assert not calls
    ensure_weights(tmp_path, "kiyo-ltx-v1", strength=0.8)
    assert calls == [(tmp_path, "ltx-v1")]


def test_weight_free_attention_benchmark():
    from tpu.benchmark_attention import benchmark_attention

    result = benchmark_attention(frames=22, height=48, width=96, heads=1, runs=1, backend="jax")
    assert result["video"]["key_tokens"] == 2 * 4 * 2 * 3
    assert result["text"]["key_tokens"] == 1024
    assert result["video"]["sample_max_abs_error"] < 0.02
