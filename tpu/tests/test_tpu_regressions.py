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

    # Causal encoder bucketing: padding trailing frames (9 -> 17) must not change [:5] latents.
    x_pad = np.concatenate([x, np.repeat(x[:, -1:], 8, axis=1)], axis=1)
    latent_pad = model.encode_bgr_u8(x_pad)
    assert latent_pad.shape == (1, 9, 4, 4, 4)
    np.testing.assert_allclose(np.asarray(latent_pad[:, :5]), np.asarray(latent), atol=1e-5)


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


def test_multithreaded_tiled_stack_matches_reference(monkeypatch):
    from tpu import ltx_transformer as tr

    monkeypatch.setattr(tr, "_MT_COPY_MIN_BYTES", 1)
    rng = np.random.default_rng(123)
    # 6 layers with >64 columns so the 64-col cache tiling path runs on every piece.
    layers_fused = []
    layers_single = []
    expected_fused = []
    expected_single = []
    for _ in range(6):
        q = rng.integers(-127, 128, (96, 80), dtype=np.int8)
        k = rng.integers(-127, 128, (96, 80), dtype=np.int8)
        v = rng.integers(-127, 128, (96, 80), dtype=np.int8)
        state = {
            "q.weight": (q, "I8"),
            "q.weight_scale": (np.ones(96, np.float32), "F32"),
            "k.weight": (k, "I8"),
            "k.weight_scale": (np.ones(96, np.float32), "F32"),
            "v.weight": (v, "I8"),
            "v.weight_scale": (np.ones(96, np.float32), "F32"),
            "s.weight": (q, "I8"),
            "s.weight_scale": (np.ones(96, np.float32), "F32"),
        }
        ql = _extract_qlinear_host(state, "q", jnp.bfloat16)
        kl = _extract_qlinear_host(state, "k", jnp.bfloat16)
        vl = _extract_qlinear_host(state, "v", jnp.bfloat16)
        layers_fused.append(_fuse_qlinears_host([ql, kl, vl]))
        layers_single.append(_extract_qlinear_host(state, "s", jnp.bfloat16))
        expected_fused.append(np.concatenate([q.T, k.T, v.T], axis=1))
        expected_single.append(q.T)

    stacked_fused = _stack_host_blocks_to_device(layers_fused)
    stacked_single = _stack_host_blocks_to_device(layers_single)
    np.testing.assert_array_equal(stacked_fused["weight"], np.stack(expected_fused, axis=0))
    np.testing.assert_array_equal(stacked_single["weight"], np.stack(expected_single, axis=0))


def test_abstract_ltx_params_matches_loaded_params_and_precompiles(tmp_path):
    from tpu.ltx_restorer import SIGMAS, precompile_ltx_denoise
    from tpu.ltx_transformer import (
        PREFIX,
        build_abstract_ltx_params,
        cache_prompt_kv,
        load_ltx_transformer_params,
    )
    from tpu.weights import read_safetensors_header

    num_layers, heads, head_dim, in_ch, ctx_dim, ctx_len = 2, 2, 16, 4, 32, 8
    inner = heads * head_dim
    ff_dim = inner * 2
    rng = np.random.default_rng(7)
    arrays: dict[str, np.ndarray] = {}

    def add_fp(name, shape, dtype=np.float32):
        arrays[PREFIX + name] = rng.normal(0, 0.02, shape).astype(dtype)

    def add_q(name, out_d, in_d, bias=True):
        arrays[PREFIX + name + ".weight"] = rng.integers(-60, 60, (out_d, in_d), dtype=np.int8)
        arrays[PREFIX + name + ".weight_scale"] = np.full((out_d,), 0.01, dtype=np.float32)
        if bias:
            arrays[PREFIX + name + ".bias"] = np.zeros((out_d,), dtype=np.float32)

    add_fp("patchify_proj.weight", (inner, in_ch))
    add_fp("patchify_proj.bias", (inner,))
    add_fp("proj_out.weight", (in_ch, inner))
    add_fp("proj_out.bias", (in_ch,))
    add_fp("scale_shift_table", (2, inner))
    add_fp("keyframes_abs_pos_embedding", (1, 1, inner))
    for pfx, mult in (("adaln_single", 9), ("prompt_adaln_single", 2)):
        add_fp(f"{pfx}.emb.timestep_embedder.linear_1.weight", (inner, 256))
        add_fp(f"{pfx}.emb.timestep_embedder.linear_1.bias", (inner,))
        add_fp(f"{pfx}.emb.timestep_embedder.linear_2.weight", (inner, inner))
        add_fp(f"{pfx}.emb.timestep_embedder.linear_2.bias", (inner,))
        add_fp(f"{pfx}.linear.weight", (mult * inner, inner))
        add_fp(f"{pfx}.linear.bias", (mult * inner,))

    for i in range(num_layers):
        bp = f"transformer_blocks.{i}"
        add_fp(f"{bp}.scale_shift_table", (9, inner))
        add_fp(f"{bp}.prompt_scale_shift_table", (2, inner))
        for attn_name, kv_in in (("attn1", inner), ("attn2", ctx_dim)):
            ap = f"{bp}.{attn_name}"
            add_q(f"{ap}.to_q", inner, inner)
            add_q(f"{ap}.to_k", inner, kv_in)
            add_q(f"{ap}.to_v", inner, kv_in)
            add_q(f"{ap}.to_out.0", inner, inner)
            add_q(f"{ap}.to_gate_logits", heads, inner)
            add_fp(f"{ap}.q_norm.weight", (inner,))
            add_fp(f"{ap}.k_norm.weight", (inner,))
        add_q(f"{bp}.ff.net.0.proj", ff_dim, inner, bias=False)
        add_q(f"{bp}.ff.net.2", inner, ff_dim, bias=False)

    tr_cfg = {
        "transformer": {
            "num_attention_heads": heads,
            "attention_head_dim": head_dim,
            "in_channels": in_ch,
            "out_channels": in_ch,
            "num_layers": num_layers,
            "cross_attention_dim": ctx_dim,
            "apply_gated_attention": True,
            "cross_attention_adaln": True,
            "use_keyframes_abs_pos_embedding": True,
            "ff_bias": False,
            "rope_type": "split",
        }
    }
    tr_path = tmp_path / "ltx-transformer.safetensors"
    save_file(arrays, str(tr_path), metadata={"config": json.dumps(tr_cfg)})

    dtype = jnp.float32
    context = jnp.zeros((1, ctx_len, ctx_dim), dtype=dtype)
    real_cfg, real_params = load_ltx_transformer_params(tr_path, dtype=dtype)
    real_params = cache_prompt_kv(real_params, context, SIGMAS[:-1], real_cfg, "w8a16")

    hdr, meta, _ = read_safetensors_header(tr_path)
    abs_cfg, abs_params = build_abstract_ltx_params(
        hdr, meta, prompt_shape=context.shape, sigmas=SIGMAS[:-1], dtype=dtype,
    )
    assert abs_cfg == real_cfg
    assert jax.tree_util.tree_structure(abs_params) == jax.tree_util.tree_structure(real_params)
    for a_leaf, r_leaf in zip(jax.tree_util.tree_leaves(abs_params), jax.tree_util.tree_leaves(real_params)):
        assert a_leaf.shape == r_leaf.shape
        assert jnp.dtype(a_leaf.dtype) == jnp.dtype(r_leaf.dtype)

    res = precompile_ltx_denoise(
        hdr,
        meta,
        prompt_shape=context.shape,
        quant_mode="w8a16",
        attention_backend="jax",
        dtype=dtype,
        buckets=(9,),
        canvas=32,
    )
    assert res["backend"] == "jax"
    assert res["buckets"] == [17]


def test_parallel_range_download_and_remote_header(tmp_path, monkeypatch):
    import hashlib
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from tpu.weights import _download_range_parallel, fetch_remote_safetensors_header

    st_path = tmp_path / "remote.safetensors"
    save_file(
        {"model.diffusion_model.test": np.arange(4096, dtype=np.float32)},
        str(st_path),
        metadata={"config": json.dumps({"transformer": {"num_layers": 2}})},
    )
    payload = st_path.read_bytes()
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen_auth: list[str | None] = []

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen_auth.append(self.headers.get("Authorization"))
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                s_str, e_str = rng_hdr[6:].split("-", 1)
                start = int(s_str)
                end = int(e_str) if e_str else len(payload) - 1
                end = min(end, len(payload) - 1)
                chunk = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/remote.safetensors"
        hdr, meta = fetch_remote_safetensors_header(url, initial_bytes=64)
        assert "model.diffusion_model.test" in hdr
        assert json.loads(meta["config"])["transformer"]["num_layers"] == 2

        dst = tmp_path / "downloaded.part"
        digest, got = _download_range_parallel(url, dst, len(payload), chunks=4)
        assert got == len(payload)
        assert digest == expected_sha
        assert dst.read_bytes() == payload
        assert all(a == "Bearer hf_test_token_123" for a in seen_auth)
    finally:
        srv.shutdown()
        srv.server_close()


def test_precompile_worker_symbols_importable() -> None:
    """Verify every class/function imported by `tpu download-weights` precompile exists."""
    from tpu.basicvsrpp_jax import JaxVideoRestorer
    from tpu.detector_jax import JaxMosaicDetector
    from tpu.ltx_restorer import precompile_ltx_denoise
    from tpu.ltx_vae import JaxLtxVae

    assert hasattr(JaxVideoRestorer, "warm")
    assert callable(JaxMosaicDetector)
    assert callable(precompile_ltx_denoise)
    assert callable(JaxLtxVae)


def test_ltx_v12_and_detector_v2_v1_resolution(tmp_path: Path) -> None:
    """Verify kiyo-ltx-v1.2 and detector v2/v1 ONNX path resolution and CLI defaults."""
    from kukkiri import weights as kweights
    from tpu.cli import build_parser
    from tpu.weights import detector_onnx_path

    parser = build_parser()
    args_r = parser.parse_args(["restore", "input.mp4"])
    assert args_r.model == "kiyo-ltx-v1.2"
    assert args_r.detector is None
    args_v1 = parser.parse_args(["download-weights", "--model", "kiyo-ltx-v1.2", "--detector", "v1"])
    assert args_v1.model == "kiyo-ltx-v1.2"
    assert args_v1.detector == "v1"

    wdir = tmp_path / "ltx-v1.2"
    v2_onnx = tmp_path / "detectors" / "detector-v2" / "export_b32_fp16" / "rfdetr-seg-medium.h16.onnx"
    v1_onnx = wdir / "restore" / "export_b32_fp16" / "rfdetr-seg-medium.h16.onnx"
    v2_onnx.parent.mkdir(parents=True, exist_ok=True)
    v1_onnx.parent.mkdir(parents=True, exist_ok=True)
    v2_onnx.write_bytes(b"v2")
    v1_onnx.write_bytes(b"v1")

    prev = kweights.detector_name("ltx-v1.2") or kweights.DEFAULT_DETECTOR
    try:
        kweights.select_detector("v2")
        assert detector_onnx_path(wdir, "ltx-v1.2") == v2_onnx

        kweights.select_detector("v1")
        assert detector_onnx_path(wdir, "ltx-v1.2") == v1_onnx
    finally:
        kweights.select_detector(prev)

