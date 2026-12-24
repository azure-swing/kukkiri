"""Pure JAX implementation of LTX-2.5 CausalVideoAutoencoder (3D Video VAE).

Optimized for TPU v6e (Trillium):
- Operates natively in NDHWC layout end-to-end with DHWIO conv kernels (zero runtime transposes).
- Matches the exact 170-tensor ``kiyo-ltx-v1-vae.safetensors`` checkpoint and metadata config.
- Supports temporal tiling with device-side overlap blending.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tpu.ops import QuantMode, causal_conv3d_ndhwc, causal_conv3d_w8a8_ndhwc, group_norm_ndhwc, pixel_norm, silu
from tpu.weights import raw_to_f32_np, raw_to_jax, read_safetensors_numpy


@dataclass(frozen=True)
class LtxVaeConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 128
    patch_size: int = 4
    norm_layer: str = "pixel_norm"
    norm_num_groups: int = 32
    latent_log_var: str = "uniform"
    causal_decoder: bool = False
    spatial_padding_mode: str = "zeros"
    encoder_blocks: tuple[tuple[str, dict[str, Any]], ...] = (
        ("res_x", {"num_layers": 4}),
        ("compress_space_res", {"multiplier": 2}),
        ("res_x", {"num_layers": 6}),
        ("compress_time_res", {"multiplier": 2}),
        ("res_x", {"num_layers": 4}),
        ("compress_all_res", {"multiplier": 2}),
        ("res_x", {"num_layers": 2}),
        ("compress_all_res", {"multiplier": 1}),
        ("res_x", {"num_layers": 2}),
    )
    decoder_blocks: tuple[tuple[str, dict[str, Any]], ...] = (
        ("res_x", {"num_layers": 4}),
        ("compress_space", {"multiplier": 2}),
        ("res_x", {"num_layers": 6}),
        ("compress_time", {"multiplier": 2}),
        ("res_x", {"num_layers": 4}),
        ("compress_all", {"multiplier": 1}),
        ("res_x", {"num_layers": 2}),
        ("compress_all", {"multiplier": 2}),
        ("res_x", {"num_layers": 2}),
    )

    @classmethod
    def from_metadata(cls, meta: dict[str, Any]) -> "LtxVaeConfig":
        cfg_raw = meta.get("config")
        if isinstance(cfg_raw, str):
            cfg_raw = json.loads(cfg_raw)
        vae = (cfg_raw or {}).get("vae", {})
        if not vae:
            return cls()

        def _norm_blocks(blocks) -> tuple[tuple[str, dict[str, Any]], ...]:
            out = []
            for name, params in blocks:
                out.append((str(name), {"num_layers": params} if isinstance(params, int) else dict(params)))
            return tuple(out)

        return cls(
            in_channels=int(vae.get("in_channels", 3)),
            out_channels=int(vae.get("out_channels", 3)),
            latent_channels=int(vae.get("latent_channels", 128)),
            patch_size=int(vae.get("patch_size", 4)),
            norm_layer=str(vae.get("norm_layer", "pixel_norm")),
            latent_log_var=str(vae.get("latent_log_var", "uniform")),
            causal_decoder=bool(vae.get("causal_decoder", False)),
            spatial_padding_mode=str(vae.get("spatial_padding_mode", "zeros")),
            encoder_blocks=_norm_blocks(vae.get("encoder_blocks", cls.encoder_blocks)),
            decoder_blocks=_norm_blocks(vae.get("decoder_blocks", cls.decoder_blocks)),
        )


def _oidhw_to_dhwio(w: jax.Array) -> jax.Array:
    """Convert PyTorch Conv3d weight (O, I, D, H, W) -> JAX (D, H, W, I, O)."""
    return jnp.transpose(w, (2, 3, 4, 1, 0))


def _patchify_ndhwc(x: jax.Array, patch_size_hw: int) -> jax.Array:
    """Exact match to ``ltx_core.model.video_vae.ops.patchify`` on NDHWC tensors.

    PyTorch reference: ``b c f (h q) (w r) -> b (c r q) f h w`` (note r before q!).
    """
    if patch_size_hw == 1:
        return x
    b, f, h, w, c = x.shape
    p = patch_size_hw
    x = x.reshape(b, f, h // p, p, w // p, p, c)
    # Target channel ordering: (c, r, q) where r is width-patch (axis 5), q is height-patch (axis 3)
    x = jnp.transpose(x, (0, 1, 2, 4, 6, 5, 3))
    return x.reshape(b, f, h // p, w // p, c * p * p)


def _unpatchify_ndhwc(x: jax.Array, patch_size_hw: int) -> jax.Array:
    """Exact inverse of ``_patchify_ndhwc``: ``b f h w (c r q) -> b f (h q) (w r) c``."""
    if patch_size_hw == 1:
        return x
    b, f, h, w, ch = x.shape
    p = patch_size_hw
    c = ch // (p * p)
    x = x.reshape(b, f, h, w, c, p, p)  # (b, f, h, w, c, r, q)
    x = jnp.transpose(x, (0, 1, 2, 6, 3, 5, 4))  # (b, f, h, q, w, r, c)
    return x.reshape(b, f, h * p, w * p, c)


def _norm_ndhwc(x: jax.Array, params: dict[str, Any] | None, cfg: LtxVaeConfig) -> jax.Array:
    if cfg.norm_layer == "group_norm":
        w = params["weight"] if params else None
        b = params["bias"] if params else None
        return group_norm_ndhwc(x, w, b, num_groups=cfg.norm_num_groups, eps=1e-6)
    return pixel_norm(x, axis=-1, eps=1e-8)


def _resnet_block_3d(
    x: jax.Array,
    p: dict[str, Any],
    cfg: LtxVaeConfig,
    causal: bool,
) -> jax.Array:
    h = _norm_ndhwc(x, p.get("norm1"), cfg)
    h = silu(h)
    if "conv1_w_i8" in p:
        h = causal_conv3d_w8a8_ndhwc(
            h,
            p["conv1_w_i8"],
            p["conv1_w_sc"],
            p.get("conv1_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    else:
        h = causal_conv3d_ndhwc(
            h,
            p["conv1_w"],
            p.get("conv1_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    # Under 5D NDHWC conv3d (small-F or fallback), prevent XLA from fusing
    # pixel_norm's FP32 upcast into conv1's epilogue; under 4D NHWC concat-T
    # (f >= 16 on TPU), omitting the barrier lets XLA pipeline conv1 -> norm.
    if x.shape[1] < 16 or jax.default_backend() != "tpu" or os.environ.get("KUKKIRI_VAE_CONV2D_T") == "0":
        h = jax.lax.optimization_barrier(h)
    h = _norm_ndhwc(h, p.get("norm2"), cfg)
    h = silu(h)
    if "conv2_w_i8" in p:
        h = causal_conv3d_w8a8_ndhwc(
            h,
            p["conv2_w_i8"],
            p["conv2_w_sc"],
            p.get("conv2_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    else:
        h = causal_conv3d_ndhwc(
            h,
            p["conv2_w"],
            p.get("conv2_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    if "shortcut_w" in p:
        x_sc = group_norm_ndhwc(x, p["norm3_w"], p["norm3_b"], num_groups=1, eps=1e-6)
        x_sc = causal_conv3d_ndhwc(x_sc, p["shortcut_w"], p.get("shortcut_b"), causal=False)
        return x_sc + h
    return x + h


def _space_to_depth_downsample(
    x: jax.Array,
    p: dict[str, Any],
    stride: tuple[int, int, int],
    group_size: int,
    cfg: LtxVaeConfig,
) -> jax.Array:
    p1, p2, p3 = stride
    if p1 == 2:
        x = jnp.concatenate([x[:, :1], x], axis=1)
    b, d_in, h_in, w_in, c_in = x.shape
    d, h, w = d_in // p1, h_in // p2, w_in // p3

    # Residual skip: space-to-depth then channel-group mean
    x_in = x.reshape(b, d, p1, h, p2, w, p3, c_in)
    x_in = jnp.transpose(x_in, (0, 1, 3, 5, 7, 2, 4, 6))  # (b, d, h, w, c_in, p1, p2, p3)
    x_in = x_in.reshape(b, d, h, w, -1, group_size)
    x_in = jnp.mean(x_in.astype(jnp.float32), axis=-1).astype(x.dtype)

    # Conv path
    if "conv_w_i8" in p:
        y = causal_conv3d_w8a8_ndhwc(
            x,
            p["conv_w_i8"],
            p["conv_w_sc"],
            p.get("conv_b"),
            causal=True,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    else:
        y = causal_conv3d_ndhwc(
            x,
            p["conv_w"],
            p.get("conv_b"),
            causal=True,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    c_conv = y.shape[-1]
    y = y.reshape(b, d, p1, h, p2, w, p3, c_conv)
    y = jnp.transpose(y, (0, 1, 3, 5, 7, 2, 4, 6)).reshape(b, d, h, w, c_conv * p1 * p2 * p3)
    return y + x_in


def _depth_to_space_upsample(
    x: jax.Array,
    p: dict[str, Any],
    stride: tuple[int, int, int],
    residual: bool,
    reduction: int,
    cfg: LtxVaeConfig,
    causal: bool,
) -> jax.Array:
    p1, p2, p3 = stride
    prod = p1 * p2 * p3

    if residual:
        b, d, h, w, ch = x.shape
        c_sub = ch // prod
        x_in = x.reshape(b, d, h, w, c_sub, p1, p2, p3)
        x_in = jnp.transpose(x_in, (0, 1, 5, 2, 6, 3, 7, 4)).reshape(b, d * p1, h * p2, w * p3, c_sub)
        num_repeat = prod // reduction
        if num_repeat > 1:
            x_in = jnp.tile(x_in, (1, 1, 1, 1, num_repeat))
        if p1 == 2:
            x_in = x_in[:, 1:, :, :, :]
    else:
        x_in = None

    if "conv_w_i8" in p:
        y = causal_conv3d_w8a8_ndhwc(
            x,
            p["conv_w_i8"],
            p["conv_w_sc"],
            p.get("conv_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    else:
        y = causal_conv3d_ndhwc(
            x,
            p["conv_w"],
            p.get("conv_b"),
            causal=causal,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
    b, d, h, w, ch = y.shape
    c_out = ch // prod
    y = y.reshape(b, d, h, w, c_out, p1, p2, p3)
    y = jnp.transpose(y, (0, 1, 5, 2, 6, 3, 7, 4)).reshape(b, d * p1, h * p2, w * p3, c_out)
    if p1 == 2:
        y = y[:, 1:, :, :, :]
    if x_in is not None:
        y = y + x_in
    return y


def _quantize_conv3d_weight_i8(w_dhwio: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-output-channel symmetric INT8 quantization for ``(D, H, W, I, O)`` weights."""
    wf = w_dhwio.astype(jnp.float32)
    sc = jnp.maximum(jnp.max(jnp.abs(wf), axis=(0, 1, 2, 3)), 1e-8) / 127.0
    wi8 = jnp.clip(jnp.round(wf / sc[None, None, None, None, :]), -127.0, 127.0).astype(jnp.int8)
    return wi8, sc


def _quantize_conv3d_weight_i8_host(raw_arr: np.ndarray, st_dtype: str) -> tuple[jax.Array, jax.Array]:
    """Quantize PyTorch (O, I, D, H, W) weight to DHWIO INT8 on host CPU before H2D upload."""
    wf = np.transpose(raw_to_f32_np(raw_arr, st_dtype), (2, 3, 4, 1, 0))
    sc = np.maximum(np.max(np.abs(wf), axis=(0, 1, 2, 3)), 1e-8) / 127.0
    wi8 = np.clip(np.round(wf / sc[None, None, None, None, :]), -127.0, 127.0).astype(np.int8)
    return jnp.asarray(wi8, dtype=jnp.int8), jnp.asarray(sc, dtype=jnp.float32)


def _extract_resnet_params(
    raw: dict[str, tuple[np.ndarray, str]],
    prefix: str,
    dtype: jnp.dtype,
    *,
    quantize_w8a8: bool = False,
) -> dict[str, Any]:
    if quantize_w8a8:
        w1_i8, w1_sc = _quantize_conv3d_weight_i8_host(*raw[f"{prefix}.conv1.conv.weight"])
        w2_i8, w2_sc = _quantize_conv3d_weight_i8_host(*raw[f"{prefix}.conv2.conv.weight"])
        out: dict[str, Any] = {
            "conv1_w_i8": w1_i8,
            "conv1_w_sc": w1_sc,
            "conv2_w_i8": w2_i8,
            "conv2_w_sc": w2_sc,
        }
    else:
        w1 = _oidhw_to_dhwio(raw_to_jax(*raw[f"{prefix}.conv1.conv.weight"], dtype))
        w2 = _oidhw_to_dhwio(raw_to_jax(*raw[f"{prefix}.conv2.conv.weight"], dtype))
        out = {
            "conv1_w": w1,
            "conv2_w": w2,
        }
    if f"{prefix}.conv1.conv.bias" in raw:
        out["conv1_b"] = raw_to_jax(*raw[f"{prefix}.conv1.conv.bias"], dtype)
    if f"{prefix}.conv2.conv.bias" in raw:
        out["conv2_b"] = raw_to_jax(*raw[f"{prefix}.conv2.conv.bias"], dtype)
    for nname in ("norm1", "norm2"):
        if f"{prefix}.{nname}.weight" in raw:
            out[nname] = {
                "weight": raw_to_jax(*raw[f"{prefix}.{nname}.weight"], dtype),
                "bias": raw_to_jax(*raw[f"{prefix}.{nname}.bias"], dtype),
            }
    if f"{prefix}.conv_shortcut.weight" in raw:
        out["shortcut_w"] = _oidhw_to_dhwio(raw_to_jax(*raw[f"{prefix}.conv_shortcut.weight"], dtype))
        if f"{prefix}.conv_shortcut.bias" in raw:
            out["shortcut_b"] = raw_to_jax(*raw[f"{prefix}.conv_shortcut.bias"], dtype)
        out["norm3_w"] = raw_to_jax(*raw[f"{prefix}.norm3.weight"], dtype)
        out["norm3_b"] = raw_to_jax(*raw[f"{prefix}.norm3.bias"], dtype)
    return out


def _can_stack_res_blocks(res_list: list[dict[str, Any]]) -> bool:
    """Return True when a res_x stage has >=2 structurally identical ResBlocks safe for jax.lax.scan."""
    if len(res_list) <= 1:
        return False
    first_leaves, first_treedef = jax.tree_util.tree_flatten(res_list[0])
    first_sig = [(a.shape, a.dtype) for a in first_leaves]
    for blk in res_list[1:]:
        leaves, treedef = jax.tree_util.tree_flatten(blk)
        if treedef != first_treedef or [(a.shape, a.dtype) for a in leaves] != first_sig:
            return False
    return True


def _pack_res_x_stage(res_list: list[dict[str, Any]]) -> dict[str, Any]:
    if _can_stack_res_blocks(res_list):
        stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *res_list)
        return {"res_blocks_stacked": stacked}
    return {"res_blocks": res_list}


_STRIDES = {
    "compress_space": (1, 2, 2),
    "compress_time": (2, 1, 1),
    "compress_all": (2, 2, 2),
    "compress_all_x_y": (2, 2, 2),
}


def load_ltx_vae_params(
    vae_path: Path,
    dtype: jnp.dtype = jnp.bfloat16,
    *,
    quant_mode: QuantMode = "w8a16",
) -> tuple[LtxVaeConfig, dict[str, Any]]:
    """Load ``ltx-vae.safetensors`` directly into NDHWC/DHWIO JAX PyTrees.

    When ``quant_mode == "w8a8"`` (unless ``KUKKIRI_VAE_BF16=1``), ResBlock 3D
    convolutions use native INT8xINT8 -> INT32 accumulation (keeping encoder
    stage 0 at pixel resolution in BF16 for >50 dB parity while cutting ~70 ms/clip
    on TPU v6e).
    """
    raw, meta = read_safetensors_numpy(Path(vae_path), mmap=True)
    cfg = LtxVaeConfig.from_metadata(meta)
    use_w8a8 = quant_mode == "w8a8" and os.environ.get("KUKKIRI_VAE_BF16") != "1"

    # Keep per-channel latent normalization stats in FP32 to avoid BF16 scale/offset drift
    stats = {
        "mean": raw_to_jax(*raw["per_channel_statistics.mean-of-means"], jnp.float32),
        "std": raw_to_jax(*raw["per_channel_statistics.std-of-means"], jnp.float32),
    }

    # --- Encoder ---
    enc_blocks_params: list[dict[str, Any]] = []
    for idx, (bname, bcfg) in enumerate(cfg.encoder_blocks):
        bp = f"encoder.down_blocks.{idx}"
        if bname == "res_x":
            nl = int(bcfg["num_layers"])
            # Keep the pixel-entry res_x stage (idx == 0, C=128) in BF16 so encoder
            # roundtrip stays >54 dB PSNR; quantize deeper stages (C >= 256).
            q_enc_res = use_w8a8 and idx > 0
            res_list = [
                _extract_resnet_params(raw, f"{bp}.res_blocks.{j}", dtype, quantize_w8a8=q_enc_res)
                for j in range(nl)
            ]
            enc_blocks_params.append(_pack_res_x_stage(res_list))
        elif bname == "res_x_y":
            enc_blocks_params.append({"res": _extract_resnet_params(raw, bp, dtype)})
        elif bname in ("compress_space_res", "compress_time_res", "compress_all_res"):
            if use_w8a8:
                wi8, wsc = _quantize_conv3d_weight_i8_host(*raw[f"{bp}.conv.conv.weight"])
                entry = {"conv_w_i8": wi8, "conv_w_sc": wsc}
            else:
                entry = {
                    "conv_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{bp}.conv.conv.weight"], dtype)),
                }
            if f"{bp}.conv.conv.bias" in raw:
                entry["conv_b"] = raw_to_jax(*raw[f"{bp}.conv.conv.bias"], dtype)
            enc_blocks_params.append(entry)
        elif bname in _STRIDES:
            if use_w8a8:
                wi8, wsc = _quantize_conv3d_weight_i8_host(*raw[f"{bp}.conv.weight"])
                entry = {"conv_w_i8": wi8, "conv_w_sc": wsc}
            else:
                entry = {
                    "conv_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{bp}.conv.weight"], dtype)),
                }
            if f"{bp}.conv.bias" in raw:
                entry["conv_b"] = raw_to_jax(*raw[f"{bp}.conv.bias"], dtype)
            enc_blocks_params.append(entry)
        else:
            raise ValueError(f"Unsupported encoder block: {bname}")

    enc: dict[str, Any] = {
        "conv_in_w": _oidhw_to_dhwio(raw_to_jax(*raw["encoder.conv_in.conv.weight"], dtype)),
        "conv_in_b": raw_to_jax(*raw["encoder.conv_in.conv.bias"], dtype),
        "blocks": enc_blocks_params,
        "conv_out_w": _oidhw_to_dhwio(raw_to_jax(*raw["encoder.conv_out.conv.weight"], dtype)),
        "conv_out_b": raw_to_jax(*raw["encoder.conv_out.conv.bias"], dtype),
    }
    if "encoder.conv_norm_out.weight" in raw:
        enc["conv_norm_out"] = {
            "weight": raw_to_jax(*raw["encoder.conv_norm_out.weight"], dtype),
            "bias": raw_to_jax(*raw["encoder.conv_norm_out.bias"], dtype),
        }

    # --- Decoder (reversed block order matches ConvVideoDecoder) ---
    dec_blocks_params: list[dict[str, Any]] = []
    for idx, (bname, bcfg) in enumerate(reversed(cfg.decoder_blocks)):
        bp = f"decoder.up_blocks.{idx}"
        if bname == "res_x":
            nl = int(bcfg["num_layers"])
            res_list = [
                _extract_resnet_params(raw, f"{bp}.res_blocks.{j}", dtype, quantize_w8a8=use_w8a8)
                for j in range(nl)
            ]
            dec_blocks_params.append(_pack_res_x_stage(res_list))
        elif bname == "res_x_y":
            dec_blocks_params.append({"res": _extract_resnet_params(raw, bp, dtype)})
        elif bname in ("compress_time", "compress_space", "compress_all"):
            if use_w8a8:
                wi8, wsc = _quantize_conv3d_weight_i8_host(*raw[f"{bp}.conv.conv.weight"])
                entry = {"conv_w_i8": wi8, "conv_w_sc": wsc}
            else:
                entry = {
                    "conv_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{bp}.conv.conv.weight"], dtype)),
                }
            if f"{bp}.conv.conv.bias" in raw:
                entry["conv_b"] = raw_to_jax(*raw[f"{bp}.conv.conv.bias"], dtype)
            dec_blocks_params.append(entry)
        else:
            raise ValueError(f"Unsupported decoder block: {bname}")

    dec: dict[str, Any] = {
        "conv_in_w": _oidhw_to_dhwio(raw_to_jax(*raw["decoder.conv_in.conv.weight"], dtype)),
        "conv_in_b": raw_to_jax(*raw["decoder.conv_in.conv.bias"], dtype),
        "blocks": dec_blocks_params,
        "conv_out_w": _oidhw_to_dhwio(raw_to_jax(*raw["decoder.conv_out.conv.weight"], dtype)),
        "conv_out_b": raw_to_jax(*raw["decoder.conv_out.conv.bias"], dtype),
    }
    if "decoder.conv_norm_out.weight" in raw:
        dec["conv_norm_out"] = {
            "weight": raw_to_jax(*raw["decoder.conv_norm_out.weight"], dtype),
            "bias": raw_to_jax(*raw["decoder.conv_norm_out.bias"], dtype),
        }

    return cfg, {"stats": stats, "encoder": enc, "decoder": dec}


def vae_encode_ndhwc(
    video_ndhwc: jax.Array,
    params: dict[str, Any],
    cfg: LtxVaeConfig,
    *,
    prepatched: bool = False,
) -> jax.Array:
    """Encode RGB video ``(B, F, H, W, 3)`` in ``[-1, 1]`` -> normalized latents ``(B, F', H', W', 128)``."""
    enc = params["encoder"]
    x = video_ndhwc if prepatched else _patchify_ndhwc(video_ndhwc, cfg.patch_size)
    x = causal_conv3d_ndhwc(
        x,
        enc["conv_in_w"],
        enc.get("conv_in_b"),
        causal=True,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    # Block types, reshape sizes and booleans are static configuration. Only
    # tensors belong in the dynamic PyTree passed to jax.jit.
    for (btype, _), blk in zip(cfg.encoder_blocks, enc["blocks"], strict=True):
        if btype == "res_x":
            if "res_blocks_stacked" in blk:
                x, _ = jax.lax.scan(
                    lambda h, rp: (_resnet_block_3d(h, rp, cfg, causal=True), None),
                    x,
                    blk["res_blocks_stacked"],
                )
            else:
                for rp in blk["res_blocks"]:
                    x = _resnet_block_3d(x, rp, cfg, causal=True)
        elif btype == "res_x_y":
            x = _resnet_block_3d(x, blk["res"], cfg, causal=True)
        elif btype.endswith("_res"):
            stride = _STRIDES[btype.removesuffix("_res")]
            c_conv = blk["conv_w_i8"].shape[-1] if "conv_w_i8" in blk else blk["conv_w"].shape[-1]
            group_size = x.shape[-1] // c_conv
            x = _space_to_depth_downsample(x, blk, stride, group_size, cfg)
        elif "conv_w_i8" in blk:
            x = causal_conv3d_w8a8_ndhwc(
                x,
                blk["conv_w_i8"],
                blk["conv_w_sc"],
                blk.get("conv_b"),
                stride=_STRIDES[btype],
                causal=True,
                spatial_padding_mode=cfg.spatial_padding_mode,
            )
        else:
            x = causal_conv3d_ndhwc(
                x,
                blk["conv_w"],
                blk.get("conv_b"),
                stride=_STRIDES[btype],
                causal=True,
                spatial_padding_mode=cfg.spatial_padding_mode,
            )
    x = _norm_ndhwc(x, enc.get("conv_norm_out"), cfg)
    x = silu(x)
    x = causal_conv3d_ndhwc(
        x,
        enc["conv_out_w"],
        enc.get("conv_out_b"),
        causal=True,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    means = x[..., : cfg.latent_channels]
    mean = params["stats"]["mean"].astype(jnp.float32)
    std = params["stats"]["std"].astype(jnp.float32)
    return ((means.astype(jnp.float32) - mean) / std).astype(means.dtype)


def vae_decode_ndhwc(
    latents_ndhwc: jax.Array,
    params: dict[str, Any],
    cfg: LtxVaeConfig,
    *,
    unpatchify: bool = True,
) -> jax.Array:
    """Decode normalized latents ``(B, F', H', W', 128)`` -> RGB video ``(B, F, H, W, 3)`` in ``[-1, 1]``."""
    dec = params["decoder"]
    causal = cfg.causal_decoder
    mean = params["stats"]["mean"].astype(jnp.float32)
    std = params["stats"]["std"].astype(jnp.float32)
    x = (latents_ndhwc.astype(jnp.float32) * std + mean).astype(latents_ndhwc.dtype)
    x = causal_conv3d_ndhwc(
        x,
        dec["conv_in_w"],
        dec.get("conv_in_b"),
        causal=causal,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    for (btype, options), blk in zip(reversed(cfg.decoder_blocks), dec["blocks"], strict=True):
        if btype == "res_x":
            if "res_blocks_stacked" in blk:
                x, _ = jax.lax.scan(
                    lambda h, rp: (_resnet_block_3d(h, rp, cfg, causal=causal), None),
                    x,
                    blk["res_blocks_stacked"],
                )
            else:
                for rp in blk["res_blocks"]:
                    x = _resnet_block_3d(x, rp, cfg, causal=causal)
        elif btype == "res_x_y":
            x = _resnet_block_3d(x, blk["res"], cfg, causal=causal)
        else:
            x = _depth_to_space_upsample(
                x,
                blk,
                _STRIDES[btype],
                bool(options.get("residual", False)),
                int(options.get("multiplier", 1)),
                cfg,
                causal=causal,
            )
    x = _norm_ndhwc(x, dec.get("conv_norm_out"), cfg)
    x = silu(x)
    x = causal_conv3d_ndhwc(
        x,
        dec["conv_out_w"],
        dec.get("conv_out_b"),
        causal=causal,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    return _unpatchify_ndhwc(x, cfg.patch_size) if unpatchify else x



def _tile_plan(frames: int, tile: int, overlap: int, scale: int):
    """Map latent starts to output offsets and fades, including a shifted final tile."""
    tile = min(frames, max(3, tile))
    step = max(1, tile - max(2, overlap))
    starts = list(range(0, frames - tile + 1, step))
    if starts[-1] != frames - tile:
        starts.append(frames - tile)
    length = (tile - 1) * scale + 1
    for i, start in enumerate(starts):
        ramp = np.ones(length, np.float32)
        if i:
            # The first latent only saw one frame. Leave that sample entirely
            # to the preceding tile and fade into the new context.
            left = length - (start - starts[i - 1]) * scale
            ramp[:left] = np.linspace(0, 1, left, endpoint=False, dtype=np.float32)
        take = length
        if i + 1 < len(starts):
            take = (starts[i + 1] - start) * scale
            right = np.linspace(1, 0, length - take, endpoint=False, dtype=np.float32)
            ramp[take:] = np.minimum(ramp[take:], right)
        yield start, tile, take, ramp


def _to_bgr_u8(rgb):
    return jnp.clip((rgb + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(jnp.uint8)[..., ::-1]


@partial(jax.jit, static_argnames=("take", "bgr_u8"))
def _blend_tile(tile, ramp, carry, *, take: int, bgr_u8: bool):
    """Finalize the prefix once. Only unfinished overlap stays in FP32."""
    weights = ramp[None, :, None, None, None]
    accum = tile.astype(jnp.float32) * weights
    if carry is not None:
        prev, prev_weights = carry
        n = prev.shape[1]
        accum = accum.at[:, :n].add(prev)
        weights = weights.at[:, :n].add(prev_weights)
    prefix = accum[:, :take] / jnp.maximum(weights[:, :take], 1e-6)
    remaining = (accum[:, take:], weights[:, take:]) if take < tile.shape[1] else None
    if bgr_u8:
        return _to_bgr_u8(prefix), remaining, jnp.all(jnp.isfinite(prefix))
    return prefix.astype(tile.dtype), remaining, None


class JaxLtxVae:
    """Compiled JAX wrapper for LTX-2.5 3D Video VAE with optional temporal tiling."""

    def __init__(
        self,
        vae_path: Path,
        dtype: jnp.dtype = jnp.bfloat16,
        *,
        quant_mode: QuantMode = "w8a16",
    ) -> None:
        self.cfg, self.params = load_ltx_vae_params(vae_path, dtype=dtype, quant_mode=quant_mode)
        self.dtype = dtype
        self.quant_mode = quant_mode
        self._encode_jit = jax.jit(lambda v, p: vae_encode_ndhwc(v, p, self.cfg))
        self._decode_jit = jax.jit(lambda z, p: vae_decode_ndhwc(z, p, self.cfg))
        self._encode_bgr_u8_jit = jax.jit(self._encode_bgr_u8_fn)
        self._decode_bgr_u8_jit = jax.jit(self._decode_bgr_u8_fn)

    def _encode_bgr_u8_fn(self, video_bgr_u8: jax.Array, params: dict[str, Any]) -> jax.Array:
        # Patchify in uint8 (4x smaller transpose HBM traffic than FP32) before [-1, 1] scaling.
        x_u8_patched = _patchify_ndhwc(video_bgr_u8[..., ::-1], self.cfg.patch_size)
        x_rgb = (x_u8_patched.astype(jnp.float32) * (1.0 / 127.5) - 1.0).astype(self.dtype)
        return vae_encode_ndhwc(x_rgb, params, self.cfg, prepatched=True)

    def _decode_bgr_u8_fn(self, latents_ndhwc: jax.Array, params: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
        # Quantize to uint8 + check finiteness BEFORE unpatchifying so the spatial transpose moves
        # uint8 (76 MB at 97x512x512) instead of FP32 (305 MB), and flatten (W, 3) so XLA emits
        # C-contiguous HWC bytes without a CPU CHW->HWC transpose.
        x_patched = vae_decode_ndhwc(
            latents_ndhwc.astype(self.dtype), params, self.cfg, unpatchify=False
        ).astype(jnp.float32)
        is_finite = jnp.all(jnp.isfinite(x_patched))
        p = self.cfg.patch_size
        if p == 1:
            u8 = _to_bgr_u8(x_patched)
            b, f, h, w, c = u8.shape
            return u8.reshape(b, f, h, w * c), is_finite
        u8_p = jnp.clip((x_patched + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(jnp.uint8)
        b, f, h, w, ch = u8_p.shape
        c = ch // (p * p)
        u8_bgr = u8_p.reshape(b, f, h, w, c, p, p)[..., ::-1, :, :]
        u8_flat = jnp.transpose(u8_bgr, (0, 1, 2, 6, 3, 5, 4)).reshape(b, f, h * p, w * p * c)
        return u8_flat, is_finite

    def encode(self, video_ndhwc: jax.Array, temporal_tile_frames: int = 0) -> jax.Array:
        """Encode ``(B, F, H, W, 3)`` video in ``[-1, 1]`` into ``(B, F', H', W', 128)`` latents."""
        x = video_ndhwc.astype(self.dtype)
        f = x.shape[1]
        if temporal_tile_frames <= 0 or f <= temporal_tile_frames:
            return self._encode_jit(x, self.params)
        return self._tiled_encode_temporal(x, tile_frames=temporal_tile_frames, overlap_frames=16)

    def encode_bgr_u8(self, video_bgr_u8: np.ndarray | jax.Array, temporal_tile_frames: int = 0) -> jax.Array:
        """Encode ``(B, F, H, W, 3)`` BGR uint8 video directly on TPU without FP32 host transfer."""
        f = int(video_bgr_u8.shape[1])
        if temporal_tile_frames <= 0 or f <= temporal_tile_frames:
            return self._encode_bgr_u8_jit(jnp.asarray(video_bgr_u8, dtype=jnp.uint8), self.params)
        return self._tiled_encode_temporal(
            video_bgr_u8,
            tile_frames=temporal_tile_frames,
            overlap_frames=16,
            is_bgr_u8=True,
        )

    def decode(self, latents_ndhwc: jax.Array, temporal_tile_latents: int = 0) -> jax.Array:
        """Decode ``(B, F', H', W', 128)`` latents into ``(B, F, H, W, 3)`` RGB video in ``[0, 1]``."""
        z = latents_ndhwc.astype(self.dtype)
        f_lat = z.shape[1]
        if temporal_tile_latents <= 0 or f_lat <= temporal_tile_latents:
            vid = self._decode_jit(z, self.params)
        else:
            vid = self._tiled_decode_temporal(z, tile_latents=temporal_tile_latents, overlap_latents=2)
        return (vid.astype(jnp.float32) + 1.0) * 0.5

    def decode_bgr_u8_async(
        self,
        latents_ndhwc: jax.Array,
        temporal_tile_latents: int = 0,
    ):
        """Launch BGR uint8 decode on TPU without blocking host; finish with ``finish_decode_bgr_u8``."""
        z = latents_ndhwc.astype(self.dtype)
        f_lat = z.shape[1]
        if temporal_tile_latents <= 0 or f_lat <= temporal_tile_latents:
            bgr_flat, is_finite = self._decode_bgr_u8_jit(z, self.params)
            return ("flat", bgr_flat, is_finite)
        arr, ok = self._tiled_decode_temporal(z, temporal_tile_latents, overlap_latents=2, bgr_u8=True)
        return ("ready", arr, ok)

    @staticmethod
    def finish_decode_bgr_u8(handle) -> tuple[np.ndarray, bool]:
        """Complete an async handle returned by ``decode_bgr_u8_async`` into C-contiguous BGR uint8."""
        kind, payload, ok_val = handle
        if kind == "ready":
            return payload, bool(ok_val)
        bgr_flat, is_finite = jax.device_get((payload, ok_val))
        arr = np.asarray(bgr_flat, dtype=np.uint8)
        b, f, h, wc = arr.shape
        return arr.reshape(b, f, h, wc // 3, 3), bool(is_finite)

    def decode_bgr_u8(
        self,
        latents_ndhwc: jax.Array,
        temporal_tile_latents: int = 0,
    ) -> tuple[np.ndarray, bool]:
        """Decode ``(B, F', H', W', 128)`` latents directly into C-contiguous ``(B, F, H, W, 3)`` BGR uint8 + finiteness flag."""
        return self.finish_decode_bgr_u8(
            self.decode_bgr_u8_async(latents_ndhwc, temporal_tile_latents=temporal_tile_latents)
        )

    def _tiled_encode_temporal(
        self,
        x: np.ndarray | jax.Array,
        tile_frames: int,
        overlap_frames: int,
        *,
        is_bgr_u8: bool = False,
    ) -> jax.Array:
        # Upload once. Overlapping input frames and all latent tiles stay on device.
        x = jnp.asarray(x, dtype=jnp.uint8 if is_bgr_u8 else self.dtype)
        encode = self._encode_bgr_u8_jit if is_bgr_u8 else self._encode_jit
        plan = _tile_plan((x.shape[1] - 1) // 8 + 1, (tile_frames + 7) // 8, overlap_frames // 8, 1)
        chunks, carry = [], None
        for start, tile, take, ramp in plan:
            # Independent causal tiles must have 8*k+1 frames, starting at 8*start.
            frames = jax.lax.dynamic_slice_in_dim(x, np.int32(8 * start), (tile - 1) * 8 + 1, axis=1)
            latent = encode(frames, self.params)
            prefix, carry, _ = _blend_tile(latent, ramp, carry, take=take, bgr_u8=False)
            chunks.append(prefix)
        return jnp.concatenate(chunks, axis=1)

    def _tiled_decode_temporal(
        self, z: jax.Array, tile_latents: int, overlap_latents: int, *, bgr_u8: bool = False
    ):
        plan = _tile_plan(z.shape[1], tile_latents, overlap_latents, 8)
        chunks, carry, finite = [], None, []
        for start, tile, take, ramp in plan:
            window = jax.lax.dynamic_slice_in_dim(z, np.int32(start), tile, axis=1)
            decoded = self._decode_jit(window, self.params)
            prefix, carry, ok = _blend_tile(decoded, ramp, carry, take=take, bgr_u8=bgr_u8)
            chunks.append(prefix)
            if bgr_u8:
                finite.append(ok)
        output = jnp.concatenate(chunks, axis=1)
        if not bgr_u8:
            return output
        pixels, valid = jax.device_get((output, jnp.all(jnp.stack(finite))))
        return pixels, bool(valid)
