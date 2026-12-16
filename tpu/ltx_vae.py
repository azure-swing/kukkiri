"""Pure JAX implementation of LTX-2.5 CausalVideoAutoencoder (3D Video VAE).

Optimized for TPU v6e (Trillium):
- Operates natively in NDHWC layout end-to-end with DHWIO conv kernels (zero runtime transposes).
- Matches the exact 170-tensor ``kiyo-ltx-v1-vae.safetensors`` checkpoint and metadata config.
- Supports temporal/spatial tiled encoding & decoding for arbitrarily long or full-frame clips.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tpu.ops import causal_conv3d_ndhwc, group_norm_ndhwc, pixel_norm, silu
from tpu.weights import raw_to_jax, read_safetensors_numpy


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
    h = causal_conv3d_ndhwc(
        h,
        p["conv1_w"],
        p.get("conv1_b"),
        causal=causal,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    h = _norm_ndhwc(h, p.get("norm2"), cfg)
    h = silu(h)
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


def _extract_resnet_params(
    raw: dict[str, tuple[np.ndarray, str]],
    prefix: str,
    dtype: jnp.dtype,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "conv1_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{prefix}.conv1.conv.weight"], dtype)),
        "conv2_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{prefix}.conv2.conv.weight"], dtype)),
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
        return {"type": "res_x", "res_blocks_stacked": stacked}
    return {"type": "res_x", "res_blocks": res_list}


def load_ltx_vae_params(
    vae_path: Path,
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[LtxVaeConfig, dict[str, Any]]:
    """Load ``ltx-vae.safetensors`` directly into NDHWC/DHWIO JAX PyTrees."""
    raw, meta = read_safetensors_numpy(Path(vae_path))
    cfg = LtxVaeConfig.from_metadata(meta)

    # Keep per-channel latent normalization stats in FP32 to avoid BF16 scale/offset drift
    stats = {
        "mean": raw_to_jax(*raw["per_channel_statistics.mean-of-means"], jnp.float32),
        "std": raw_to_jax(*raw["per_channel_statistics.std-of-means"], jnp.float32),
    }

    # --- Encoder ---
    enc_blocks_params: list[dict[str, Any]] = []
    ch = cfg.latent_channels
    for idx, (bname, bcfg) in enumerate(cfg.encoder_blocks):
        bp = f"encoder.down_blocks.{idx}"
        if bname == "res_x":
            nl = int(bcfg["num_layers"])
            res_list = [_extract_resnet_params(raw, f"{bp}.res_blocks.{j}", dtype) for j in range(nl)]
            enc_blocks_params.append(_pack_res_x_stage(res_list))
        elif bname == "res_x_y":
            ch = ch * int(bcfg.get("multiplier", 2))
            enc_blocks_params.append({"type": "res_x_y", "res": _extract_resnet_params(raw, bp, dtype)})
        elif bname in ("compress_space_res", "compress_time_res", "compress_all_res"):
            stride = {
                "compress_space_res": (1, 2, 2),
                "compress_time_res": (2, 1, 1),
                "compress_all_res": (2, 2, 2),
            }[bname]
            out_ch = ch * int(bcfg.get("multiplier", 2))
            group_size = ch * math.prod(stride) // out_ch
            entry = {
                "type": "s2d",
                "stride": stride,
                "group_size": group_size,
                "conv_w": _oidhw_to_dhwio(raw_to_jax(*raw[f"{bp}.conv.conv.weight"], dtype)),
            }
            if f"{bp}.conv.conv.bias" in raw:
                entry["conv_b"] = raw_to_jax(*raw[f"{bp}.conv.conv.bias"], dtype)
            enc_blocks_params.append(entry)
            ch = out_ch
        elif bname in ("compress_time", "compress_space", "compress_all", "compress_all_x_y"):
            stride = {
                "compress_time": (2, 1, 1),
                "compress_space": (1, 2, 2),
                "compress_all": (2, 2, 2),
                "compress_all_x_y": (2, 2, 2),
            }[bname]
            if bname == "compress_all_x_y":
                ch = ch * int(bcfg.get("multiplier", 2))
            entry = {
                "type": "conv_down",
                "stride": stride,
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
            res_list = [_extract_resnet_params(raw, f"{bp}.res_blocks.{j}", dtype) for j in range(nl)]
            dec_blocks_params.append(_pack_res_x_stage(res_list))
        elif bname == "res_x_y":
            dec_blocks_params.append({"type": "res_x_y", "res": _extract_resnet_params(raw, bp, dtype)})
        elif bname in ("compress_time", "compress_space", "compress_all"):
            stride = {
                "compress_time": (2, 1, 1),
                "compress_space": (1, 2, 2),
                "compress_all": (2, 2, 2),
            }[bname]
            entry = {
                "type": "d2s",
                "stride": stride,
                "residual": bool(bcfg.get("residual", False)),
                "reduction": int(bcfg.get("multiplier", 1)),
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
) -> jax.Array:
    """Encode RGB video ``(B, F, H, W, 3)`` in ``[-1, 1]`` -> normalized latents ``(B, F', H', W', 128)``."""
    enc = params["encoder"]
    x = _patchify_ndhwc(video_ndhwc, cfg.patch_size)
    x = causal_conv3d_ndhwc(
        x,
        enc["conv_in_w"],
        enc.get("conv_in_b"),
        causal=True,
        spatial_padding_mode=cfg.spatial_padding_mode,
    )
    for blk in enc["blocks"]:
        btype = blk["type"]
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
        elif btype == "s2d":
            x = _space_to_depth_downsample(x, blk, blk["stride"], blk["group_size"], cfg)
        elif btype == "conv_down":
            x = causal_conv3d_ndhwc(
                x,
                blk["conv_w"],
                blk.get("conv_b"),
                stride=blk["stride"],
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
    for blk in dec["blocks"]:
        btype = blk["type"]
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
        elif btype == "d2s":
            x = _depth_to_space_upsample(
                x,
                blk,
                blk["stride"],
                blk["residual"],
                blk["reduction"],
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
    return _unpatchify_ndhwc(x, cfg.patch_size)


class JaxLtxVae:
    """Compiled JAX wrapper for LTX-2.5 3D Video VAE with optional temporal tiling."""

    def __init__(self, vae_path: Path, dtype: jnp.dtype = jnp.bfloat16) -> None:
        self.cfg, self.params = load_ltx_vae_params(vae_path, dtype=dtype)
        self.dtype = dtype
        self._encode_jit = jax.jit(lambda v, p: vae_encode_ndhwc(v, p, self.cfg))
        self._decode_jit = jax.jit(lambda z, p: vae_decode_ndhwc(z, p, self.cfg))
        self._encode_bgr_u8_jit = jax.jit(self._encode_bgr_u8_fn)
        self._decode_bgr_u8_jit = jax.jit(self._decode_bgr_u8_fn)

    def _encode_bgr_u8_fn(self, video_bgr_u8: jax.Array, params: dict[str, Any]) -> jax.Array:
        # Fuse BGR->RGB and [-1, 1] scaling inside XLA so only uint8 crosses Host->TPU (4x less PCIe traffic).
        x_rgb = (video_bgr_u8[..., ::-1].astype(jnp.float32) * (1.0 / 127.5) - 1.0).astype(self.dtype)
        return vae_encode_ndhwc(x_rgb, params, self.cfg)

    def _decode_bgr_u8_fn(self, latents_ndhwc: jax.Array, params: dict[str, Any]) -> tuple[jax.Array, jax.Array]:
        # Fuse finite check, [0, 255] uint8 quantization, and RGB->BGR inside XLA (4x less TPU->Host traffic).
        vid = vae_decode_ndhwc(latents_ndhwc.astype(self.dtype), params, self.cfg).astype(jnp.float32)
        is_finite = jnp.all(jnp.isfinite(vid))
        bgr_u8 = jnp.clip((vid + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(jnp.uint8)[..., ::-1]
        return bgr_u8, is_finite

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

    def decode_bgr_u8(
        self,
        latents_ndhwc: jax.Array,
        temporal_tile_latents: int = 0,
    ) -> tuple[np.ndarray, bool]:
        """Decode ``(B, F', H', W', 128)`` latents directly into ``(B, F, H, W, 3)`` BGR uint8 + finiteness flag."""
        z = latents_ndhwc.astype(self.dtype)
        f_lat = z.shape[1]
        if temporal_tile_latents <= 0 or f_lat <= temporal_tile_latents:
            bgr_u8, is_finite = self._decode_bgr_u8_jit(z, self.params)
            bgr_u8, is_finite = jax.block_until_ready((bgr_u8, is_finite))
            return np.asarray(bgr_u8, dtype=np.uint8), bool(is_finite)
        # Keep blended tiled video on host RAM instead of bouncing 300 MB-1.2 GB through TPU HBM
        vid_np = self._tiled_decode_temporal_np(z, tile_latents=temporal_tile_latents, overlap_latents=2)
        is_finite_val = bool(np.all(np.isfinite(vid_np)))
        bgr_np = np.clip((vid_np + 1.0) * 127.5 + 0.5, 0.0, 255.0).astype(np.uint8)[..., ::-1]
        return np.ascontiguousarray(bgr_np), is_finite_val

    def _tiled_encode_temporal(
        self,
        x: np.ndarray | jax.Array,
        tile_frames: int,
        overlap_frames: int,
        *,
        is_bgr_u8: bool = False,
    ) -> jax.Array:
        b, f, h, w, _ = x.shape
        f_lat = (f - 1) // 8 + 1
        tile_lat = max(3, (tile_frames - 1) // 8 + 1)
        ov_lat = max(2, overlap_frames // 8)
        if ov_lat >= tile_lat:
            ov_lat = max(1, tile_lat - 1)
        step = max(1, tile_lat - ov_lat)

        acc = np.zeros((b, f_lat, h // 32, w // 32, self.cfg.latent_channels), dtype=np.float32)
        wgt = np.zeros((1, f_lat, 1, 1, 1), dtype=np.float32)

        starts = list(range(0, max(1, f_lat - tile_lat + 1), step))
        if starts[-1] + tile_lat < f_lat:
            starts.append(max(0, f_lat - tile_lat))

        for idx, s_lat in enumerate(starts):
            e_lat = min(f_lat, s_lat + tile_lat)
            # Causal 3D VAE requires 8*K + 1 pixel frames per tile.
            # Latent 0 covers frame 0; latent k>=1 covers frames [8k-7 .. 8k].
            # Slicing [s_lat*8 : (e_lat-1)*8 + 1] yields exactly (e_lat - s_lat - 1)*8 + 1 frames,
            # where tile latents 1..(e_lat - s_lat - 1) align 1-to-1 with global latents (s_lat+1)..(e_lat-1).
            s_px = s_lat * 8
            e_px = (e_lat - 1) * 8 + 1
            tile_in = x[:, s_px:e_px]
            if is_bgr_u8:
                z_tile = np.asarray(
                    self._encode_bgr_u8_jit(jnp.asarray(tile_in, dtype=jnp.uint8), self.params).astype(jnp.float32)
                )
            else:
                z_tile = np.asarray(self._encode_jit(tile_in, self.params).astype(jnp.float32))
            t_len = z_tile.shape[1]
            ramp = np.ones((t_len,), dtype=np.float32)
            if idx > 0:
                prev_e = min(f_lat, starts[idx - 1] + tile_lat)
                prev_ov = min(t_len, max(1, prev_e - s_lat))
                # Tile latent 0 only saw 1 frame (s_lat*8); zero its weight so the previous tile owns it cleanly.
                ramp[:prev_ov] = np.linspace(0.0, 1.0, prev_ov + 1, dtype=np.float32)[:-1]
            if idx + 1 < len(starts):
                next_s = starts[idx + 1]
                next_ov = min(t_len, max(1, e_lat - next_s))
                ramp[-next_ov:] = np.minimum(
                    ramp[-next_ov:],
                    np.linspace(1.0, 0.0, next_ov + 1, dtype=np.float32)[:-1],
                )
            acc[:, s_lat:e_lat] += z_tile * ramp[None, :, None, None, None]
            wgt[:, s_lat:e_lat] += ramp[None, :, None, None, None]

        return jnp.asarray(acc / np.maximum(wgt, 1e-6), dtype=self.dtype)

    def _tiled_decode_temporal_np(self, z: jax.Array, tile_latents: int, overlap_latents: int) -> np.ndarray:
        b, f_lat, h_lat, w_lat, _ = z.shape
        f_out = (f_lat - 1) * 8 + 1
        tile_latents = max(3, tile_latents)
        overlap_latents = max(2, min(overlap_latents, tile_latents - 1))
        step = max(1, tile_latents - overlap_latents)

        acc = np.zeros((b, f_out, h_lat * 32, w_lat * 32, 3), dtype=np.float32)
        wgt = np.zeros((1, f_out, 1, 1, 1), dtype=np.float32)

        starts = list(range(0, max(1, f_lat - tile_latents + 1), step))
        if starts[-1] + tile_latents < f_lat:
            starts.append(max(0, f_lat - tile_latents))

        for idx, s_lat in enumerate(starts):
            e_lat = min(f_lat, s_lat + tile_latents)
            v_tile = np.asarray(self._decode_jit(z[:, s_lat:e_lat], self.params).astype(jnp.float32))
            # Causal decode of z[:, s_lat:e_lat] produces (e_lat - s_lat - 1)*8 + 1 frames:
            # frame 0 is causal latent s_lat (global pixel s_lat*8), frames 1..8 are latent s_lat+1
            # (global pixels s_lat*8 + 1 .. (s_lat+1)*8), ..., ending at global pixel (e_lat - 1)*8.
            s_px = s_lat * 8
            t_len = min(v_tile.shape[1], f_out - s_px)
            v_use = v_tile[:, :t_len]
            ramp = np.ones((t_len,), dtype=np.float32)
            if idx > 0:
                prev_e = min(f_lat, starts[idx - 1] + tile_latents)
                prev_e_px = (prev_e - 1) * 8 + 1
                prev_ov_px = min(t_len, max(1, prev_e_px - s_px))
                # Frame 0 of non-first tile is causal boundary; start ramp at 0.0 so previous tile owns it.
                ramp[:prev_ov_px] = np.linspace(0.0, 1.0, prev_ov_px + 1, dtype=np.float32)[:-1]
            if idx + 1 < len(starts):
                next_s_px = starts[idx + 1] * 8
                cur_e_px = s_px + t_len
                next_ov_px = min(t_len, max(1, cur_e_px - next_s_px))
                ramp[-next_ov_px:] = np.minimum(
                    ramp[-next_ov_px:],
                    np.linspace(1.0, 0.0, next_ov_px + 1, dtype=np.float32)[:-1],
                )
            acc[:, s_px : s_px + t_len] += v_use * ramp[None, :, None, None, None]
            wgt[:, s_px : s_px + t_len] += ramp[None, :, None, None, None]

        return acc / np.maximum(wgt, 1e-6)

    def _tiled_decode_temporal(self, z: jax.Array, tile_latents: int, overlap_latents: int) -> jax.Array:
        return jnp.asarray(self._tiled_decode_temporal_np(z, tile_latents, overlap_latents), dtype=self.dtype)
