"""Pure JAX implementation of BasicVSR++ (kiyo-v4) for Google TPU.

Key TPU optimizations:
- Pure JAX modulated deformable convolution (DCNv2, 16 deform groups) matching
  ``torchvision.ops.deform_conv2d`` with zero PyTorch / CUDA dependency.
- Double ``jax.lax.scan`` (across temporal frames AND across identical ResidualBlockNoBN
  layers) to prevent XLA graph unrolling blowup over 96-frame clips.
- Native NHWC layout throughout + static frame-count bucketing (16 / 32 / 64 / 96).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from kukkiri.constants import RESTORE_CROP_SIZE
from kukkiri.geometry import CLIP
from kukkiri.weights import restorer_weights
from tpu.ops import (
    avg_pool2d_nhwc,
    conv2d_nhwc,
    deform_conv2d_nhwc,
    grid_sample_nhwc,
    leaky_relu,
    resize_bilinear_align_corners_nhwc,
    resize_nhwc,
)
from tpu.runtime import DEFAULT_VSR_FRAME_BUCKETS, preferred_compute_dtype, select_bucket
from tpu.weights import raw_to_jax, read_safetensors_numpy

logger = logging.getLogger(__name__)

BRANCHES = ("backward_1", "forward_1", "backward_2", "forward_2")


def _oihw_to_hwio(w: jax.Array) -> jax.Array:
    return jnp.transpose(w, (2, 3, 1, 0))


def _flow_warp_nhwc(
    x: jax.Array,
    flow: jax.Array,
    padding_mode: str = "zeros",
) -> jax.Array:
    """Exact match to ``kukkiri.basicvsrpp_net.flow_warp`` on NHWC tensors.

    Args:
        x: ``(N, H, W, C)``
        flow: ``(N, H, W, 2)`` ordered ``(dx, dy)``
    """
    _, h, w, _ = x.shape
    gy = jnp.arange(h, dtype=jnp.float32)
    gx = jnp.arange(w, dtype=jnp.float32)
    grid_y, grid_x = jnp.meshgrid(gy, gx, indexing="ij")
    grid = jnp.stack([grid_x, grid_y], axis=-1)[None]  # (1, H, W, 2)
    gf = grid + flow.astype(jnp.float32)
    norm_x = 2.0 * gf[..., 0] / max(w - 1, 1) - 1.0
    norm_y = 2.0 * gf[..., 1] / max(h - 1, 1) - 1.0
    norm_grid = jnp.stack([norm_x, norm_y], axis=-1)
    return grid_sample_nhwc(x, norm_grid, padding_mode=padding_mode, align_corners=True)


def _spynet_basic(x: jax.Array, p: dict[str, Any]) -> jax.Array:
    for i in range(5):
        x = conv2d_nhwc(x, p[f"c{i}_w"], p[f"c{i}_b"], padding=(3, 3))
        if i < 4:
            x = jax.nn.relu(x)
    return x


def _spynet_forward(ref: jax.Array, supp: jax.Array, p: dict[str, Any]) -> jax.Array:
    """Estimate optical flow from ``ref`` to ``supp`` (NHWC, RGB in [0, 1])."""
    n, h, w, _ = ref.shape
    h_up = h if (h % 32) == 0 else 32 * (h // 32 + 1)
    w_up = w if (w % 32) == 0 else 32 * (w // 32 + 1)

    if h_up != h or w_up != w:
        ref_u = resize_nhwc(ref, (h_up, w_up), method="bilinear")
        supp_u = resize_nhwc(supp, (h_up, w_up), method="bilinear")
    else:
        ref_u, supp_u = ref, supp

    mean = p["mean"].astype(ref.dtype)
    std = p["std"].astype(ref.dtype)
    ref_pyr = [(ref_u - mean) / std]
    supp_pyr = [(supp_u - mean) / std]
    for _ in range(5):
        ref_pyr.append(avg_pool2d_nhwc(ref_pyr[-1]))
        supp_pyr.append(avg_pool2d_nhwc(supp_pyr[-1]))
    ref_pyr = ref_pyr[::-1]
    supp_pyr = supp_pyr[::-1]

    flow = jnp.zeros((n, h_up // 32, w_up // 32, 2), dtype=ref.dtype)
    for level in range(6):
        if level == 0:
            flow_up = flow
        else:
            lh, lw = ref_pyr[level].shape[1:3]
            flow_up = resize_bilinear_align_corners_nhwc(flow, (lh, lw)) * 2.0
        warped = _flow_warp_nhwc(supp_pyr[level], flow_up, padding_mode="border")
        inp = jnp.concatenate([ref_pyr[level], warped, flow_up], axis=-1)
        flow = flow_up + _spynet_basic(inp, p["levels"][level])

    if h_up != h or w_up != w:
        flow = resize_nhwc(flow, (h, w), method="bilinear")
        scale = jnp.asarray([float(w) / float(w_up), float(h) / float(h_up)], dtype=flow.dtype)
        flow = flow * scale
    return flow


def _resblocks_with_input_conv(x: jax.Array, p: dict[str, Any]) -> jax.Array:
    x = leaky_relu(conv2d_nhwc(x, p["in_w"], p["in_b"], padding=(1, 1)), 0.1)

    def _body(h, bp):
        r = jax.nn.relu(conv2d_nhwc(h, bp["c1_w"], bp["c1_b"], padding=(1, 1)))
        r = conv2d_nhwc(r, bp["c2_w"], bp["c2_b"], padding=(1, 1))
        return h + r, None

    x, _ = jax.lax.scan(_body, x, p["blocks"])
    return x


def _deform_align_forward(
    x: jax.Array,
    extra_feat: jax.Array,
    flow_1: jax.Array,
    flow_2: jax.Array,
    p: dict[str, Any],
    max_residue_magnitude: float = 10.0,
    deform_groups: int = 16,
) -> jax.Array:
    """Second-order modulated deformable alignment (matches ``SecondOrderDeformableAlignment``)."""
    h = jnp.concatenate([extra_feat, flow_1, flow_2], axis=-1)
    h = leaky_relu(conv2d_nhwc(h, p["off0_w"], p["off0_b"], padding=(1, 1)), 0.1)
    h = leaky_relu(conv2d_nhwc(h, p["off1_w"], p["off1_b"], padding=(1, 1)), 0.1)
    h = leaky_relu(conv2d_nhwc(h, p["off2_w"], p["off2_b"], padding=(1, 1)), 0.1)
    out = conv2d_nhwc(h, p["off3_w"], p["off3_b"], padding=(1, 1))

    o1, o2, mask = jnp.split(out, 3, axis=-1)
    offset = max_residue_magnitude * jnp.tanh(jnp.concatenate([o1, o2], axis=-1))
    offset_1, offset_2 = jnp.split(offset, 2, axis=-1)

    # PyTorch: flow.flip(1).repeat(1, offset_1.size(1) // 2, 1, 1) -> (dy, dx) tiled across channels
    f1_yx = flow_1[..., ::-1]
    f2_yx = flow_2[..., ::-1]
    rep = offset_1.shape[-1] // 2
    offset_1 = offset_1 + jnp.tile(f1_yx, (1, 1, 1, rep))
    offset_2 = offset_2 + jnp.tile(f2_yx, (1, 1, 1, rep))
    offset = jnp.concatenate([offset_1, offset_2], axis=-1)
    mask = jax.nn.sigmoid(mask.astype(jnp.float32)).astype(x.dtype)

    return deform_conv2d_nhwc(
        x,
        offset,
        mask,
        p["dcn_w"],
        p["dcn_b"],
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        deform_groups=deform_groups,
    )


def _pixel_shuffle_2x_nhwc(x: jax.Array, p: dict[str, Any]) -> jax.Array:
    """PixelShufflePack(scale_factor=2) on NHWC tensors matching PyTorch ``F.pixel_shuffle``."""
    y = conv2d_nhwc(x, p["w"], p["b"], padding=(1, 1))
    n, h, w, c4 = y.shape
    c = c4 // 4
    # PyTorch pixel_shuffle channel layout: (c, r_h, r_w)
    y = y.reshape(n, h, w, c, 2, 2)
    y = jnp.transpose(y, (0, 1, 4, 2, 5, 3))
    return y.reshape(n, h * 2, w * 2, c)


def _propagate_branch(
    spatial_seq: jax.Array,
    prev_seqs: list[jax.Array],
    flows_seq: jax.Array,
    deform_p: dict[str, Any],
    backbone_p: dict[str, Any],
    is_backward: bool,
    lengths: jax.Array | None = None,
) -> jax.Array:
    """Scan a single bidirectional propagation branch across all T frames.

    Args:
        spatial_seq: ``(T, N, H, W, 64)``
        prev_seqs: list of prior branch outputs, each ``(T, N, H, W, 64)``
        flows_seq: ``(T - 1, N, H, W, 2)`` (forward or backward optical flows)
    Returns:
        Branch features in chronological order ``(T, N, H, W, 64)``.
    """
    t_len, n, h, w, c = spatial_seq.shape
    dummy_flow = jnp.zeros((1, n, h, w, 2), dtype=flows_seq.dtype)

    if is_backward:
        # Backward visits frames T-1 .. 0; at step i > 0 uses flows[frame_idx] = flows[T - 1 - i]
        sp_in = spatial_seq[::-1]
        prev_in = [s[::-1] for s in prev_seqs]
        # Align flow per step i: step 0 dummy, step i>=1 uses flows_backward[T - 1 - i]
        fl_in = jnp.concatenate([dummy_flow, flows_seq[::-1]], axis=0)
    else:
        # Forward visits frames 0 .. T-1; at step i > 0 uses flows_forward[i - 1]
        sp_in = spatial_seq
        prev_in = prev_seqs
        fl_in = jnp.concatenate([dummy_flow, flows_seq], axis=0)

    # Concatenate static per-step features along channels: (T, N, H, W, (1 + len(prev)) * C)
    step_feats = jnp.concatenate([sp_in, *prev_in], axis=-1) if prev_in else sp_in
    zero_feat = jnp.zeros((n, h, w, c), dtype=spatial_seq.dtype)
    # Right padding comes *first* in a backward scan. Reset alignment at
    # each clip's true last frame and only use second-order history once valid.
    history = None
    if is_backward and lengths is not None:
        history = (jnp.arange(t_len)[:, None] + lengths[None] - t_len)[..., None, None, None]

    # Peel step 0 (no alignment) and step 1 (first-order alignment only) outside jax.lax.scan
    # so the main temporal scan over frames 2..T-1 runs with zero nested lax.cond branches.
    out0 = zero_feat + _resblocks_with_input_conv(jnp.concatenate([step_feats[0], zero_feat], axis=-1), backbone_p)
    if t_len == 1:
        return out0[None]

    flow1 = fl_in[1]
    feat_cur1 = step_feats[1][..., :c]
    cond_n1_1 = _flow_warp_nhwc(out0, flow1, padding_mode="zeros")
    zero_flow = jnp.zeros_like(flow1)
    cond1 = jnp.concatenate([cond_n1_1, feat_cur1, jnp.zeros_like(cond_n1_1)], axis=-1)
    aligned1 = _deform_align_forward(jnp.concatenate([out0, zero_feat], axis=-1), cond1, flow1, zero_flow, deform_p)
    if history is not None:
        aligned1 = jnp.where(history[1] > 0, aligned1, 0)
    out1 = aligned1 + _resblocks_with_input_conv(jnp.concatenate([step_feats[1], aligned1], axis=-1), backbone_p)
    if t_len == 2:
        out_seq = jnp.stack([out0, out1], axis=0)
        return out_seq[::-1] if is_backward else out_seq

    def _step(carry, xs):
        feat_prop, feat_n2_prev, flow_prev = carry
        feat_cur_and_prev, flow_n1, depth = xs
        feat_current = feat_cur_and_prev[..., :c]

        cond_n1 = _flow_warp_nhwc(feat_prop, flow_n1, padding_mode="zeros")
        flow_n2 = flow_n1 + _flow_warp_nhwc(flow_prev, flow_n1, padding_mode="zeros")
        if depth is not None:
            flow_n2 = jnp.where(depth >= 2, flow_n2, 0)
            feat_n2_prev = jnp.where(depth >= 2, feat_n2_prev, 0)
        cond_n2 = _flow_warp_nhwc(feat_n2_prev, flow_n2, padding_mode="zeros")
        cond = jnp.concatenate([cond_n1, feat_current, cond_n2], axis=-1)
        fp_cat = jnp.concatenate([feat_prop, feat_n2_prev], axis=-1)
        aligned = _deform_align_forward(fp_cat, cond, flow_n1, flow_n2, deform_p)
        if depth is not None:
            aligned = jnp.where(depth > 0, aligned, 0)
        bb_in = jnp.concatenate([feat_cur_and_prev, aligned], axis=-1)
        out_prop = aligned + _resblocks_with_input_conv(bb_in, backbone_p)
        return (out_prop, feat_prop, flow_n1), out_prop

    steps = (step_feats[2:], fl_in[2:], None if history is None else history[2:])
    _, out_rest = jax.lax.scan(_step, (out1, out0, flow1), steps)
    out_seq = jnp.concatenate([out0[None], out1[None], out_rest], axis=0)
    return out_seq[::-1] if is_backward else out_seq


def basicvsrpp_forward(lqs_nthwc: jax.Array, params: dict[str, Any], lengths=None) -> jax.Array:
    """Full BasicVSR++ (``is_low_res_input=False``) forward on ``(N, T, H, W, 3)`` RGB in ``[0, 1]``."""
    n, t, h, w, c = lqs_nthwc.shape
    flat = lqs_nthwc.reshape(n * t, h, w, c)

    # 1. Bicubic 1/4 downsample for SPyNet optical flow
    lqs_down = resize_nhwc(flat, (h // 4, w // 4), method="bicubic", antialias=False).reshape(
        n, t, h // 4, w // 4, c
    )

    # 2. Spatial feature extraction (2x stride-2 convs + 5 ResBlocks)
    fe = params["feat_extract"]
    f = leaky_relu(conv2d_nhwc(flat, fe["c0_w"], fe["c0_b"], stride=(2, 2), padding=(1, 1)), 0.1)
    f = leaky_relu(conv2d_nhwc(f, fe["c2_w"], fe["c2_b"], stride=(2, 2), padding=(1, 1)), 0.1)
    f = _resblocks_with_input_conv(f, fe["res"])
    fh, fw = f.shape[1:3]
    spatial_seq = jnp.transpose(f.reshape(n, t, fh, fw, -1), (1, 0, 2, 3, 4))  # (T, N, fh, fw, 64)

    # 3. Optical flow (forward & backward)
    if t > 1:
        l1 = lqs_down[:, :-1].reshape(n * (t - 1), fh, fw, c)
        l2 = lqs_down[:, 1:].reshape(n * (t - 1), fh, fw, c)
        fb = _spynet_forward(l1, l2, params["spynet"]).reshape(n, t - 1, fh, fw, 2)
        ff = _spynet_forward(l2, l1, params["spynet"]).reshape(n, t - 1, fh, fw, 2)
        flows_backward = jnp.transpose(fb, (1, 0, 2, 3, 4))
        flows_forward = jnp.transpose(ff, (1, 0, 2, 3, 4))
    else:
        flows_backward = jnp.zeros((0, n, fh, fw, 2), dtype=lqs_nthwc.dtype)
        flows_forward = jnp.zeros((0, n, fh, fw, 2), dtype=lqs_nthwc.dtype)

    # 4. Second-order bidirectional propagation (4 branches)
    branch_outs: list[jax.Array] = []
    for br in BRANCHES:
        is_bwd = "backward" in br
        out_br = _propagate_branch(
            spatial_seq,
            branch_outs,
            flows_backward if is_bwd else flows_forward,
            params["deform_align"][br],
            params["backbone"][br],
            is_backward=is_bwd,
            lengths=lengths,
        )
        branch_outs.append(out_br)

    # 5. Reconstruction + 2x2x PixelShuffle upsampling (vectorized over N*T frames!)
    hr_all = jnp.concatenate([spatial_seq, *branch_outs], axis=-1)  # (T, N, fh, fw, 5*64)
    hr_flat = jnp.transpose(hr_all, (1, 0, 2, 3, 4)).reshape(n * t, fh, fw, -1)
    hr_flat = _resblocks_with_input_conv(hr_flat, params["reconstruction"])
    hr_flat = leaky_relu(_pixel_shuffle_2x_nhwc(hr_flat, params["upsample1"]), 0.1)
    hr_flat = leaky_relu(_pixel_shuffle_2x_nhwc(hr_flat, params["upsample2"]), 0.1)
    hr_flat = leaky_relu(conv2d_nhwc(hr_flat, params["conv_hr_w"], params["conv_hr_b"], padding=(1, 1)), 0.1)
    hr_flat = conv2d_nhwc(hr_flat, params["conv_last_w"], params["conv_last_b"], padding=(1, 1))
    out = (hr_flat + flat).reshape(n, t, h, w, c)
    return out


# ---------------------------------------------------------------------------
# Weight Loading
# ---------------------------------------------------------------------------


def _extract_resblocks_np(raw: dict[str, tuple[np.ndarray, str]], prefix: str, dtype: jnp.dtype) -> dict[str, Any]:
    # Infer num_blocks dynamically
    idxs = sorted(
        {
            int(k.split(".")[len(prefix.split(".")) + 2])
            for k in raw
            if k.startswith(f"{prefix}.main.2.") and k.endswith(".conv1.weight")
        }
    )
    blks = [
        {
            "c1_w": _oihw_to_hwio(raw_to_jax(*raw[f"{prefix}.main.2.{i}.conv1.weight"], dtype)),
            "c1_b": raw_to_jax(*raw[f"{prefix}.main.2.{i}.conv1.bias"], dtype),
            "c2_w": _oihw_to_hwio(raw_to_jax(*raw[f"{prefix}.main.2.{i}.conv2.weight"], dtype)),
            "c2_b": raw_to_jax(*raw[f"{prefix}.main.2.{i}.conv2.bias"], dtype),
        }
        for i in idxs
    ]
    return {
        "in_w": _oihw_to_hwio(raw_to_jax(*raw[f"{prefix}.main.0.weight"], dtype)),
        "in_b": raw_to_jax(*raw[f"{prefix}.main.0.bias"], dtype),
        "blocks": jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *blks),
    }


def load_basicvsrpp_params(weights_path: Path, dtype: jnp.dtype = jnp.bfloat16) -> dict[str, Any]:
    """Load ``restorer.safetensors`` directly into JAX NHWC/HWIO PyTrees."""
    raw_all, _ = read_safetensors_numpy(Path(weights_path))
    raw = {
        k.removeprefix("generator."): v
        for k, v in raw_all.items()
        if not k.startswith("data_preprocessor") and k != "step_counter"
    }

    spynet_levels = []
    for lv in range(6):
        lp = {}
        for i in range(5):
            lp[f"c{i}_w"] = _oihw_to_hwio(raw_to_jax(*raw[f"spynet.basic_module.{lv}.basic_module.{i}.conv.weight"], dtype))
            lp[f"c{i}_b"] = raw_to_jax(*raw[f"spynet.basic_module.{lv}.basic_module.{i}.conv.bias"], dtype)
        spynet_levels.append(lp)

    spynet = {
        "mean": raw_to_jax(*raw["spynet.mean"], dtype).reshape(1, 1, 1, 3),
        "std": raw_to_jax(*raw["spynet.std"], dtype).reshape(1, 1, 1, 3),
        "levels": spynet_levels,
    }

    feat_extract = {
        "c0_w": _oihw_to_hwio(raw_to_jax(*raw["feat_extract.0.weight"], dtype)),
        "c0_b": raw_to_jax(*raw["feat_extract.0.bias"], dtype),
        "c2_w": _oihw_to_hwio(raw_to_jax(*raw["feat_extract.2.weight"], dtype)),
        "c2_b": raw_to_jax(*raw["feat_extract.2.bias"], dtype),
        "res": _extract_resblocks_np(raw, "feat_extract.4", dtype),
    }

    deform_align = {}
    backbone = {}
    for br in BRANCHES:
        dp = f"deform_align.{br}"
        deform_align[br] = {
            "off0_w": _oihw_to_hwio(raw_to_jax(*raw[f"{dp}.conv_offset.0.weight"], dtype)),
            "off0_b": raw_to_jax(*raw[f"{dp}.conv_offset.0.bias"], dtype),
            "off1_w": _oihw_to_hwio(raw_to_jax(*raw[f"{dp}.conv_offset.2.weight"], dtype)),
            "off1_b": raw_to_jax(*raw[f"{dp}.conv_offset.2.bias"], dtype),
            "off2_w": _oihw_to_hwio(raw_to_jax(*raw[f"{dp}.conv_offset.4.weight"], dtype)),
            "off2_b": raw_to_jax(*raw[f"{dp}.conv_offset.4.bias"], dtype),
            "off3_w": _oihw_to_hwio(raw_to_jax(*raw[f"{dp}.conv_offset.6.weight"], dtype)),
            "off3_b": raw_to_jax(*raw[f"{dp}.conv_offset.6.bias"], dtype),
            "dcn_w": raw_to_jax(*raw[f"{dp}.weight"], dtype),  # kept OIHW for deform_conv2d_nhwc
            "dcn_b": raw_to_jax(*raw[f"{dp}.bias"], dtype),
        }
        backbone[br] = _extract_resblocks_np(raw, f"backbone.{br}", dtype)

    return {
        "spynet": spynet,
        "feat_extract": feat_extract,
        "deform_align": deform_align,
        "backbone": backbone,
        "reconstruction": _extract_resblocks_np(raw, "reconstruction", dtype),
        "upsample1": {
            "w": _oihw_to_hwio(raw_to_jax(*raw["upsample1.upsample_conv.weight"], dtype)),
            "b": raw_to_jax(*raw["upsample1.upsample_conv.bias"], dtype),
        },
        "upsample2": {
            "w": _oihw_to_hwio(raw_to_jax(*raw["upsample2.upsample_conv.weight"], dtype)),
            "b": raw_to_jax(*raw["upsample2.upsample_conv.bias"], dtype),
        },
        "conv_hr_w": _oihw_to_hwio(raw_to_jax(*raw["conv_hr.weight"], dtype)),
        "conv_hr_b": raw_to_jax(*raw["conv_hr.bias"], dtype),
        "conv_last_w": _oihw_to_hwio(raw_to_jax(*raw["conv_last.weight"], dtype)),
        "conv_last_b": raw_to_jax(*raw["conv_last.bias"], dtype),
    }


def basicvsrpp_bgr_u8_forward(
    lqs_bgr_u8: jax.Array,
    params: dict[str, Any],
    compute_dtype: jnp.dtype,
    lengths: jax.Array | None = None,
) -> jax.Array:
    """Fused uint8 BGR -> compute_dtype RGB [0, 1] -> BasicVSR++ -> uint8 BGR inside XLA (4x less PCIe traffic)."""
    x_rgb = (lqs_bgr_u8[..., ::-1].astype(jnp.float32) * (1.0 / 255.0)).astype(compute_dtype)
    y_rgb = basicvsrpp_forward(x_rgb, params, lengths)
    y_u8 = jnp.clip(jnp.round(y_rgb.astype(jnp.float32) * 255.0), 0.0, 255.0).astype(jnp.uint8)
    return y_u8[..., ::-1]


class JaxVideoRestorer:
    """Drop-in TPU/JAX replacement for ``kukkiri.restorer.VideoRestorer`` (BasicVSR++)."""

    def __init__(
        self,
        weights_dir_or_file: str | Path,
        *,
        dtype: jnp.dtype | None = None,
        buckets: tuple[int, ...] = DEFAULT_VSR_FRAME_BUCKETS,
        static_batch: int = 4,
        ltx=None,
        ltx_min_size: float = 0.09,
    ) -> None:
        p = Path(weights_dir_or_file)
        wfile = p if p.is_file() else restorer_weights(p)
        self.dtype = dtype if dtype is not None else preferred_compute_dtype()
        self.buckets = buckets
        self.static_batch = max(1, int(static_batch))
        self.params = load_basicvsrpp_params(wfile, dtype=self.dtype)
        self._forward_jit = jax.jit(basicvsrpp_forward)
        self._forward_bgr_u8_jit = jax.jit(
            lambda x, prms, lengths: basicvsrpp_bgr_u8_forward(x, prms, self.dtype, lengths)
        )
        self.ltx = ltx
        self.ltx_min_size = ltx_min_size

    def warm(self, canvas_size: int = RESTORE_CROP_SIZE, clip_len: int = CLIP) -> None:
        t0 = time.time()
        b_len = select_bucket(clip_len, self.buckets)
        logger.info("TPU BasicVSR++: warming XLA graph for %dx%d bucket=%d...", canvas_size, canvas_size, b_len)
        blank = np.zeros((b_len, canvas_size, canvas_size, 3), dtype=np.uint8)
        self.restore_canvas(blank)
        logger.info("TPU BasicVSR++: warmup complete in %.1f s", time.time() - t0)

    def restore_canvas(self, crops: np.ndarray) -> np.ndarray:
        """Restore a BGR uint8 clip ``(T, H, W, 3)`` via BasicVSR++ on TPU."""
        x_bgr = np.ascontiguousarray(crops, dtype=np.uint8)
        n = x_bgr.shape[0]
        m = select_bucket(n, self.buckets) if self.buckets else n
        if m > n:
            x_bgr = np.concatenate([x_bgr, np.repeat(x_bgr[-1:], m - n, axis=0)], axis=0)
        y_bgr = self._forward_bgr_u8_jit(x_bgr[None], self.params, np.array([n], np.int32))
        return np.ascontiguousarray(np.asarray(y_bgr, dtype=np.uint8)[0, :n])

    def restore_canvases(self, clips: list[np.ndarray]) -> list[np.ndarray]:
        """Batch-restore clips padded to static frame buckets AND static batch sizes (1 or static_batch)."""
        if not clips:
            return []
        if len(clips) == 1:
            return [self.restore_canvas(clips[0])]

        out: list[np.ndarray | None] = [None] * len(clips)
        groups: dict[tuple[int, int, int], list[int]] = {}
        for i, c in enumerate(clips):
            b_len = select_bucket(c.shape[0], self.buckets) if self.buckets else c.shape[0]
            groups.setdefault((b_len, c.shape[1], c.shape[2]), []).append(i)

        sb = self.static_batch
        for (b_len, _, _), idxs in groups.items():
            for chunk_start in range(0, len(idxs), sb):
                chunk_idxs = idxs[chunk_start : chunk_start + sb]
                if len(chunk_idxs) == 1:
                    out[chunk_idxs[0]] = self.restore_canvas(clips[chunk_idxs[0]])
                    continue
                padded = []
                orig_lens = []
                for i in chunk_idxs:
                    arr = np.ascontiguousarray(clips[i], dtype=np.uint8)
                    n = arr.shape[0]
                    orig_lens.append(n)
                    if b_len > n:
                        arr = np.concatenate([arr, np.repeat(arr[-1:], b_len - n, axis=0)], axis=0)
                    padded.append(arr)
                # Pad batch dim to static_batch so XLA never recompiles for intermediate batch sizes (e.g. 2, 3)
                while len(padded) < sb:
                    padded.append(padded[-1])
                batch_bgr = jnp.asarray(np.stack(padded, axis=0), dtype=jnp.uint8)
                lengths = np.array(orig_lens + [orig_lens[-1]] * (sb - len(orig_lens)), np.int32)
                y_bgr = np.asarray(self._forward_bgr_u8_jit(batch_bgr, self.params, lengths), dtype=np.uint8)
                for b_i, (orig_idx, n) in enumerate(zip(chunk_idxs, orig_lens)):
                    out[orig_idx] = np.ascontiguousarray(y_bgr[b_i, :n])
        return out  # type: ignore[return-value]
