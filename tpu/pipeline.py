"""End-to-end zero-PyTorch video restoration pipeline for Google TPU (v6e / v5e / Colab).

Faithfully integrates the entire kukkiri processing stack around our pure JAX models:
1. Video probing, optional section cutting (``--start`` / ``--duration``), resolution scaling,
   frame-rate stride, VFR repeat tracking, and damaged-file repair.
2. Scene-cut detection (3D color histogram TV distance), RF-DETR mosaic + face detection,
   ``GappedTracker`` tracking, and face-mosaic protection (never restores faces).
3. Dual-model routing: large mosaics (>= ``ltx_min_size``) -> TPU LTX-2.5 IC-LoRA with
   12-frame seam lead conditioning; small mosaics -> TPU BasicVSR++ (kiyo-v4).
4. Pure NumPy/OpenCV crop extraction, seam crossfading, Gaussian local-mean color matching
   (eliminates boundary tint shifts), feathered alpha blending, and optional ``--patch`` output.
5. Streaming FFmpeg encoding + ``LiveMuxer`` audio/subtitle preservation + optional HLS ``--live``.
6. Full-frame LTX mode (``--full-frame``) and single-chip TPU execution serialization to avoid HBM peak overlap.
"""

from __future__ import annotations

import bisect
import gc
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Callable, Literal

import cv2
import numpy as np

from kukkiri.constants import RESTORE_CROP_SIZE
from kukkiri.errors import FFmpegError, NoVideoTrack, SourceTruncated
from kukkiri.geometry import (
    CLIP,
    LEAD,
    MOSAIC_EDGE_RATIO,
    MOSAIC_EDGE_REPEAT,
    SEAM,
    ClipCanvas,
    blend_mask,
    build_clip_canvas,
    clip_window,
    keep_lead,
    mosaic_block,
    seam_weights,
)
from kukkiri.mux import output_comment
from kukkiri.portable import own_temp
from kukkiri.video_io import frame_repeats, probe
from kukkiri.weights import detector_name, is_ltx
from tpu.basicvsrpp_jax import JaxVideoRestorer
from tpu.detector_jax import Detection, DetectorBackend, JaxMosaicDetector
from tpu.ltx_attention import AttentionBackend
from tpu.ltx_restorer import JaxLtxRestorer, pad_len

try:
    from kukkiri.tracker import FACE_LABEL, GappedTracker, Track, is_face_track
except ModuleNotFoundError as _e:
    if _e.name != "torch":
        raise
    # kukkiri.tracker only uses Detection (from kukkiri.detector -> trt_compat -> torch).
    # Provide a temporary Detection shim during import so tpu.pipeline stays 100% zero-PyTorch.
    _det_shim = types.ModuleType("kukkiri.detector")
    _det_shim.Detection = Detection  # type: ignore[attr-defined]
    sys.modules["kukkiri.detector"] = _det_shim
    try:
        from kukkiri.tracker import FACE_LABEL, GappedTracker, Track, is_face_track
    finally:
        sys.modules.pop("kukkiri.detector", None)
from tpu.ops import QuantMode
from tpu.runtime import (
    DEFAULT_LTX_FRAME_BUCKETS,
    DEFAULT_VSR_FRAME_BUCKETS,
    configure_xla_cache,
    detect_tpu,
    preferred_compute_dtype,
)
from tpu.video_io import (
    LiveMuxer,
    TpuFrameStore,
    TpuVideoWriter,
    ensure_muxable_audio,
    fit_codec,
    fragment_idr_period,
    output_size,
    prepare_section,
    repair_source_sw,
    stream_rate,
    subtitle_source,
)
from tpu.weights import detector_onnx_path, ensure_weights

logger = logging.getLogger(__name__)

MOSAIC_LABEL = 0
CANVAS_SIZE = RESTORE_CROP_SIZE
MATCH_MEAN_CAP = 5.0
MATCH_MEAN_BLOCKS = 5.0
HEVC_BITRATE_SHARE = 0.65
SENSITIVITY_SCALES = {"low": 1.3, "normal": 1.0, "high": 0.7}


@dataclass(frozen=True)
class TpuConfig:
    model: str = "kiyo-ltx-v1.2"
    detector: str | None = None
    quant_mode: QuantMode = "w8a16"
    detector_backend: DetectorBackend = "auto"
    ltx_min_size: float = 0.09
    ltx_strength: float = 1.0
    full_frame: bool = False
    sensitivity: str = "normal"
    threshold: float | None = None
    max_pixels: int | None = None  # set to 1920 * 1080 for --max-1080p
    max_fps: float | None = None
    gap: int = 6
    min_length: int = 2
    cut_tv: float = 0.3
    codec: str = "h264"
    qp: int = 14
    encoder_preset: str = "veryfast"
    bitrate_factor: float = 1.0
    min_bitrate: int = 2_000_000
    max_bitrate: int = 50_000_000
    bitrate_mbps: float | None = None
    detect_batch: int = 32
    vsr_batch: int = 4
    frame_budget_gb: float = 4.0
    ltx_buckets: tuple[int, ...] = DEFAULT_LTX_FRAME_BUCKETS
    vsr_buckets: tuple[int, ...] = DEFAULT_VSR_FRAME_BUCKETS
    vae_tile_frames: int = 0
    xla_cache_dir: str | None = None
    warm: bool = True
    start_s: float | None = None
    duration_s: float | None = None
    ffmpeg: str = "ffmpeg"
    attention_backend: AttentionBackend = "auto"
    smart_remux: bool = True
    scan_mode: Literal["all-first", "windowed"] = "all-first"
    scan_workers: int = 0  # 0 = auto parallel decoders (4-6 in all-first, 2-3 burst in windowed)
    scan_window_s: float = 120.0  # lookahead window size in seconds (windowed mode)
    lookahead_windows: int = 2  # pause S1 when this many windows are queued ahead (windowed mode)


@dataclass
class TpuProgressEvent:
    pct: float
    stage: str
    frames_done: int = 0
    frames_total: int = 0
    eta_s: float | None = None


@dataclass
class TpuRestoreResult:
    output: str
    model: str
    device: str
    duration_s: float
    frames: int
    frames_touched: int
    n_tracks: int
    n_clips: int
    remaster_s: float
    total_s: float
    width: int
    height: int
    fps: float
    output_bytes: int
    realtime_ratio: float
    face_tracks: list[tuple[int, int]] = field(default_factory=list)
    patch: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pure NumPy / OpenCV Canvas, Seam Lead, Local-Mean Color Match & Blending
# ---------------------------------------------------------------------------


def _looks_mosaic_np(frame: np.ndarray | None, grid_mask: np.ndarray) -> bool:
    """Zero-PyTorch NumPy equivalent of ``kukkiri.geometry.looks_mosaic``."""
    if frame is None or not grid_mask.any():
        return False
    ys, xs = np.nonzero(grid_mask)
    gh, gw = grid_mask.shape
    h, w = frame.shape[:2]
    y0, y1 = int(ys.min()) * h // gh, (int(ys.max()) + 1) * h // gh
    x0, x1 = int(xs.min()) * w // gw, (int(xs.max()) + 1) * w // gw
    b = mosaic_block(h)
    if y1 - y0 < 3 * b or x1 - x0 < 3 * b:
        return False
    g = frame[y0:y1, x0:x1].astype(np.float32).mean(axis=-1)
    rows = (np.arange(y0, y1) * gh // h)[:, None]
    cols = (np.arange(x0, x1) * gw // w)[None, :]
    sel = grid_mask[rows, cols]
    ratios, repeats, hits = [], [], []
    for ax in (1, 0):
        d = np.abs(np.diff(g, axis=ax))
        s = sel[:, 1:] & sel[:, :-1] if ax == 1 else sel[1:] & sel[:-1]
        cnt = s.sum(axis=1 - ax)
        prof = (d * s).sum(axis=1 - ax) / np.maximum(cnt, 1)
        prof = prof[cnt > 0]
        best_ratio = best_repeat = 0.0
        best_hits = 0
        for p in (b - 1, b, b + 1):
            n = len(prof) // p
            if n < 3:
                continue
            ch = prof[: n * p].reshape(n, p)
            mean = ch.mean(0)
            ph = int(np.argmax(mean))
            best_ratio = max(best_ratio, float(mean[ph] / (np.median(mean) + 1e-3)))
            near = ch[:, max(ph - 1, 0) : ph + 2].max(1)
            step = near >= 3 * np.median(ch, axis=1) + 1
            best_repeat = max(best_repeat, float(step.mean()))
            best_hits = max(best_hits, int(step.sum()))
        ratios.append(best_ratio)
        repeats.append(best_repeat)
        hits.append(best_hits)
    return (
        sum(ratios) / 2 >= MOSAIC_EDGE_RATIO
        and sum(repeats) / 2 >= MOSAIC_EDGE_REPEAT
        and min(hits) >= 1
        and sum(hits) >= 3
    )


def _edge_padded_np(color: np.ndarray, valid: np.ndarray, rects: list[tuple[int, int, int, int]] | None = None) -> np.ndarray:
    """Zero-PyTorch NumPy/OpenCV equivalent of ``kukkiri.patch._edge_padded`` (writer v2)."""
    from kukkiri.patch import EDGE_PAD

    h, w = valid.shape[1:]
    if not rects:
        rows, cols = valid[0].any(1), valid[0].any(0)
        if not bool(rows.any()):
            return color
        ys, xs = np.flatnonzero(rows), np.flatnonzero(cols)
        rects = [(int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)]
    out = color.copy()
    for x0, y0, x1, y1 in rects:
        y0, y1 = max(y0 - EDGE_PAD, 0), min(y1 + EDGE_PAD, h)
        x0, x1 = max(x0 - EDGE_PAD, 0), min(x1 + EDGE_PAD, w)
        c = np.ascontiguousarray(out[:, y0:y1, x0:x1].transpose(1, 2, 0), dtype=np.float32)
        m = valid[0, y0:y1, x0:x1].astype(np.float32)
        for _ in range(EDGE_PAD):
            num = cv2.boxFilter(c * m[..., None], cv2.CV_32F, (3, 3), normalize=True, borderType=cv2.BORDER_CONSTANT)
            den = cv2.boxFilter(m, cv2.CV_32F, (3, 3), normalize=True, borderType=cv2.BORDER_CONSTANT)
            grow = (den > 0.0) & (m == 0.0)
            c = np.where(grow[..., None], num / np.maximum(den, 1e-6)[..., None], c)
            m = np.maximum(m, grow.astype(np.float32))
        out[:, y0:y1, x0:x1] = c.transpose(2, 0, 1)
    return out


def _make_tpu_patch_writer(path: Path, width: int, height: int, fps: float, meta: dict, ffmpeg: str = "ffmpeg"):
    """Zero-PyTorch ``PatchWriter`` operating directly on NumPy ``layer['color']`` / ``layer['alpha']``."""
    from kukkiri.patch import ALPHA_MIN, PatchWriter

    class _TpuPatchWriter(PatchWriter):
        def write(self, layer: dict, times: int = 1) -> None:
            self.frames += 1
            if times <= 0:
                return
            data = self._empty
            if layer:
                a = np.asarray(layer["alpha"], dtype=np.float32)  # (1, H, W)
                c = np.asarray(layer["color"], dtype=np.float32)  # (3, H, W)
                valid = a >= ALPHA_MIN
                color = _edge_padded_np(np.where(valid, c / np.maximum(a, ALPHA_MIN), 0.0), valid, layer.get("rects"))
                bgra = np.concatenate([color, a * 255.0 * valid], axis=0)
                bgra = np.clip(np.round(bgra), 0.0, 255.0).astype(np.uint8)
                bgra = np.ascontiguousarray(bgra.transpose(1, 2, 0))
                data = bgra.data
            try:
                for _ in range(times):
                    self._p.stdin.write(data)
            except OSError:
                raise FFmpegError(self._errors()) from None
            self.n += times

    return _TpuPatchWriter(path, width, height, fps, meta, ffmpeg=ffmpeg)


def _cut_flags_np(batch: list[np.ndarray], prev_hist: np.ndarray | None, cut_tv: float) -> tuple[list[bool], np.ndarray]:
    """Exact NumPy/OpenCV equivalent of ``kukkiri.remaster._cut_flags``."""
    hists = np.empty((len(batch), 512), dtype=np.float32)
    for i, f in enumerate(batch):
        small = cv2.resize(f, (64, 36), interpolation=cv2.INTER_AREA)
        q = np.clip(small.astype(np.int32) // 32, 0, 7)
        idx = (q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).reshape(-1)
        h = np.bincount(idx, minlength=512).astype(np.float32)
        hists[i] = h / float(idx.size)
    prevs = np.concatenate([hists[:1] if prev_hist is None else prev_hist[None], hists[:-1]], axis=0)
    tv = 0.5 * np.abs(hists - prevs).sum(axis=1)
    return (tv > cut_tv).tolist(), hists[-1]


def _fit_rect(rect: tuple[int, int, int, int], s: float, size: int) -> tuple[tuple[int, int], tuple[int, int]]:
    x0, y0, x1, y1 = rect
    th = min(size, max(1, int(round((y1 - y0) * s))))
    tw = min(size, max(1, int(round((x1 - x0) * s))))
    return (th, tw), ((size - th) // 2, (size - tw) // 2)


_CROP_POOL: "ThreadPoolExecutor | None" = None


def _get_crop_pool():
    global _CROP_POOL
    if _CROP_POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _CROP_POOL = ThreadPoolExecutor(max_workers=min(4, max(1, os.cpu_count() or 1)), thread_name_prefix="tpu-crop")
    return _CROP_POOL


def build_fixed_canvas_np(track: Track, frames_idx: list[int], frames, size: int) -> ClipCanvas:
    """Zero-PyTorch equivalent of ``kukkiri.geometry.build_fixed_canvas_gpu`` (multi-threaded OpenCV)."""
    hw = getattr(frames, "hw", None) or tuple(frames[frames_idx[0]].shape[:2])
    rect = clip_window(track, frames_idx, hw)
    x0, y0, x1, y1 = rect
    s = size / max(x1 - x0, y1 - y0)
    (th, tw), (top, left) = _fit_rect(rect, s, size)
    bot, right = size - th - top, size - tw - left
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    n = len(frames_idx)
    out = np.empty((n, size, size, 3), dtype=np.uint8)

    def _one(k_fi: tuple[int, int]) -> None:
        k, fi = k_fi
        crop = cv2.resize(frames[fi][y0:y1, x0:x1], (tw, th), interpolation=interp)
        cv2.copyMakeBorder(crop, top, bot, left, right, cv2.BORDER_REPLICATE, dst=out[k])

    if n >= 16:
        # Prefetch frame references on caller thread (thread-safe), then resize/pad in parallel (OpenCV releases GIL)
        slices = [frames[fi][y0:y1, x0:x1] for fi in frames_idx]

        def _one_slice(k: int) -> None:
            crop = cv2.resize(slices[k], (tw, th), interpolation=interp)
            cv2.copyMakeBorder(crop, top, bot, left, right, cv2.BORDER_REPLICATE, dst=out[k])

        list(_get_crop_pool().map(_one_slice, range(n)))
    else:
        for pair in enumerate(frames_idx):
            _one(pair)
    return ClipCanvas(list(frames_idx), [rect] * n, (s, s), [(th, tw)] * n, [(top, left)] * n, out)


def build_clip_canvas_np(track: Track, frames_idx: list[int], frames, size: int) -> ClipCanvas:
    """Zero-PyTorch multi-threaded equivalent of ``kukkiri.geometry.build_clip_canvas``."""
    from kukkiri.geometry import frame_window

    hw = getattr(frames, "hw", None) or tuple(frames[frames_idx[0]].shape[:2])
    rects = [frame_window(track, i, hw, size) for i in frames_idx]
    s = size / max(max(r[2] - r[0], r[3] - r[1]) for r in rects)
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    n = len(frames_idx)
    out = np.empty((n, size, size, 3), dtype=np.uint8)
    sizes: list[tuple[int, int]] = []
    pads: list[tuple[int, int]] = []
    for r in rects:
        sz, pd = _fit_rect(r, s, size)
        sizes.append(sz)
        pads.append(pd)

    slices = [frames[fi][y0:y1, x0:x1] for fi, (x0, y0, x1, y1) in zip(frames_idx, rects)]

    def _one(k: int) -> None:
        th, tw = sizes[k]
        top, left = pads[k]
        crop = cv2.resize(slices[k], (tw, th), interpolation=interp)
        cv2.copyMakeBorder(crop, top, size - th - top, left, size - tw - left, cv2.BORDER_REPLICATE, dst=out[k])

    if n >= 16:
        list(_get_crop_pool().map(_one, range(n)))
    else:
        for k in range(n):
            _one(k)
    return ClipCanvas(list(frames_idx), rects, (s, s), sizes, pads, out)


def lead_canvas_np(prev: dict, cc: ClipCanvas, frames, size: int) -> np.ndarray | None:
    """Zero-PyTorch equivalent of ``kukkiri.geometry.lead_canvas`` for LTX temporal continuity."""
    idx = cc.frames[:LEAD]
    if len(idx) < LEAD or any(i not in prev for i in idx):
        return None
    s = cc.scale_hw[0]
    interp_canvas = cv2.INTER_AREA if s < 1.0 else cv2.INTER_CUBIC
    out = []
    for i, (nx0, ny0, nx1, ny1) in zip(idx, cc.rects):
        (x0, y0, x1, y1), (top, left), (th, tw), r = prev[i]
        win = frames[i][ny0:ny1, nx0:nx1].copy()
        ax0, ay0, ax1, ay1 = max(x0, nx0), max(y0, ny0), min(x1, nx1), min(y1, ny1)
        if ax1 > ax0 and ay1 > ay0:
            crop = r[top : top + th, left : left + tw]
            interp = cv2.INTER_CUBIC if (x1 - x0) > tw else cv2.INTER_AREA
            crop = cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=interp)
            win[ay0 - ny0 : ay1 - ny0, ax0 - nx0 : ax1 - nx0] = crop[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0]
        (cth, ctw), (ctop, cleft) = _fit_rect((0, 0, nx1 - nx0, ny1 - ny0), s, size)
        resized = cv2.resize(win, (ctw, cth), interpolation=interp_canvas)
        padded = cv2.copyMakeBorder(resized, ctop, size - cth - ctop, cleft, size - ctw - cleft, cv2.BORDER_REPLICATE)
        out.append(padded)
    return np.stack(out)


def _crop_part_np(canvas: np.ndarray, pads: tuple[int, int], sizes: tuple[int, int], rect: tuple[int, int, int, int]) -> np.ndarray:
    top, left = pads
    th, tw = sizes
    x0, y0, x1, y1 = rect
    crop = canvas[top : top + th, left : left + tw].astype(np.float32)
    interp = cv2.INTER_CUBIC if (x1 - x0) > crop.shape[1] else cv2.INTER_AREA
    return cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=interp)


def _sum_crops_np(parts: list) -> tuple[np.ndarray, np.ndarray | float, tuple[int, int, int, int]]:
    s = tot = old = None
    for w, canvas, pads, sizes, rect in parts:
        crop = _crop_part_np(canvas, pads, sizes, rect)
        if s is None:
            s, tot, old = w * crop, w, rect
            continue
        if old == rect:
            s = s + w * crop
            tot = tot + w
            continue
        u = (min(old[0], rect[0]), min(old[1], rect[1]), max(old[2], rect[2]), max(old[3], rect[3]))
        s2 = np.zeros((u[3] - u[1], u[2] - u[0], 3), dtype=np.float32)
        t2 = np.zeros((u[3] - u[1], u[2] - u[0], 1), dtype=np.float32)
        for r, add, wt in ((old, s, tot), (rect, w * crop, w)):
            ys, xs = slice(r[1] - u[1], r[3] - u[1]), slice(r[0] - u[0], r[2] - u[0])
            s2[ys, xs] += add
            t2[ys, xs] += wt
        s, tot, old = s2, t2, u
    return s, tot, old


def _match_local_mean_np(crop: np.ndarray, region: np.ndarray, valid: np.ndarray | None, sigma: float) -> np.ndarray:
    """Pure OpenCV/NumPy equivalent of ``kukkiri.streaming._match_local_mean``."""
    h, w = crop.shape[:2]
    step = max(1, int(round(sigma / 4.0)))
    sh, sw = max(1, -(-h // step)), max(1, -(-w // step))
    wgt = np.ones((h, w, 1), dtype=np.float32) if valid is None else valid.astype(np.float32)
    diff = cv2.resize((crop - region) * wgt, (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(wgt, (sw, sh), interpolation=cv2.INTER_AREA)
    if den.ndim == 2:
        den = den[..., None]
    sig_s = max(0.1, sigma / step)
    ksize = max(1, int(3 * sig_s + 0.5)) * 2 + 1
    g_diff = cv2.GaussianBlur(diff, (ksize, ksize), sig_s, borderType=cv2.BORDER_REPLICATE)
    g_den = cv2.GaussianBlur(den, (ksize, ksize), sig_s, borderType=cv2.BORDER_REPLICATE)
    if g_den.ndim == 2:
        g_den = g_den[..., None]
    field = np.clip(g_diff / np.maximum(g_den, 1e-3), -MATCH_MEAN_CAP, MATCH_MEAN_CAP)
    field_up = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR)
    return crop - field_up


def _blend_frame_np(
    fi: int,
    tracks: list[Track],
    acc: dict,
    frame: np.ndarray,
    frame_hw: tuple[int, int],
    layer: dict | None = None,
) -> bool:
    touched = False
    block = mosaic_block(frame_hw[0])
    try:
        mm_blocks = max(0.0, float(os.environ.get("KUKKIRI_MATCH_MEAN", MATCH_MEAN_BLOCKS)))
    except ValueError:
        mm_blocks = MATCH_MEAN_BLOCKS
    sigma = mm_blocks * block
    cover = None
    any_fade = any(fi in t.fade for t in tracks)

    for tr in tracks:
        key = (tr.track_id, fi)
        if key not in acc:
            continue
        s, tot, rect = _sum_crops_np(acc.pop(key))
        x0, y0, x1, y1 = rect
        fix = fi in tr.ltx_frames
        m = blend_mask(tr.masks.get(fi), rect, frame_hw)  # (rh, rw, 1) float32
        valid = None
        if isinstance(tot, np.ndarray):
            crop = s / np.maximum(tot, 1e-6)
            valid = tot > 0
            m = m * valid.astype(np.float32)
        else:
            crop = s / max(tot, 1e-6)
        w = tr.fade.get(fi)
        if w is not None:
            c = cover[y0:y1, x0:x1] if cover is not None else np.zeros_like(m)
            m = m * (w + (1.0 - w) * (1.0 - c))
        elif any_fade:
            if cover is None:
                cover = np.zeros((*frame_hw, 1), dtype=np.float32)
            cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], m)

        region = frame[y0:y1, x0:x1].astype(np.float32)
        if fix and sigma > 0:
            crop = _match_local_mean_np(crop, region, valid, sigma)
        if layer is not None:
            if not layer:
                layer["color"] = np.zeros((3, *frame_hw), dtype=np.float32)
                layer["alpha"] = np.zeros((1, *frame_hw), dtype=np.float32)
                layer["rects"] = []
            layer.setdefault("rects", []).append((x0, y0, x1, y1))
            m_chw = m.transpose(2, 0, 1)
            c_chw = crop.transpose(2, 0, 1)
            layer["color"][:, y0:y1, x0:x1] = layer["color"][:, y0:y1, x0:x1] * (1.0 - m_chw) + c_chw * m_chw
            layer["alpha"][:, y0:y1, x0:x1] = layer["alpha"][:, y0:y1, x0:x1] * (1.0 - m_chw) + m_chw
        blended = np.clip(np.round(region * (1.0 - m) + crop * m), 0, 255).astype(np.uint8)
        frame[y0:y1, x0:x1] = blended
        touched = True
    return touched


# ---------------------------------------------------------------------------
# Streaming Job Coordinator (Pure Python, Zero PyTorch)
# ---------------------------------------------------------------------------


class _SpanEmitter:
    def __init__(self, clip: int = CLIP, seam: int = SEAM, min_length: int = 1):
        self.clip, self.seam, self.min_length = clip, seam, min_length
        self._next: dict[int, int] = {}

    def next_start(self, tr: Track) -> int:
        return self._next.get(tr.track_id, tr.start)

    def poll(self, tr: Track, confirmed: int) -> list[tuple]:
        jobs = []
        if confirmed - tr.start + 1 < self.min_length:
            return jobs
        while True:
            s = self.next_start(tr)
            e = s + self.clip - 1
            if confirmed <= e:
                return jobs
            sp = list(range(s, e + 1))
            jobs.append((e, tr, sp, seam_weights(sp, tr.track_id in self._next, True, self.seam)))
            self._next[tr.track_id] = e + 1 - self.seam

    def close(self, tr: Track) -> list[tuple]:
        s = self.next_start(tr)
        has_parent = tr.track_id in self._next
        self._next.pop(tr.track_id, None)
        e = min(s + self.clip - 1, tr.end)
        sp = list(range(s, e + 1))
        return [(e, tr, sp, seam_weights(sp, has_parent, False, self.seam))]


class _JobSource:
    def __init__(self, n_frames: int, maxsize: int = 256):
        self.q: queue.Queue = queue.Queue(maxsize)
        self.lock = threading.Lock()
        self.pending = np.zeros(n_frames, np.int32)
        self.by_frame: dict[int, list[Track]] = {}
        self.frontier = 0
        self.n_jobs = 0
        self.aborted = False

    def put(self, job: tuple) -> None:
        _, tr, sp, _ = job
        with self.lock:
            for fi in sp:
                if fi < len(self.pending):
                    self.pending[fi] += 1
                    lst = self.by_frame.setdefault(fi, [])
                    if tr not in lst:
                        lst.append(tr)
        self.n_jobs += 1
        while not self.aborted:
            try:
                self.q.put(job, timeout=0.5)
                return
            except queue.Full:
                pass
        raise RuntimeError("TPU restore stopped")

    def advance(self, frontier: int) -> None:
        self.frontier = max(self.frontier, frontier)

    def close(self, n_frames: int) -> None:
        self.frontier = n_frames
        while not self.aborted:
            try:
                self.q.put(None, timeout=0.5)
                return
            except queue.Full:
                pass

    def abort(self) -> None:
        self.aborted = True


def _routes_to_ltx(tr: Track, sp: list[int], min_size: float, frame_h: int) -> bool:
    if min_size <= 0.0:
        return True
    sides = [max(b[2] - b[0], b[3] - b[1]) for b in (tr.boxes.get(i) for i in sp) if b is not None]
    return bool(sides) and max(sides) >= min_size * frame_h


def _full_frame_restore_tpu(frames: TpuFrameStore, ltx: JaxLtxRestorer, sink) -> int:
    """Zero-PyTorch equivalent of ``kukkiri.full_frame.restore`` with async decode, prep, and seam blend."""
    held: list[np.ndarray] = []
    tail: np.ndarray | None = None
    start = 0

    # Apply the original complementary FP32 ramps only where adjacent clips
    # overlap. Keep the unweighted tail as uint8 for both the seam and lead.
    seam = list(range(SEAM))
    fade_in = np.asarray(list(seam_weights(seam, True, False).values()), dtype=np.float32)
    fade_out = np.asarray(list(seam_weights(seam, False, True).values()), dtype=np.float32)

    # Overlap CPU FP32 seam blending + sink()/release() with the next clip's TPU inference.
    blend_q: queue.Queue[tuple[int, int, np.ndarray, np.ndarray | None] | None] = queue.Queue(maxsize=4)
    blend_err: list[BaseException] = []

    def _blend_worker() -> None:
        try:
            while True:
                item = blend_q.get()
                if item is None:
                    return
                clip_start, n_emit, y_clip, prev_tail = item
                for i in range(n_emit):
                    frame = y_clip[i]
                    if prev_tail is not None and i < SEAM:
                        mixed = frame * fade_in[i] + prev_tail[i] * fade_out[i]
                        frame = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
                    sink(clip_start + i, frame)
                    frames.release(clip_start + i)
        except BaseException as e:
            blend_err.append(e)

    def _pack_clip(clip: list[np.ndarray]) -> tuple[np.ndarray, int, int, int, int]:
        h, w = clip[0].shape[:2]
        ph, pw = (-h) % 32, (-w) % 32
        x = np.empty((len(clip), h + ph, w + pw, 3), dtype=np.uint8)
        np.stack(clip, out=x[:, :h, :w])
        if pw:
            x[:, :h, w:] = x[:, :h, w - 1 : w]
        if ph:
            x[:, h:] = x[:, h - 1 : h]
        return x, h, w, ph, pw

    def _put_blend(item) -> None:
        while not blend_err:
            try:
                blend_q.put(item, timeout=0.5)
                return
            except queue.Full:
                continue
        raise blend_err[0]

    def emit(clip: list[np.ndarray], last: bool, packed_future: Future | None = None) -> tuple[list[np.ndarray], np.ndarray | None]:
        nonlocal tail, start
        if blend_err:
            raise blend_err[0]
        x, h, w, ph, pw = packed_future.result() if packed_future is not None else _pack_clip(clip)
        lead = tail[:LEAD] if tail is not None else None
        if lead is not None and (ph or pw):
            lead = np.pad(lead, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge")
        return x, lead, h, w

    def _finish_emit(clip: list[np.ndarray], last: bool, y_full: np.ndarray, h: int, w: int) -> list[np.ndarray]:
        nonlocal tail, start
        y = y_full[:, :h, :w]
        n = len(clip) if last else len(clip) - SEAM
        prev_tail = tail
        tail = None if last else y[n:].copy()
        _put_blend((start, n, y, prev_tail))
        start += n
        return clip[n:]

    # Overlap CPU software FFmpeg decoding with TPU LTX denoising (and async TpuVideoWriter encoding)
    bq: queue.Queue[list[np.ndarray] | None] = queue.Queue(maxsize=4)
    feed_err: list[BaseException] = []

    def _feed() -> None:
        try:
            for batch in frames.iter_batches():
                bq.put(batch)
        except BaseException as e:
            feed_err.append(e)
        finally:
            bq.put(None)

    feeder = threading.Thread(target=_feed, daemon=True)
    blender = threading.Thread(target=_blend_worker, daemon=True)
    prep_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tpu-ff-prep")
    feeder.start()
    blender.start()
    try:
        while True:
            batch = bq.get()
            if batch is None:
                break
            held += batch
            while len(held) > CLIP:
                clip = held[:CLIP]
                rest = held[CLIP:]
                # Note: the next clip's raw input frames do not depend on TPU output (only lead does).
                x, lead, h, w = emit(clip, False)
                next_clip_in = clip[CLIP - SEAM :] + rest
                next_fut = prep_pool.submit(_pack_clip, next_clip_in[:CLIP]) if len(next_clip_in) > CLIP else None
                y_full = ltx.restore_canvas(x, lead)
                held = _finish_emit(clip, False, y_full, h, w) + rest
                while next_fut is not None and len(held) > CLIP:
                    clip = held[:CLIP]
                    rest = held[CLIP:]
                    x, lead, h, w = emit(clip, False, packed_future=next_fut)
                    next_clip_in = clip[CLIP - SEAM :] + rest
                    next_fut = prep_pool.submit(_pack_clip, next_clip_in[:CLIP]) if len(next_clip_in) > CLIP else None
                    y_full = ltx.restore_canvas(x, lead)
                    held = _finish_emit(clip, False, y_full, h, w) + rest
        if feed_err:
            raise feed_err[0]
        if held:
            x, lead, h, w = emit(held, True)
            y_full = ltx.restore_canvas(x, lead)
            _finish_emit(held, True, y_full, h, w)
        _put_blend(None)
        blender.join()
        if blend_err:
            raise blend_err[0]
    except BaseException:
        frames.stop()
        while feeder.is_alive():
            try:
                bq.get(timeout=0.5)
            except queue.Empty:
                pass
        try:
            blend_q.put(None, timeout=1.0)
        except queue.Full:
            pass
        blender.join(timeout=10.0)
        raise
    finally:
        prep_pool.shutdown(wait=True)
        feeder.join()
    return start


# ---------------------------------------------------------------------------
# Main Public Entrypoint
# ---------------------------------------------------------------------------


def restore_video(
    src: str | Path,
    dst: str | Path,
    weights_dir: str | Path | None = None,
    *,
    config: TpuConfig = TpuConfig(),
    live_dir: str | Path | None = None,
    patch: str | Path | None = None,
    progress: Callable[[TpuProgressEvent], None] | None = None,
    detector: JaxMosaicDetector | None = None,
    restorer: JaxVideoRestorer | None = None,
    ltx_restorer: JaxLtxRestorer | None = None,
) -> TpuRestoreResult:
    """Restore a video end-to-end on Google TPU with full transcoding, muxing, and subtitle support."""
    t0 = time.time()
    configure_xla_cache(config.xla_cache_dir)
    dev_info = detect_tpu()
    dtype = preferred_compute_dtype(dev_info)
    logger.info("TPU pipeline starting on %s (dtype=%s, model=%s)", dev_info.summary, dtype, config.model)

    own_temp()
    wdir, version = ensure_weights(
        Path(weights_dir) if weights_dir else None,
        config.model,
        detector=config.detector,
        ltx_only=config.full_frame,
        strength=config.ltx_strength,
    )
    use_ltx = is_ltx(version)

    src_path = Path(src)
    dst_path = Path(dst)
    work = Path(tempfile.mkdtemp(prefix="kukkiri_tpu_"))

    try:
        try:
            return _restore_once(
                src_path,
                dst_path,
                wdir,
                version,
                use_ltx,
                work,
                config=config,
                dev_info=dev_info,
                dtype=dtype,
                live_dir=Path(live_dir) if live_dir else None,
                patch=Path(patch) if patch else None,
                progress=progress,
                detector=detector,
                restorer=restorer,
                ltx_restorer=ltx_restorer,
                t0=t0,
            )
        except SourceTruncated as e:
            logger.warning("%s: repairing damaged source via FFmpeg and retrying", e)
            repaired = repair_source_sw(src_path, work, ffmpeg=config.ffmpeg)
            return _restore_once(
                repaired,
                dst_path,
                wdir,
                version,
                use_ltx,
                work,
                config=config,
                dev_info=dev_info,
                dtype=dtype,
                live_dir=Path(live_dir) if live_dir else None,
                patch=None,
                progress=progress,
                detector=detector,
                restorer=restorer,
                ltx_restorer=ltx_restorer,
                t0=t0,
                original_src=src_path,
            )
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _restore_once(
    src_path: Path,
    dst_path: Path,
    wdir: Path,
    version: str,
    use_ltx: bool,
    work: Path,
    *,
    config: TpuConfig,
    dev_info,
    dtype,
    live_dir: Path | None,
    patch: Path | None,
    progress: Callable[[TpuProgressEvent], None] | None,
    detector: JaxMosaicDetector | None,
    restorer: JaxVideoRestorer | None,
    ltx_restorer: JaxLtxRestorer | None,
    t0: float,
    original_src: Path | None = None,
) -> TpuRestoreResult:
    active_src, is_section = prepare_section(
        src_path, work, start=config.start_s, duration=config.duration_s, ffmpeg=config.ffmpeg
    )
    info = probe(active_src)
    orig_bitrate = int(probe(original_src or src_path).get("bit_rate") or 0)
    fps, stride = stream_rate(info, ltx=use_ltx, max_fps=config.max_fps, name=active_src.name, video=active_src)
    n_frames_raw = int(info.get("nb_frames") or 0)
    height = int(info.get("height") or 0)
    width = int(info.get("width") or 0)

    sens_scale = SENSITIVITY_SCALES.get(config.sensitivity, 1.0)
    threshold = config.threshold
    if threshold is None:
        threshold = round((0.2 if 0 < height < 720 else 0.35) * sens_scale, 3)

    codec, codec_fitted = fit_codec(active_src, config.codec, height, width, config.max_pixels)
    scale_to = output_size(height, width, config.max_pixels)
    subs = subtitle_source(active_src, dst_path, section=is_section)

    # Smart low-res fast-scan + lossless GOP stream-copy path for sparse-mosaic videos
    can_smart = (
        config.smart_remux
        and not config.full_frame
        and live_dir is None
        and patch is None
        and scale_to is None
        and config.max_fps is None
        and info.get("rotation", 0) == 0
    )
    if can_smart:
        smart_res, detector = _try_smart_remux(
            active_src=active_src,
            dst_path=dst_path,
            wdir=wdir,
            version=version,
            use_ltx=use_ltx,
            work=work,
            info=info,
            orig_bitrate=orig_bitrate,
            fps=fps,
            stride=stride,
            threshold=threshold,
            subs=subs,
            config=config,
            dev_info=dev_info,
            dtype=dtype,
            progress=progress,
            detector=detector,
            restorer=restorer,
            ltx_restorer=ltx_restorer,
            t0=t0,
        )
        if smart_res is not None:
            return smart_res

    if progress:
        progress(TpuProgressEvent(0.0, "loading_models", 0, n_frames_raw))

    # Build/reuse JAX models (all resident in TPU HBM!)
    if config.full_frame:
        if not use_ltx:
            raise ValueError("--full-frame requires a kiyo-ltx model (e.g. kiyo-ltx-v1.2)")
        # Multi-clip full-frame videos snap the final shorter clip to pad_len(CLIP)=97 so XLA
        # never triggers a second 48-layer DiT compilation just for the tail clip.
        n_frames_est = -(-n_frames_raw // stride) if n_frames_raw > 0 else 0
        ff_buckets = (pad_len(CLIP),) if (config.ltx_buckets and (n_frames_est == 0 or n_frames_est > CLIP)) else ()
        ltx = ltx_restorer or JaxLtxRestorer(
            wdir,
            version=version,
            strength=config.ltx_strength,
            quant_mode=config.quant_mode,
            attention_backend=config.attention_backend,
            buckets=ff_buckets,
            dtype=dtype,
            vae_tile_frames=config.vae_tile_frames or 40,
        )
        det = None
        vsr = None
    else:
        det = detector or JaxMosaicDetector(
            detector_onnx_path(wdir, version),
            threshold=threshold,
            backend=config.detector_backend,
            dtype=dtype,
        )
        ltx = ltx_restorer
        if use_ltx and ltx is None:
            ltx = JaxLtxRestorer(
                wdir,
                version=version,
                strength=config.ltx_strength,
                quant_mode=config.quant_mode,
                attention_backend=config.attention_backend,
                buckets=config.ltx_buckets,
                dtype=dtype,
                vae_tile_frames=config.vae_tile_frames,
            )
            if config.warm:
                ltx.warm(CLIP)
        # Load BasicVSR++ unless ltx_min_size == 0 (all mosaics forced to LTX)
        vsr = restorer
        if vsr is None and (not use_ltx or config.ltx_min_size > 0.0):
            vsr = JaxVideoRestorer(
                wdir,
                dtype=dtype,
                buckets=config.vsr_buckets,
                static_batch=config.vsr_batch,
                ltx=ltx,
                ltx_min_size=config.ltx_min_size,
            )
            if config.warm:
                vsr.warm(CANVAS_SIZE, CLIP)

    if stride > 1:
        logger.info("%.3f fps source: restoring 1 frame in %d (%.3f fps out)", fps, stride, fps / stride)
        fps = fps / stride
        n_frames_raw = -(-n_frames_raw // stride)

    window = max(CLIP, config.min_length - 1) + config.gap + 32
    frames = TpuFrameStore(
        active_src,
        batch=config.detect_batch,
        scale_to=scale_to,
        budget_bytes=int(config.frame_budget_gb * (1 << 30)),
        min_window=window,
        stride=stride,
        ffmpeg=config.ffmpeg,
    )
    n_frames = n_frames_raw or len(frames)

    try:
        repeats = frame_repeats(active_src, fps, int(info.get("nb_frames") or 0), float(info.get("duration") or 0.0), stride)
    except (OSError, subprocess.CalledProcessError, ValueError):
        repeats = None
    n_out = sum(repeats) if repeats else n_frames

    # Bitrate budgeting (exact match to kukkiri.remaster)
    src_bitrate = orig_bitrate
    if src_bitrate and scale_to:
        src_bitrate = int(src_bitrate * (scale_to[0] * scale_to[1]) / max(height * width, 1))
    floor = config.min_bitrate * frames.hw[0] * frames.hw[1] / (1920 * 1080)
    cap = int(min(max(config.bitrate_factor * src_bitrate, floor), config.max_bitrate)) if src_bitrate else None
    if cap and codec == "hevc" and not codec_fitted:
        cap = int(cap * HEVC_BITRATE_SHARE)
    if config.bitrate_mbps:
        cap = int(config.bitrate_mbps * 1e6)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # Transcode non-MP4 audio (e.g. WMA/Vorbis/DTS/FLAC) audio-only so LiveMuxer never fails
    audio_src = ensure_muxable_audio(active_src, work, ffmpeg=config.ffmpeg)
    enc_w = frames.hw[1] + (frames.hw[1] % 2)
    enc_h = frames.hw[0] + (frames.hw[0] % 2)
    mux = LiveMuxer(
        audio_src,
        dst_path,
        fps,
        n_out / max(fps, 1e-3),
        live_dir=live_dir,
        ffmpeg=config.ffmpeg,
        sar=info.get("sar"),
        size=(enc_w, enc_h),
        rotation=info.get("rotation", 0),
        codec=codec,
        subtitles=subs,
        comment=_tpu_output_comment(version, config, use_ltx),
    )
    idr_period = mux.idr_period(fps) if live_dir else fragment_idr_period(fps)
    writer = TpuVideoWriter(
        frames.hw[1],
        frames.hw[0],
        fps,
        config.qp,
        mux.stdin,
        max_bitrate=cap,
        idr_period=idr_period,
        ffmpeg=config.ffmpeg,
        codec=codec,
        preset=config.encoder_preset,
    )

    patcher = None
    if patch and not is_section and not scale_to and not config.full_frame:
        from kukkiri import __version__
        from kukkiri.patch import FFMPEG_READER, identity, pack_repeats

        patcher = _make_tpu_patch_writer(
            patch,
            frames.hw[1],
            frames.hw[0],
            fps,
            {
                "kukkiri": f"{__version__}-tpu",
                "model": f"kiyo-{version}",
                "detector": detector_name(version),
                "source": identity(active_src),
                "fps": fps,
                "stride": stride,
                "repeats": pack_repeats(repeats),
                "sensitivity": config.sensitivity,
                "ltx_strength": config.ltx_strength if use_ltx else None,
                "ltx_min_size": config.ltx_min_size if use_ltx else None,
                "reader": FFMPEG_READER,
            },
            ffmpeg=config.ffmpeg,
        )

    t_remaster = time.time()
    done = 0
    first_t = [0.0]
    last_log = [0.0]

    def sink(fi: int, frame_bgr: np.ndarray) -> None:
        nonlocal done
        rep = repeats[fi] if repeats and fi < len(repeats) else 1
        for _ in range(rep):
            writer.write(frame_bgr)
        done += 1
        now = time.time()
        if done == 1:
            first_t[0] = now
        if progress and n_frames and (now - last_log[0] > 2.0 or done == n_frames):
            last_log[0] = now
            eta = None
            if done > 16:
                rate = (done - 1) / max(now - first_t[0], 1e-3)
                eta = max(0.0, n_frames - done) / rate
            progress(TpuProgressEvent(100.0 * done / max(n_frames, 1), "remaster", done, n_frames, eta))

    def layer_sink(fi: int, layer: dict) -> None:
        if patcher is None:
            return
        rep = repeats[fi] if repeats and fi < len(repeats) else 1
        patcher.write(layer, rep)

    pstats: dict = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": [], "face_tracks": []}
    source: _JobSource | None = None
    producer: threading.Thread | None = None

    try:
        if config.full_frame:
            pstats["n_frames"] = _full_frame_restore_tpu(frames, ltx, sink)
            touched = set(range(pstats["n_frames"]))
        else:
            source = _JobSource(max(len(frames), n_frames, 1), maxsize=256)
            # Both models use JAX's default device even on a multi-chip VM.
            # Avoid overlapping RF-DETR and DiT activation peaks on that device.
            tpu_lock = threading.Lock() if getattr(det, "backend_used", None) == "jax" else None

            def _produce() -> None:
                bq: queue.Queue = queue.Queue(maxsize=4)

                def _feed():
                    try:
                        for b in frames.iter_batches():
                            bq.put(b)
                    except BaseException as e:
                        pstats.setdefault("error", e)
                    finally:
                        bq.put(None)

                feeder = threading.Thread(target=_feed, daemon=True)
                feeder.start()
                fi = 0
                prev_hist = None
                tk = GappedTracker(max_gap=config.gap, min_length=config.min_length)
                em = _SpanEmitter(min_length=config.min_length)
                is_face: dict[int, bool] = {}
                begun: set[int] = set()
                recent: dict[int, np.ndarray] = {}
                tk.mosaic_at = lambda f_idx, cells: _looks_mosaic_np(recent.get(f_idx), cells)

                def _face(tr: Track) -> bool:
                    if tr.track_id not in is_face:
                        is_face[tr.track_id] = is_face_track(tr)
                    return is_face[tr.track_id]

                def _begin(tr: Track) -> None:
                    if tr.track_id in begun:
                        return
                    begun.add(tr.track_id)
                    p = tr.split_from
                    if p is not None and not _face(tr) and not is_face.get(p.track_id, is_face_track(p)):
                        tk.hand_in(tr, SEAM)
                    tr.split_from = None

                def _close(tracks_list):
                    for tr in tracks_list:
                        _begin(tr)
                        begun.discard(tr.track_id)
                        verdict = _face(tr)
                        ab = tr.absorbed_by
                        if ab is not None and not verdict and not is_face.get(ab.track_id, is_face_track(ab)):
                            tk.hand_over(tr, SEAM)
                        tr.absorbed_by = None
                        is_face.pop(tr.track_id, None)
                        if verdict:
                            pstats["face_tracks"].append((tr.start, tr.end))
                            continue
                        pstats["n_tracks"] += 1
                        pstats["tracks"].append((tr.start, tr.end))
                        for job in em.close(tr):
                            source.put(job)

                try:
                    while True:
                        batch = bq.get()
                        if batch is None:
                            break
                        if fi + len(batch) > len(source.pending):
                            # Grow pending buffer if ffprobe underestimated frame count
                            extra = fi + len(batch) - len(source.pending) + 256
                            with source.lock:
                                source.pending = np.concatenate([source.pending, np.zeros(extra, np.int32)])
                        cuts, prev_hist = _cut_flags_np(batch, prev_hist, config.cut_tv)
                        if tpu_lock is not None:
                            with tpu_lock:
                                per_frame = det.detect_frames(batch, batch_size=config.detect_batch)
                        else:
                            per_frame = det.detect_frames(batch, batch_size=config.detect_batch)
                        for frame, cut, dets in zip(batch, cuts, per_frame):
                            dets = [d for d in dets if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                            if cut and fi > 0:
                                _close(tk.finish())
                            pstats["n_detections"] += len(dets)
                            recent[fi] = frame
                            recent.pop(fi - 2, None)
                            _close(tk.push(fi, dets))
                            for tr in tk.active:
                                for job in em.poll(tr, tk.confirmed[tr.track_id]):
                                    _begin(tr)
                                    if not _face(tr):
                                        source.put(job)
                            source.advance(min([em.next_start(tr) for tr in tk.active] + [fi + 1]))
                            fi += 1
                    _close(tk.finish())
                except BaseException as e:
                    pstats.setdefault("error", e)
                    frames.stop()
                finally:
                    pstats["n_frames"] = fi
                    while feeder.is_alive():
                        try:
                            bq.get(timeout=0.5)
                        except queue.Empty:
                            pass
                    feeder.join()
                    source.close(fi)

            producer = threading.Thread(target=_produce, daemon=True)
            producer.start()

            touched = _consume_stream_tpu(
                source,
                frames,
                vsr,
                ltx,
                sink,
                ltx_min_size=config.ltx_min_size,
                vsr_batch=config.vsr_batch,
                max_ahead=max(window, frames.max_window // 2),
                layer_sink=layer_sink if patcher else None,
                tpu_lock=tpu_lock,
            )
            producer.join()

        if "error" in pstats:
            raise pstats["error"]
        writer.close()
    except BaseException:
        frames.stop()
        if source is not None:
            source.abort()
        if producer is not None:
            producer.join(timeout=30)
        writer.abort()
        if patcher is not None:
            patcher.abort()
        mux.kill()
        raise

    remaster_s = time.time() - t_remaster
    if progress:
        progress(TpuProgressEvent(99.0, "remux", done, n_frames, 2.0))
    mux.close()

    patch_written = ""
    if patcher is not None:
        patcher.close()
        patch_written = str(patcher.path)

    if progress:
        progress(TpuProgressEvent(100.0, "done", done, n_frames, 0.0))

    n_actual = pstats["n_frames"]
    vid_dur = float(info.get("duration") or (n_actual / max(fps, 1e-3)))
    total_s = time.time() - t0
    faces = pstats["face_tracks"]
    if repeats and faces:
        off = list(accumulate(repeats, initial=0))
        faces = [(off[min(s, len(repeats))], off[min(e, len(repeats))]) for s, e in faces]

    # A full-frame job consists of one CLIP followed by CLIP-SEAM new frames per call.
    clips = source.n_jobs if source else 0
    if config.full_frame and n_actual:
        clips = 1 + math.ceil(max(0, n_actual - CLIP) / (CLIP - SEAM))
    return TpuRestoreResult(
        output=str(dst_path),
        model=f"kiyo-{version}",
        device=dev_info.summary,
        duration_s=round(vid_dur, 2),
        frames=n_actual,
        frames_touched=len(touched),
        n_tracks=int(pstats["n_tracks"]),
        n_clips=clips,
        remaster_s=round(remaster_s, 2),
        total_s=round(total_s, 2),
        width=enc_w,
        height=enc_h,
        fps=round(fps, 3),
        output_bytes=dst_path.stat().st_size,
        realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
        face_tracks=faces,
        patch=patch_written,
    )


def _tpu_output_comment(version: str, config: TpuConfig, use_ltx: bool) -> str:
    from kukkiri import __version__

    meta: dict[str, Any] = {
        "kukkiri": f"{__version__}-tpu",
        "model": f"kiyo-{version}",
        "detector": None if config.full_frame else detector_name(version),
        "sensitivity": None if config.full_frame else config.sensitivity,
        "ltx_strength": config.ltx_strength if use_ltx else None,
        "ltx_min_size": config.ltx_min_size if (use_ltx and not config.full_frame) else None,
    }
    return output_comment(meta)


def _stream_copy_whole(
    src_path: Path,
    dst_path: Path,
    *,
    work: Path,
    subtitles: Path | None,
    comment: str | None = None,
    ffmpeg: str,
) -> None:
    """Losslessly stream-copy a clean (zero-mosaic) video with audio and subtitles preserved."""
    from kukkiri.video_io import MP4_AUDIO, subtitle_codecs, subtitle_options
    from tpu.video_io import _audio_codecs

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    is_mp4 = dst_path.suffix.lower() in (".mp4", ".mov")
    audio_src = ensure_muxable_audio(src_path, work, ffmpeg=ffmpeg) if is_mp4 else src_path
    separate_audio = audio_src.resolve() != src_path.resolve()
    audio_codecs = _audio_codecs(audio_src)
    if not audio_codecs or not is_mp4 or all(c in MP4_AUDIO for c in audio_codecs):
        audio_args = ["-c:a", "copy"]
    else:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]

    extra_inputs: list[str] = []
    if separate_audio:
        extra_inputs = ["-i", str(audio_src)]
        audio_map = "1:a?"
    else:
        audio_map = "0:a?"

    sub_inputs: list[str] = []
    sub_opts: list[str] = []
    if subtitles is not None:
        if subtitles.resolve() == src_path.resolve():
            sub_idx = 0
        elif separate_audio and subtitles.resolve() == audio_src.resolve():
            sub_idx = 1
        else:
            sub_idx = 2 if separate_audio else 1
            sub_inputs = ["-i", str(subtitles)]
        sub_opts, _ = subtitle_options(subtitle_codecs(subtitles), dst_path, sub_idx)
        if not sub_opts:
            sub_inputs = []

    comment_args = ["-metadata", f"comment={comment}"] if comment else []
    mp4_flags = ["-movflags", "+faststart"] if is_mp4 else []

    def _run_copy(a_args: list[str], s_in: list[str], s_opt: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [
            ffmpeg, "-y", "-nostdin", "-loglevel", "error",
            "-i", str(src_path),
            *extra_inputs,
            *s_in,
            "-map", "0:v:0", "-map", audio_map,
            "-c:v", "copy",
            *a_args,
            *s_opt,
            *comment_args,
            *mp4_flags,
            str(dst_path),
        ]
        return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")

    proc = _run_copy(audio_args, sub_inputs, sub_opts)
    if (proc.returncode != 0 or not dst_path.is_file()) and sub_opts:
        logger.warning(
            "TPU stream-copy: could not keep subtitles (%s); retrying without subtitles",
            proc.stderr.strip()[-300:],
        )
        sub_inputs, sub_opts = [], []
        proc = _run_copy(audio_args, [], [])
    if (proc.returncode != 0 or not dst_path.is_file()) and audio_args == ["-c:a", "copy"] and audio_codecs:
        logger.warning(
            "TPU stream-copy: audio stream-copy failed (%s); retrying with AAC re-encode",
            proc.stderr.strip()[-300:],
        )
        proc = _run_copy(["-c:a", "aac", "-b:a", "192k"], sub_inputs, sub_opts)
    if proc.returncode != 0 or not dst_path.is_file():
        raise FFmpegError(f"failed to stream-copy clean video: {proc.stderr[-1500:]}")
    try:
        probe(dst_path)
    except NoVideoTrack as e:
        dst_path.unlink(missing_ok=True)
        raise FFmpegError(f"stream-copy output has no video track: {e}") from None


def _restore_dirty_segment_decoupled(
    prefetched,
    seg_dst: Path,
    ts_dst: Path,
    *,
    gop_index,
    stride: int,
    cap: int | None,
    config: TpuConfig,
    scan_dets: dict[int, list],
    scan_cuts: set[int],
    vsr: JaxVideoRestorer | None,
    ltx: JaxLtxRestorer | None,
    tpu_lock: threading.Lock | None = None,
    on_frame_done: Callable[[int], None] | None = None,
) -> Callable[[], tuple[int, int, int, list[tuple[int, int]], Path]]:
    """Stage 3 -> Stage 4: Restore one pre-decoded dirty GOP span on TPU using Stage-1 cached detections.

    Never re-runs RF-DETR, never holds ``tpu_lock``, and returns a ``finish()`` callable as soon as
    the TPU finishes its last inference clip so blending, ``libx264`` flushing, and Annex-B TS wrapping
    overlap asynchronously on CPU while the TPU immediately starts the next dirty span.
    """
    from tpu.smart_remux import MatchedSegmentWriter, wrap_segment_to_ts

    seg = prefetched.segment
    frames = prefetched.frames
    seg_n_frames = seg.n_frames
    seg_start_frame = seg.start_frame
    window = max(CLIP, config.min_length - 1) + config.gap + 32
    est_restored = max(1, -(-seg_n_frames // max(1, stride)))

    writer = MatchedSegmentWriter(
        seg_dst,
        gop_index,
        qp=config.qp,
        max_bitrate=cap,
        preset=config.encoder_preset,
        ffmpeg=config.ffmpeg,
        queue_size=256,
    )

    source = _JobSource(est_restored + 64, maxsize=256)
    pstats: dict = {"n_frames": 0, "n_detections": 0, "n_tracks": 0, "tracks": [], "face_tracks": []}
    last_frame: list[np.ndarray | None] = [None]

    def seg_sink(fi: int, frame_bgr: np.ndarray) -> None:
        last_frame[0] = frame_bgr
        rem = seg_n_frames - writer.n
        if rem > 0:
            w_cnt = min(stride, rem)
            writer.write(frame_bgr, times=w_cnt)
            if on_frame_done:
                on_frame_done(w_cnt)

    def _produce_cached() -> None:
        fi = 0
        tk = GappedTracker(max_gap=config.gap, min_length=config.min_length)
        em = _SpanEmitter(min_length=config.min_length)
        is_face: dict[int, bool] = {}
        begun: set[int] = set()
        recent: dict[int, np.ndarray] = {}
        tk.mosaic_at = lambda f_idx, cells: _looks_mosaic_np(recent.get(f_idx), cells)

        def _face(tr: Track) -> bool:
            if tr.track_id not in is_face:
                is_face[tr.track_id] = is_face_track(tr)
            return is_face[tr.track_id]

        def _begin(tr: Track) -> None:
            if tr.track_id in begun:
                return
            begun.add(tr.track_id)
            p = tr.split_from
            if p is not None and not _face(tr) and not is_face.get(p.track_id, is_face_track(p)):
                tk.hand_in(tr, SEAM)
            tr.split_from = None

        def _close(tracks_list) -> None:
            for tr in tracks_list:
                _begin(tr)
                begun.discard(tr.track_id)
                verdict = _face(tr)
                ab = tr.absorbed_by
                if ab is not None and not verdict and not is_face.get(ab.track_id, is_face_track(ab)):
                    tk.hand_over(tr, SEAM)
                tr.absorbed_by = None
                is_face.pop(tr.track_id, None)
                if verdict:
                    pstats["face_tracks"].append(
                        (seg_start_frame + tr.start * stride, seg_start_frame + tr.end * stride)
                    )
                    continue
                pstats["n_tracks"] += 1
                pstats["tracks"].append((tr.start, tr.end))
                for job in em.close(tr):
                    source.put(job)

        try:
            while True:
                batch = prefetched.batch_q.get()
                if batch is None:
                    if prefetched.error is not None:
                        raise prefetched.error
                    break
                if fi + len(batch) > len(source.pending):
                    extra = fi + len(batch) - len(source.pending) + 256
                    with source.lock:
                        source.pending = np.concatenate([source.pending, np.zeros(extra, np.int32)])
                for frame in batch:
                    src_fi = seg_start_frame + fi * stride
                    # Lookup Stage-1 cached detections & scene cut (exact match or aligned stride neighbor)
                    dets = scan_dets.pop(src_fi, None)
                    if dets is None and stride > 1:
                        aligned = src_fi - (src_fi % stride)
                        dets = scan_dets.get(aligned, ())
                    elif dets is None:
                        dets = ()
                    cut = (src_fi in scan_cuts) or (stride > 1 and (src_fi - (src_fi % stride)) in scan_cuts)
                    if cut and fi > 0:
                        _close(tk.finish())
                    pstats["n_detections"] += len(dets)
                    recent[fi] = frame
                    recent.pop(fi - 2, None)
                    _close(tk.push(fi, dets))
                    for tr in tk.active:
                        for job in em.poll(tr, tk.confirmed[tr.track_id]):
                            _begin(tr)
                            if not _face(tr):
                                source.put(job)
                    source.advance(min([em.next_start(tr) for tr in tk.active] + [fi + 1]))
                    fi += 1
            _close(tk.finish())
        except BaseException as e:
            pstats.setdefault("error", e)
            prefetched.stop()
        finally:
            pstats["n_frames"] = fi
            source.close(fi)

    producer = threading.Thread(target=_produce_cached, name=f"tpu-track-{prefetched.seg_index}", daemon=True)
    producer.start()

    try:
        # TPU thread returns as soon as the final restoration job is enqueued into q_blend!
        touched_ref, finish_tail = _consume_stream_tpu(
            source,
            frames,
            vsr,
            ltx,
            seg_sink,
            ltx_min_size=config.ltx_min_size,
            vsr_batch=config.vsr_batch,
            max_ahead=max(window, frames.max_window // 2),
            layer_sink=None,
            tpu_lock=tpu_lock,
            defer_tail=True,
        )
    except BaseException:
        prefetched.stop()
        source.abort()
        producer.join(timeout=30)
        writer.abort()
        raise

    def _finish_stage4() -> tuple[int, int, int, list[tuple[int, int]], Path]:
        try:
            finish_tail()
            producer.join()
            if "error" in pstats:
                raise pstats["error"]
            if writer.n < seg_n_frames and last_frame[0] is not None:
                pad = seg_n_frames - writer.n
                writer.write(last_frame[0], times=pad)
                if on_frame_done:
                    on_frame_done(pad)
            writer.close()
            wrap_segment_to_ts(seg_dst, ts_dst, codec_name=gop_index.codec_name, ffmpeg=config.ffmpeg)
            return len(touched_ref) * stride, int(pstats["n_tracks"]), int(source.n_jobs), list(pstats["face_tracks"]), ts_dst
        except BaseException:
            prefetched.stop()
            source.abort()
            producer.join(timeout=30)
            writer.abort()
            raise

    return _finish_stage4


def _slice_scan_for_segments(
    segments: list,
    scan_dets: dict[int, list],
    scan_cuts: set[int],
    stride: int,
) -> tuple[dict[int, dict[int, list]], dict[int, set[int]]]:
    """Partition global Stage-1 detections/cuts per dirty segment so concurrent tail workers never race."""
    det_keys = sorted(scan_dets)
    cut_keys = sorted(scan_cuts)
    seg_dets: dict[int, dict[int, list]] = {}
    seg_cuts: dict[int, set[int]] = {}
    for seg_id, seg in enumerate(segments):
        if seg.kind != "dirty":
            continue
        lo = seg.start_frame - stride
        hi = seg.end_frame
        d_i0 = bisect.bisect_left(det_keys, lo)
        d_i1 = bisect.bisect_left(det_keys, hi)
        if d_i1 > d_i0:
            seg_dets[seg_id] = {k: scan_dets[k] for k in det_keys[d_i0:d_i1]}
        c_i0 = bisect.bisect_left(cut_keys, lo)
        c_i1 = bisect.bisect_left(cut_keys, hi)
        if c_i1 > c_i0:
            seg_cuts[seg_id] = set(cut_keys[c_i0:c_i1])
    return seg_dets, seg_cuts


def _load_restore_models(
    *,
    wdir: Path,
    version: str,
    use_ltx: bool,
    config: TpuConfig,
    dtype,
    ltx: JaxLtxRestorer | None,
    vsr: JaxVideoRestorer | None,
) -> tuple[JaxLtxRestorer | None, JaxVideoRestorer | None]:
    if use_ltx and ltx is None:
        ltx = JaxLtxRestorer(
            wdir,
            version=version,
            strength=config.ltx_strength,
            quant_mode=config.quant_mode,
            attention_backend=config.attention_backend,
            buckets=config.ltx_buckets,
            dtype=dtype,
            vae_tile_frames=config.vae_tile_frames,
        )
        if config.warm:
            ltx.warm(CLIP)
    if vsr is None and (not use_ltx or config.ltx_min_size > 0.0):
        vsr = JaxVideoRestorer(
            wdir,
            dtype=dtype,
            buckets=config.vsr_buckets,
            static_batch=config.vsr_batch,
            ltx=ltx,
            ltx_min_size=config.ltx_min_size,
        )
        if config.warm:
            vsr.warm(CANVAS_SIZE, CLIP)
    return ltx, vsr


def _try_smart_remux(
    *,
    active_src: Path,
    dst_path: Path,
    wdir: Path,
    version: str,
    use_ltx: bool,
    work: Path,
    info: dict,
    orig_bitrate: int,
    fps: float,
    stride: int,
    threshold: float,
    subs: Path | None,
    config: TpuConfig,
    dev_info,
    dtype,
    progress: Callable[[TpuProgressEvent], None] | None,
    detector: JaxMosaicDetector | None,
    restorer: JaxVideoRestorer | None,
    ltx_restorer: JaxLtxRestorer | None,
    t0: float,
) -> tuple[TpuRestoreResult | None, JaxMosaicDetector | None]:
    """Smart Remux entrypoint: defaults to scan-first pure LTX mode (zero ``tpu_lock`` contention)."""
    if config.scan_mode == "windowed":
        return _try_smart_remux_windowed(
            active_src=active_src,
            dst_path=dst_path,
            wdir=wdir,
            version=version,
            use_ltx=use_ltx,
            work=work,
            info=info,
            orig_bitrate=orig_bitrate,
            fps=fps,
            stride=stride,
            threshold=threshold,
            subs=subs,
            config=config,
            dev_info=dev_info,
            dtype=dtype,
            progress=progress,
            detector=detector,
            restorer=restorer,
            ltx_restorer=ltx_restorer,
            t0=t0,
        )
    return _try_smart_remux_all_first(
        active_src=active_src,
        dst_path=dst_path,
        wdir=wdir,
        version=version,
        use_ltx=use_ltx,
        work=work,
        info=info,
        orig_bitrate=orig_bitrate,
        fps=fps,
        stride=stride,
        threshold=threshold,
        subs=subs,
        config=config,
        dev_info=dev_info,
        dtype=dtype,
        progress=progress,
        detector=detector,
        restorer=restorer,
        ltx_restorer=ltx_restorer,
        t0=t0,
    )


def _try_smart_remux_all_first(
    *,
    active_src: Path,
    dst_path: Path,
    wdir: Path,
    version: str,
    use_ltx: bool,
    work: Path,
    info: dict,
    orig_bitrate: int,
    fps: float,
    stride: int,
    threshold: float,
    subs: Path | None,
    config: TpuConfig,
    dev_info,
    dtype,
    progress: Callable[[TpuProgressEvent], None] | None,
    detector: JaxMosaicDetector | None,
    restorer: JaxVideoRestorer | None,
    ltx_restorer: JaxLtxRestorer | None,
    t0: float,
) -> tuple[TpuRestoreResult | None, JaxMosaicDetector | None]:
    """Scan-first two-phase Smart Remux:
    1. Multi-way parallel ``fast_scan_mosaics`` across the full video (single unbroken track pass).
    2. Unload detector (frees HBM, eliminates all ``tpu_lock`` contention during restoration).
    3. Overlap Stage-2 ``SpanPrefetcher`` full-res decode & clean TS wrap with LTX/VSR loading & warm.
    4. Pure zero-lock Stage-3 TPU restore + Stage-4 async blend/encode/TS wrap -> lossless concat.
    """
    from tpu.smart_remux import (
        SpanPrefetcher,
        concat_gop_segments,
        extract_gop_spans,
        fast_scan_mosaics,
        index_gops,
        plan_gop_segments,
        wrap_segment_to_ts,
    )

    t_idx = time.time()
    gop_index = index_gops(active_src)
    if not gop_index.compatible:
        logger.info("TPU smart-remux skipped (%s); using full-stream restore", gop_index.reason)
        return None, detector

    vid_dur = float(info.get("duration") or (gop_index.total_frames / max(float(gop_index.avg_frame_rate), 1e-3)))
    logger.info(
        "TPU smart-remux (all-first): indexed %d closed GOPs (%d frames, %s %s %dx%d) in %.2fs",
        len(gop_index.gops),
        gop_index.total_frames,
        gop_index.codec_name,
        gop_index.profile,
        gop_index.width,
        gop_index.height,
        time.time() - t_idx,
    )

    if progress:
        progress(TpuProgressEvent(0.0, "loading_detector", 0, gop_index.total_frames))

    owns_detector = detector is None
    det = detector or JaxMosaicDetector(
        detector_onnx_path(wdir, version),
        threshold=threshold,
        backend=config.detector_backend,
        dtype=dtype,
    )

    t_remaster = time.time()

    def _scan_progress(pct: float, done: int, total: int, eta: float | None) -> None:
        if progress:
            progress(TpuProgressEvent(pct, "fast_scan", done, total, eta))

    scan = fast_scan_mosaics(
        active_src,
        gop_index,
        det,
        stride=stride,
        cut_tv=config.cut_tv,
        gap=config.gap,
        min_length=config.min_length,
        detect_batch=config.detect_batch,
        scan_workers=config.scan_workers,
        work_dir=work,
        ffmpeg=config.ffmpeg,
        progress=_scan_progress,
    )

    segments = plan_gop_segments(
        gop_index,
        scan.dirty_intervals,
        pad_frames=max(16, 8 * stride),
        merge_gap_gops=1,
    )
    dirty_frames = sum(s.n_frames for s in segments if s.kind == "dirty")
    clean_frames = sum(s.n_frames for s in segments if s.kind == "clean")
    n_dirty = sum(1 for s in segments if s.kind == "dirty")
    n_clean = sum(1 for s in segments if s.kind == "clean")
    logger.info(
        "TPU smart-remux S1 complete: %d frames scanned in %.1fs (%d worker(s), %.1fx realtime); %.1f%% dirty (%d dirty / %d clean span)",
        scan.n_scanned,
        scan.scan_s,
        scan.workers,
        vid_dur / max(scan.scan_s, 1e-3),
        100.0 * dirty_frames / max(1, gop_index.total_frames),
        n_dirty,
        n_clean,
    )

    # Free detector HBM before loading LTX / BasicVSR++ (or stream-copying clean video).
    if owns_detector:
        del det
        det = None
        gc.collect()

    if n_dirty == 0:
        if progress:
            progress(TpuProgressEvent(95.0, "remux", gop_index.total_frames, gop_index.total_frames, 1.0))
        _stream_copy_whole(
            active_src,
            dst_path,
            work=work,
            subtitles=subs,
            comment=_tpu_output_comment(version, config, use_ltx),
            ffmpeg=config.ffmpeg,
        )
        remaster_s = time.time() - t_remaster
        if progress:
            progress(TpuProgressEvent(100.0, "done", gop_index.total_frames, gop_index.total_frames, 0.0))
        return (
            TpuRestoreResult(
                output=str(dst_path),
                model=f"kiyo-{version}",
                device=dev_info.summary,
                duration_s=round(vid_dur, 2),
                frames=gop_index.total_frames,
                frames_touched=0,
                n_tracks=0,
                n_clips=0,
                remaster_s=round(remaster_s, 2),
                total_s=round(time.time() - t0, 2),
                width=gop_index.width,
                height=gop_index.height,
                fps=round(float(gop_index.avg_frame_rate), 3),
                output_bytes=dst_path.stat().st_size,
                realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
                face_tracks=[],
                patch="",
            ),
            None,
        )

    # Pre-slice detections/cuts per dirty segment so concurrent tail workers never mutate a shared dict.
    seg_dets_map, seg_cuts_map = _slice_scan_for_segments(
        segments, scan.detections_by_src_frame, scan.cuts_by_src_frame, stride
    )
    del scan

    # Avoid unnecessary remux copy when the whole file is a single dirty segment.
    if len(segments) == 1 and segments[0].start_frame == 0 and segments[0].end_frame == gop_index.total_frames:
        raw_parts = [active_src]
    else:
        raw_parts = extract_gop_spans(active_src, gop_index, segments, work / "gop_raw")

    window = max(CLIP, config.min_length - 1) + config.gap + 32
    restored_dir = work / "gop_restored"
    ts_dir = work / "ts_parts"
    restored_dir.mkdir(parents=True, exist_ok=True)
    ts_dir.mkdir(parents=True, exist_ok=True)
    encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tpu-encode")

    part_futures: dict[int, object] = {}
    ordered_segments: list[tuple[int, str]] = []
    dirty_items: list[tuple[int, object, Path]] = []
    for seg_id, (seg, raw_path) in enumerate(zip(segments, raw_parts)):
        ordered_segments.append((seg_id, seg.kind))
        if seg.kind == "clean":
            ts_path = ts_dir / f"part_{seg_id:04d}.ts"
            part_futures[seg_id] = encode_pool.submit(
                wrap_segment_to_ts, raw_path, ts_path, codec_name=gop_index.codec_name, ffmpeg=config.ffmpeg
            )
        else:
            dirty_items.append((seg_id, seg, raw_path))

    # Start Stage-2 full-res pre-decode BEFORE loading LTX so CPU decode overlaps with model load & warm!
    prefetcher = SpanPrefetcher(
        dirty_items,
        stride=stride,
        batch=config.detect_batch,
        budget_bytes=int(config.frame_budget_gb * (1 << 30)),
        min_window=window,
        ffmpeg=config.ffmpeg,
        prefetch_ahead=1,
    )

    src_bitrate = orig_bitrate or gop_index.bit_rate
    floor = config.min_bitrate * gop_index.height * gop_index.width / (1920 * 1080)
    cap = int(min(max(config.bitrate_factor * src_bitrate, floor), config.max_bitrate)) if src_bitrate else None
    if config.bitrate_mbps:
        cap = int(config.bitrate_mbps * 1e6)

    dirty_done = [0]
    done_lock = threading.Lock()
    t_dirty_start = [0.0]
    last_log = [0.0]

    def _on_dirty_frames(cnt: int) -> None:
        with done_lock:
            dirty_done[0] += cnt
            cur = dirty_done[0]
            now = time.time()
            approx_total = gop_index.total_frames
            approx_done = min(approx_total, clean_frames + cur)
            if progress and (now - last_log[0] > 2.0 or cur >= dirty_frames):
                last_log[0] = now
                rate = cur / max(now - t_dirty_start[0], 1e-3)
                eta = max(0.0, dirty_frames - cur) / max(rate, 1e-3)
                progress(
                    TpuProgressEvent(
                        min(99.0, 100.0 * approx_done / max(approx_total, 1)),
                        "remaster",
                        approx_done,
                        approx_total,
                        eta,
                    )
                )

    try:
        if progress:
            progress(TpuProgressEvent(0.0, "loading_models", 0, gop_index.total_frames))
        ltx, vsr = _load_restore_models(
            wdir=wdir,
            version=version,
            use_ltx=use_ltx,
            config=config,
            dtype=dtype,
            ltx=ltx_restorer,
            vsr=restorer,
        )
        t_dirty_start[0] = time.time()

        # Stage 3: Zero tpu_lock contention — TPU exclusively runs LTX / BasicVSR++!
        dirty_idx = 0
        while True:
            pf = prefetcher.get_next()
            if pf is None:
                break
            dirty_idx += 1
            seg = pf.segment
            out_part = restored_dir / f"seg_{pf.seg_index:04d}_restored.mp4"
            ts_part = ts_dir / f"part_{pf.seg_index:04d}.ts"
            logger.info(
                "TPU S3 restoring dirty span #%d/%d (frames %d..%d, %d frames / %.1fs, prefetched=%d)",
                dirty_idx,
                n_dirty,
                seg.start_frame,
                seg.end_frame,
                seg.n_frames,
                seg.n_frames / max(float(gop_index.avg_frame_rate), 1e-3),
                pf.frames.decoded,
            )
            finish_fn = _restore_dirty_segment_decoupled(
                pf,
                out_part,
                ts_part,
                gop_index=gop_index,
                stride=stride,
                cap=cap,
                config=config,
                scan_dets=seg_dets_map.pop(pf.seg_index, {}),
                scan_cuts=seg_cuts_map.pop(pf.seg_index, set()),
                vsr=vsr,
                ltx=ltx,
                tpu_lock=None,
                on_frame_done=_on_dirty_frames,
            )
            part_futures[pf.seg_index] = encode_pool.submit(finish_fn)

        total_touched = 0
        total_tracks = 0
        total_clips = 0
        all_faces: list[tuple[int, int]] = []
        final_ts_parts: list[Path] = []
        for seg_id, kind in ordered_segments:
            res = part_futures[seg_id].result()
            if kind == "clean":
                final_ts_parts.append(res)
            else:
                touched_n, tracks_n, clips_n, faces, ts_p = res
                total_touched += touched_n
                total_tracks += tracks_n
                total_clips += clips_n
                all_faces.extend(faces)
                final_ts_parts.append(ts_p)
    except BaseException:
        prefetcher.abort()
        encode_pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        encode_pool.shutdown(wait=True)

    logger.info(
        "TPU smart-remux summary: %d dirty span(s) (%.1f%%), %d clean span(s) (%.1f%% lossless GOP copy)",
        n_dirty,
        100.0 * dirty_frames / max(1, gop_index.total_frames),
        n_clean,
        100.0 * clean_frames / max(1, gop_index.total_frames),
    )

    if progress:
        progress(TpuProgressEvent(99.0, "remux", gop_index.total_frames, gop_index.total_frames, 2.0))
    t_cat = time.time()
    concat_gop_segments(
        final_ts_parts,
        active_src,
        dst_path,
        codec_name=gop_index.codec_name,
        work_dir=work,
        subtitles=subs,
        comment=_tpu_output_comment(version, config, use_ltx),
        ffmpeg=config.ffmpeg,
    )
    logger.info("TPU smart-remux: lossless concat finished in %.2fs", time.time() - t_cat)

    remaster_s = time.time() - t_remaster
    if progress:
        progress(TpuProgressEvent(100.0, "done", gop_index.total_frames, gop_index.total_frames, 0.0))

    return (
        TpuRestoreResult(
            output=str(dst_path),
            model=f"kiyo-{version}",
            device=dev_info.summary,
            duration_s=round(vid_dur, 2),
            frames=gop_index.total_frames,
            frames_touched=total_touched,
            n_tracks=total_tracks,
            n_clips=total_clips,
            remaster_s=round(remaster_s, 2),
            total_s=round(time.time() - t0, 2),
            width=gop_index.width,
            height=gop_index.height,
            fps=round(float(gop_index.avg_frame_rate), 3),
            output_bytes=dst_path.stat().st_size,
            realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
            face_tracks=all_faces,
            patch="",
        ),
        None,
    )


def _try_smart_remux_windowed(
    *,
    active_src: Path,
    dst_path: Path,
    wdir: Path,
    version: str,
    use_ltx: bool,
    work: Path,
    info: dict,
    orig_bitrate: int,
    fps: float,
    stride: int,
    threshold: float,
    subs: Path | None,
    config: TpuConfig,
    dev_info,
    dtype,
    progress: Callable[[TpuProgressEvent], None] | None,
    detector: JaxMosaicDetector | None,
    restorer: JaxVideoRestorer | None,
    ltx_restorer: JaxLtxRestorer | None,
    t0: float,
) -> tuple[TpuRestoreResult | None, JaxMosaicDetector | None]:
    """Opt-in windowed 4-stage pipeline (``--scan-mode windowed``):
    S1 (burst W0 -> throttled lookahead background scan) -> S2 (RAM pre-decode)
    -> S3 (TPU restore reusing S1 detections) -> S4 (async blend + encode + TS wrap).
    """
    from tpu.smart_remux import (
        DynamicSpanPrefetcher,
        WindowedScanScheduler,
        concat_gop_segments,
        index_gops,
        wrap_segment_to_ts,
    )

    t_idx = time.time()
    gop_index = index_gops(active_src)
    if not gop_index.compatible:
        logger.info("TPU smart-remux skipped (%s); using full-stream restore", gop_index.reason)
        return None, detector

    vid_dur = float(info.get("duration") or (gop_index.total_frames / max(float(gop_index.avg_frame_rate), 1e-3)))
    logger.info(
        "TPU smart-remux (windowed): indexed %d closed GOPs (%d frames, %s %s %dx%d) in %.2fs",
        len(gop_index.gops),
        gop_index.total_frames,
        gop_index.codec_name,
        gop_index.profile,
        gop_index.width,
        gop_index.height,
        time.time() - t_idx,
    )

    if progress:
        progress(TpuProgressEvent(0.0, "loading_detector", 0, gop_index.total_frames))

    det = detector or JaxMosaicDetector(
        detector_onnx_path(wdir, version),
        threshold=threshold,
        backend=config.detector_backend,
        dtype=dtype,
    )

    t_remaster = time.time()
    # Only share tpu_lock between S1 and S3 when detection actually runs on TPU.
    tpu_lock = threading.Lock() if getattr(det, "backend_used", None) == "jax" else None
    sched_lock = tpu_lock if tpu_lock is not None else threading.Lock()

    def _scan_progress(pct: float, done: int, total: int, eta: float | None) -> None:
        if progress:
            progress(TpuProgressEvent(pct, "fast_scan", done, total, eta))

    scheduler = WindowedScanScheduler(
        active_src,
        gop_index,
        det,
        tpu_lock=sched_lock,
        stride=stride,
        cut_tv=config.cut_tv,
        gap=config.gap,
        min_length=config.min_length,
        work_dir=work,
        ffmpeg=config.ffmpeg,
        window_s=config.scan_window_s,
        lookahead_windows=config.lookahead_windows,
        burst_workers=config.scan_workers,
        progress=_scan_progress,
    )

    # Single-window short video fast check: fall back cleanly to single-pass if >85% dirty
    first_win = None
    if len(scheduler.windows) == 1:
        first_win = scheduler.get_next_window()
        if first_win is not None:
            w_dirty = sum(s.n_frames for s in first_win.segments if s.kind == "dirty")
            if w_dirty == 0:
                if progress:
                    progress(TpuProgressEvent(95.0, "remux", gop_index.total_frames, gop_index.total_frames, 1.0))
                _stream_copy_whole(
                    active_src,
                    dst_path,
                    work=work,
                    subtitles=subs,
                    comment=_tpu_output_comment(version, config, use_ltx),
                    ffmpeg=config.ffmpeg,
                )
                remaster_s = time.time() - t_remaster
                if progress:
                    progress(TpuProgressEvent(100.0, "done", gop_index.total_frames, gop_index.total_frames, 0.0))
                return (
                    TpuRestoreResult(
                        output=str(dst_path),
                        model=f"kiyo-{version}",
                        device=dev_info.summary,
                        duration_s=round(vid_dur, 2),
                        frames=gop_index.total_frames,
                        frames_touched=0,
                        n_tracks=0,
                        n_clips=0,
                        remaster_s=round(remaster_s, 2),
                        total_s=round(time.time() - t0, 2),
                        width=gop_index.width,
                        height=gop_index.height,
                        fps=round(float(gop_index.avg_frame_rate), 3),
                        output_bytes=dst_path.stat().st_size,
                        realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
                        face_tracks=[],
                        patch="",
                    ),
                    det,
                )
            if w_dirty / max(1, gop_index.total_frames) > 0.85:
                logger.info(
                    "TPU smart-remux: single-window video is %.1f%% dirty (>85%%); using single-pass full restore",
                    100.0 * w_dirty / max(1, gop_index.total_frames),
                )
                return None, det

    window = max(CLIP, config.min_length - 1) + config.gap + 32
    prefetcher = DynamicSpanPrefetcher(
        stride=stride,
        batch=config.detect_batch,
        budget_bytes=int(config.frame_budget_gb * (1 << 30)),
        min_window=window,
        ffmpeg=config.ffmpeg,
        prefetch_ahead=1,
    )
    restored_dir = work / "gop_restored"
    ts_dir = work / "ts_parts"
    restored_dir.mkdir(parents=True, exist_ok=True)
    ts_dir.mkdir(parents=True, exist_ok=True)
    encode_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tpu-encode")

    state_lock = threading.Lock()
    part_futures: dict[int, object] = {}
    ordered_segments: list[tuple[int, str]] = []
    bridge_err: list[BaseException] = []
    stats_acc = {"dirty_frames": 0, "clean_frames": 0, "n_dirty": 0, "n_clean": 0}

    def _dispatch_window(sw) -> None:
        for seg, raw_path in zip(sw.segments, sw.part_paths):
            with state_lock:
                seg_id = len(ordered_segments)
                ordered_segments.append((seg_id, seg.kind))
                if seg.kind == "clean":
                    stats_acc["clean_frames"] += seg.n_frames
                    stats_acc["n_clean"] += 1
                    ts_path = ts_dir / f"part_{seg_id:04d}.ts"
                    part_futures[seg_id] = encode_pool.submit(
                        wrap_segment_to_ts, raw_path, ts_path, codec_name=gop_index.codec_name, ffmpeg=config.ffmpeg
                    )
                else:
                    stats_acc["dirty_frames"] += seg.n_frames
                    stats_acc["n_dirty"] += 1
            if seg.kind == "dirty":
                prefetcher.submit(seg_id, seg, raw_path, sw.detections_by_src_frame, sw.cuts_by_src_frame)

    def _bridge_loop() -> None:
        try:
            if first_win is not None:
                _dispatch_window(first_win)
            else:
                while True:
                    sw = scheduler.get_next_window()
                    if sw is None:
                        break
                    _dispatch_window(sw)
        except BaseException as e:
            bridge_err.append(e)
        finally:
            prefetcher.finish_inputs()

    bridge = threading.Thread(target=_bridge_loop, name="tpu-s1-s2-bridge", daemon=True)
    bridge.start()

    src_bitrate = orig_bitrate or gop_index.bit_rate
    floor = config.min_bitrate * gop_index.height * gop_index.width / (1920 * 1080)
    cap = int(min(max(config.bitrate_factor * src_bitrate, floor), config.max_bitrate)) if src_bitrate else None
    if config.bitrate_mbps:
        cap = int(config.bitrate_mbps * 1e6)

    ltx = ltx_restorer
    vsr = restorer
    models_loaded = False
    dirty_done = [0]
    done_lock = threading.Lock()
    t_dirty_start = [0.0]
    last_log = [0.0]

    def _on_dirty_frames(cnt: int) -> None:
        with done_lock:
            dirty_done[0] += cnt
            cur = dirty_done[0]
            now = time.time()
            with state_lock:
                known_dirty = max(stats_acc["dirty_frames"], cur)
                known_clean = stats_acc["clean_frames"]
            # Estimate total progress cleanly as (clean_frames_skipped + dirty_done) / total_frames
            approx_total = gop_index.total_frames
            approx_done = min(approx_total, known_clean + cur)
            if progress and (now - last_log[0] > 2.0 or cur >= known_dirty):
                last_log[0] = now
                rate = cur / max(now - t_dirty_start[0], 1e-3)
                eta = max(0.0, known_dirty - cur) / max(rate, 1e-3)
                progress(
                    TpuProgressEvent(
                        min(99.0, 100.0 * approx_done / max(approx_total, 1)),
                        "remaster",
                        approx_done,
                        approx_total,
                        eta,
                    )
                )

    try:
        # Stage 3: Dedicated TPU loop — pulls pre-decoded dirty spans as S1 discovers them!
        dirty_idx = 0
        while True:
            pf = prefetcher.get_next()
            if pf is None:
                break
            if not models_loaded:
                # Lazy-load LTX + BasicVSR++ ONCE on the very first dirty span (while pf decodes in RAM!)
                if progress:
                    progress(TpuProgressEvent(0.0, "loading_models", 0, gop_index.total_frames))
                if tpu_lock is not None:
                    with tpu_lock:
                        ltx, vsr = _load_restore_models(
                            wdir=wdir,
                            version=version,
                            use_ltx=use_ltx,
                            config=config,
                            dtype=dtype,
                            ltx=ltx,
                            vsr=vsr,
                        )
                else:
                    ltx, vsr = _load_restore_models(
                        wdir=wdir,
                        version=version,
                        use_ltx=use_ltx,
                        config=config,
                        dtype=dtype,
                        ltx=ltx,
                        vsr=vsr,
                    )
                models_loaded = True
                t_dirty_start[0] = time.time()

            dirty_idx += 1
            seg = pf.segment
            out_part = restored_dir / f"seg_{pf.seg_index:04d}_restored.mp4"
            ts_part = ts_dir / f"part_{pf.seg_index:04d}.ts"
            logger.info(
                "TPU S3 restoring dirty span #%d (frames %d..%d, %d frames / %.1fs, prefetched=%d)",
                dirty_idx,
                seg.start_frame,
                seg.end_frame,
                seg.n_frames,
                seg.n_frames / max(float(gop_index.avg_frame_rate), 1e-3),
                pf.frames.decoded,
            )
            finish_fn = _restore_dirty_segment_decoupled(
                pf,
                out_part,
                ts_part,
                gop_index=gop_index,
                stride=stride,
                cap=cap,
                config=config,
                scan_dets=pf.scan_dets,
                scan_cuts=pf.scan_cuts,
                vsr=vsr,
                ltx=ltx,
                tpu_lock=tpu_lock,
                on_frame_done=_on_dirty_frames,
            )
            fut = encode_pool.submit(finish_fn)
            with state_lock:
                part_futures[pf.seg_index] = fut

        bridge.join()
        if bridge_err:
            raise bridge_err[0]

        # Entire video had 0 dirty spans across all windows -> stream-copy without ever loading LTX/VSR!
        if dirty_idx == 0:
            encode_pool.shutdown(wait=False, cancel_futures=True)
            if progress:
                progress(TpuProgressEvent(95.0, "remux", gop_index.total_frames, gop_index.total_frames, 1.0))
            _stream_copy_whole(
                active_src,
                dst_path,
                work=work,
                subtitles=subs,
                comment=_tpu_output_comment(version, config, use_ltx),
                ffmpeg=config.ffmpeg,
            )
            remaster_s = time.time() - t_remaster
            if progress:
                progress(TpuProgressEvent(100.0, "done", gop_index.total_frames, gop_index.total_frames, 0.0))
            return (
                TpuRestoreResult(
                    output=str(dst_path),
                    model=f"kiyo-{version}",
                    device=dev_info.summary,
                    duration_s=round(vid_dur, 2),
                    frames=gop_index.total_frames,
                    frames_touched=0,
                    n_tracks=0,
                    n_clips=0,
                    remaster_s=round(remaster_s, 2),
                    total_s=round(time.time() - t0, 2),
                    width=gop_index.width,
                    height=gop_index.height,
                    fps=round(float(gop_index.avg_frame_rate), 3),
                    output_bytes=dst_path.stat().st_size,
                    realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
                    face_tracks=[],
                    patch="",
                ),
                det,
            )

        # Drain Stage-4 background blend + encode + TS-wrap jobs in exact global order
        total_touched = 0
        total_tracks = 0
        total_clips = 0
        all_faces: list[tuple[int, int]] = []
        final_ts_parts: list[Path] = []
        for seg_id, kind in ordered_segments:
            res = part_futures[seg_id].result()
            if kind == "clean":
                final_ts_parts.append(res)
            else:
                touched_n, tracks_n, clips_n, faces, ts_p = res
                total_touched += touched_n
                total_tracks += tracks_n
                total_clips += clips_n
                all_faces.extend(faces)
                final_ts_parts.append(ts_p)
    except BaseException:
        scheduler.abort()
        prefetcher.abort()
        bridge.join(timeout=5.0)
        encode_pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        encode_pool.shutdown(wait=True)

    logger.info(
        "TPU smart-remux summary: %d dirty span(s) (%.1f%%), %d clean span(s) (%.1f%% lossless GOP copy)",
        stats_acc["n_dirty"],
        100.0 * stats_acc["dirty_frames"] / max(1, gop_index.total_frames),
        stats_acc["n_clean"],
        100.0 * stats_acc["clean_frames"] / max(1, gop_index.total_frames),
    )

    if progress:
        progress(TpuProgressEvent(99.0, "remux", gop_index.total_frames, gop_index.total_frames, 2.0))
    t_cat = time.time()
    concat_gop_segments(
        final_ts_parts,
        active_src,
        dst_path,
        codec_name=gop_index.codec_name,
        work_dir=work,
        subtitles=subs,
        comment=_tpu_output_comment(version, config, use_ltx),
        ffmpeg=config.ffmpeg,
    )
    logger.info("TPU smart-remux: lossless concat finished in %.2fs", time.time() - t_cat)

    remaster_s = time.time() - t_remaster
    if progress:
        progress(TpuProgressEvent(100.0, "done", gop_index.total_frames, gop_index.total_frames, 0.0))

    return (
        TpuRestoreResult(
            output=str(dst_path),
            model=f"kiyo-{version}",
            device=dev_info.summary,
            duration_s=round(vid_dur, 2),
            frames=gop_index.total_frames,
            frames_touched=total_touched,
            n_tracks=total_tracks,
            n_clips=total_clips,
            remaster_s=round(remaster_s, 2),
            total_s=round(time.time() - t0, 2),
            width=gop_index.width,
            height=gop_index.height,
            fps=round(float(gop_index.avg_frame_rate), 3),
            output_bytes=dst_path.stat().st_size,
            realtime_ratio=round(vid_dur / max(remaster_s, 1e-3), 3),
            face_tracks=all_faces,
            patch="",
        ),
        det,
    )


def _consume_stream_tpu(
    source: _JobSource,
    frames: TpuFrameStore,
    vsr: JaxVideoRestorer | None,
    ltx: JaxLtxRestorer | None,
    sink,
    *,
    ltx_min_size: float,
    vsr_batch: int,
    max_ahead: int,
    layer_sink=None,
    tpu_lock: threading.Lock | None = None,
    defer_tail: bool = False,
):
    """Consume mosaic restoration jobs on TPU while overlapping blending & FFmpeg encoding."""
    frame_hw = frames.hw
    acc: dict = {}
    touched: set[int] = set()
    nxt = 0
    q_blend: queue.Queue = queue.Queue(maxsize=16)
    err: list[BaseException] = []

    def flush() -> None:
        nonlocal nxt
        while True:
            with source.lock:
                if not (nxt < source.frontier and nxt < len(source.pending) and source.pending[nxt] == 0):
                    break
                trs = source.by_frame.pop(nxt, ())
            f = frames[nxt]
            layer = {} if layer_sink else None
            if trs and _blend_frame_np(
                nxt,
                sorted(trs, key=lambda t: (nxt in t.fade, t.start, t.track_id)),
                acc,
                f,
                frame_hw,
                layer,
            ):
                touched.add(nxt)
            if layer_sink:
                layer_sink(nxt, layer)
            sink(nxt, f)
            frames.release(nxt)
            nxt += 1

    def tail_worker() -> None:
        try:
            while True:
                try:
                    item = q_blend.get(timeout=0.2)
                except queue.Empty:
                    if err:
                        return
                    flush()
                    continue
                if item is None or err:
                    return
                tr, sp, wts, pads, sizes, rects, restored = item
                for k, fi in enumerate(sp):
                    w = wts.get(fi, 0.0)
                    if w <= 0:
                        continue
                    part = (w, restored[k], pads[k], sizes[k], rects[k])
                    acc.setdefault((tr.track_id, fi), []).append(part)
                with source.lock:
                    for fi in sp:
                        source.pending[fi] -= 1
                flush()
        except BaseException as e:
            err.append(e)

    tail = threading.Thread(target=tail_worker, daemon=True)
    tail.start()

    leads: dict[tuple[int, int], dict] = {}
    pending_full: list = []
    # Async inter-clip LTX overlap (all-first mode where tpu_lock is None):
    # Enqueue clip[k+1]'s H2D + VAE encode immediately after clip[k]'s decode, hiding
    # clip[k]'s D2H + keep_lead + clip[k+1]'s lead_canvas_np behind TPU VAE encode (~37 ms/clip saved).
    async_ltx = (
        ltx is not None
        and tpu_lock is None
        and hasattr(ltx, "encode_canvas_async")
        and hasattr(ltx, "denoise_decode_async")
        and hasattr(ltx, "finish_restore_async")
    )
    pending_ltx: list = []  # at most 1 in-flight (tr, sp, wts, cc, restore_handle)
    # 1-deep CPU clip prefetch: build the next clip's input canvas while TPU executes the current clip.
    prep_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tpu-prep")
    prefetched: deque[tuple[tuple, Future[ClipCanvas] | None]] = deque()
    source_eof = False

    def _put_blend_item(item) -> None:
        while not err:
            try:
                q_blend.put(item, timeout=2.0)
                return
            except queue.Full:
                continue

    def _flush_pending_ltx() -> None:
        if not pending_ltx:
            return
        p_tr, p_sp, p_wts, p_cc, p_handle = pending_ltx.pop()
        restored = ltx.finish_restore_async(p_handle)
        if p_wts.get(p_sp[-1], 1.0) < 1.0:
            leads[(p_tr.track_id, p_sp[-1] - SEAM + 1)] = keep_lead(p_cc, restored)
        _put_blend_item((p_tr, p_sp, p_wts, p_cc.pads, p_cc.sizes, p_cc.rects, restored))

    def _is_ltx_job(job: tuple) -> bool:
        return ltx is not None and _routes_to_ltx(job[1], job[2], ltx_min_size, frame_hw[0])

    def _submit_canvas_prep(job: tuple) -> Future[ClipCanvas]:
        _, tr, sp, _ = job
        if _is_ltx_job(job):
            return prep_pool.submit(build_fixed_canvas_np, tr, sp, frames, ltx.canvas)
        return prep_pool.submit(build_clip_canvas_np, tr, sp, frames, CANVAS_SIZE)

    def _peek_prefetch() -> None:
        nonlocal source_eof
        if source_eof or prefetched or err:
            return
        try:
            nxt_job = source.q.get_nowait()
        except queue.Empty:
            return
        if nxt_job is None:
            source_eof = True
            return
        if nxt_job[0] - nxt > max_ahead:
            prefetched.append((nxt_job, None))
            return
        prefetched.append((nxt_job, _submit_canvas_prep(nxt_job)))

    def run_group(group: list, prebuilt: list[ClipCanvas | None] | None = None) -> None:
        to_ltx = [_is_ltx_job(j) for j in group]
        ccs: list[ClipCanvas | None] = [None] * len(group)
        outs: list[np.ndarray | None] = [None] * len(group)

        small_idxs = [k for k, flag in enumerate(to_ltx) if not flag]
        if small_idxs:
            _flush_pending_ltx()
            if vsr is None:
                raise RuntimeError("Small mosaic routed to BasicVSR++ but JaxVideoRestorer was not loaded")
            for k in small_idxs:
                if prebuilt is not None and prebuilt[k] is not None:
                    ccs[k] = prebuilt[k]
                else:
                    _, tr, sp, _ = group[k]
                    ccs[k] = build_clip_canvas_np(tr, sp, frames, CANVAS_SIZE)
            _peek_prefetch()
            if tpu_lock is not None:
                with tpu_lock:
                    res = vsr.restore_canvases([ccs[k].crops for k in small_idxs])
            else:
                res = vsr.restore_canvases([ccs[k].crops for k in small_idxs])
            for k, r in zip(small_idxs, res):
                outs[k] = r
                leads.pop((group[k][1].track_id, group[k][2][0]), None)

        for k in (k for k, flag in enumerate(to_ltx) if flag):
            _, tr, sp, wts = group[k]
            tr.ltx_frames.update(sp)
            if prebuilt is not None and prebuilt[k] is not None:
                ccs[k] = prebuilt[k]
            else:
                ccs[k] = build_fixed_canvas_np(tr, sp, frames, ltx.canvas)
            if async_ltx:
                # 1. Enqueue H2D + VAE encode for THIS clip immediately (independent of prev clip's lead!)
                enc = ltx.encode_canvas_async(ccs[k].crops)
                # 2. While TPU executes enc(this), finish prev clip's D2H + keep_lead + blend handoff
                _flush_pending_ltx()
                # 3. Build this clip's lead on CPU (still overlapped with TPU enc!) and prefetch next clip
                prev = leads.pop((tr.track_id, sp[0]), None)
                lead = lead_canvas_np(prev, ccs[k], frames, ltx.canvas) if prev else None
                _peek_prefetch()
                # 4. Enqueue lead9 + DiT + decode asynchronously; D2H will overlap with next clip's encode
                handle = ltx.denoise_decode_async(enc, lead)
                pending_ltx.append((tr, sp, wts, ccs[k], handle))
            else:
                prev = leads.pop((tr.track_id, sp[0]), None)
                lead = lead_canvas_np(prev, ccs[k], frames, ltx.canvas) if prev else None
                _peek_prefetch()
                if tpu_lock is not None:
                    with tpu_lock:
                        outs[k] = ltx.restore_clip(tr, sp, ccs[k], lead)
                else:
                    outs[k] = ltx.restore_clip(tr, sp, ccs[k], lead)
                if wts.get(sp[-1], 1.0) < 1.0:
                    leads[(tr.track_id, sp[-1] - SEAM + 1)] = keep_lead(ccs[k], outs[k])

        for (_, tr, sp, wts), cc, restored in zip(group, ccs, outs):
            if restored is None:
                continue
            # Do not retain the input crop video in the blend queue.
            _put_blend_item((tr, sp, wts, cc.pads, cc.sizes, cc.rects, restored))

    def run_full() -> None:
        nonlocal pending_full
        grp, pending_full = pending_full, []
        jobs = [item[0] for item in grp]
        while jobs[0][0] - nxt > max_ahead and not err:
            _flush_pending_ltx()
            time.sleep(0.02)
        built = [fut.result() if fut is not None else None for _, fut in grp]
        run_group(jobs, built)

    try:
        while not err:
            if prefetched:
                job, cc_fut = prefetched.popleft()
            elif source_eof:
                break
            else:
                try:
                    job = source.q.get(timeout=0.05 if pending_ltx else 0.5)
                except queue.Empty:
                    if pending_full:
                        run_full()
                    elif pending_ltx:
                        _flush_pending_ltx()
                    continue
                cc_fut = None
            if job is None:
                source_eof = True
                break
            # LTX restores one canvas at a time. Waiting for a BasicVSR++
            # batch holds several full crop videos and delays the first result.
            is_ltx = _is_ltx_job(job)
            if len(job[2]) == CLIP and not is_ltx:
                pending_full.append((job, cc_fut))
                if len(pending_full) >= max(1, vsr_batch):
                    run_full()
            else:
                if ltx is not None and any(item[0][1] is job[1] for item in pending_full):
                    run_full()
                while job[0] - nxt > max_ahead and not err:
                    if pending_full:
                        run_full()
                    elif pending_ltx:
                        _flush_pending_ltx()
                    else:
                        time.sleep(0.02)
                cc_ready = cc_fut.result() if cc_fut is not None else None
                run_group([job], [cc_ready] if cc_ready is not None else None)
        if pending_full and not err:
            run_full()
        if pending_ltx and not err:
            _flush_pending_ltx()
    except BaseException as e:
        err.append(e)
        while True:
            try:
                q_blend.put(None, timeout=2.0)
                break
            except queue.Full:
                break
        tail.join(timeout=60)
        raise
    finally:
        prep_pool.shutdown(wait=True)

    while True:
        try:
            q_blend.put(None, timeout=2.0)
            break
        except queue.Full:
            if err:
                break

    def _finish_tail() -> set[int]:
        tail.join()
        if err:
            raise err[0]
        flush()
        return touched

    if defer_tail:
        return touched, _finish_tail
    return _finish_tail()
