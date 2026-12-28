"""Decoupled multi-way parallel fast scan + RAM pre-decode + lossless GOP smart remux for TPU VMs.

4-stage decoupled architecture designed to keep the TPU chip 100% saturated on 44-96 vCPU /
180+ GB RAM Cloud TPU and Colab TPU VMs (no NVDEC / NVENC):

1. **Stage 1 — Multi-way parallel low-res (384x384) fast scan**:
   Splits closed GOPs into ``W`` shards (single ~0.5s PyAV pass) and runs ``W`` parallel
   FFmpeg ``384x384`` decoders feeding TPU RF-DETR (~45x-65x realtime on 1080p60).
   Caches per-frame detections and scene-cut flags in RAM so Stage 3 NEVER re-runs RF-DETR.
   By default (``--scan-mode all-first``), Stage 1 completes across the whole video and
   unloads the detector before Stage 3 starts, giving Stage 3 true zero ``tpu_lock`` contention
   and more HBM headroom. Opt-in ``--scan-mode windowed`` overlaps S1/S3 using ``tpu_lock``.
2. **Stage 2 — Decoupled in-memory pre-decode prefetcher (``SpanPrefetcher``)**:
   Starts decoding dirty GOP spans into bounded RAM ring buffers immediately (overlapping
   with LTX/BasicVSR++ model loading and with TPU restoration of earlier spans).
3. **Stage 3 — Dedicated TPU restoration loop**:
   Reuses Stage-1 detections (only running full-res ``_looks_mosaic_np`` on candidate frames),
   builds crops in parallel on CPU (with 1-deep clip prefetch), runs TPU LTX/BasicVSR++ with
   zero ``tpu_lock`` contention (in default ``all-first`` mode), and hands off finished clips
   without waiting for blend tail or ``libx264`` flush.
4. **Stage 4 — Decoupled async blend + encode + Annex-B TS wrap pool**:
   Background CPU workers finish blending, encode dirty spans with matched codec/profile/color/
   timescale/fps (``sps-id=1:repeat-headers=1``), and wrap clean/restored spans to ``.ts``
   concurrently while the TPU already processes the next dirty span.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from kukkiri.errors import FFmpegError, NoVideoTrack
from kukkiri.video_io import MP4_AUDIO, probe, subtitle_codecs, subtitle_options
from tpu.video_io import (
    EVEN,
    FROM_BGR,
    TpuFrameStore,
    _audio_codecs,
    _cpu_threads,
    _enlarge_pipe,
    _filter_threads,
    ensure_muxable_audio,
)

logger = logging.getLogger(__name__)

_SUPPORTED_CODECS = ("h264", "hevc")
_SUPPORTED_PIX_FMTS = ("yuv420p", "yuvj420p", "yuv420p10le")
_X264_PROFILES = {
    "baseline": "baseline",
    "constrained baseline": "baseline",
    "main": "main",
    "high": "high",
    "high 10": "high10",
}
_X265_PROFILES = {
    "main": "main",
    "main 10": "main10",
}
_VALID_COLOR_VALUES = frozenset({
    "bt709", "bt470bg", "smpte170m", "smpte240m", "bt2020", "bt2020nc", "bt2020c",
    "bt2020-10", "bt2020-12", "smpte2084", "arib-std-b67", "iec61966-2-1", "fcc",
})


@dataclass(frozen=True)
class GopInfo:
    index: int
    start_frame: int  # inclusive, in source decode packet order
    end_frame: int    # exclusive
    start_pts: int
    start_dts: int
    end_pts: int
    duration_s: float
    is_open: bool = False

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class GopIndex:
    codec_name: str
    profile: str
    pix_fmt: str
    width: int
    height: int
    sar: Fraction | None
    time_base: Fraction
    avg_frame_rate: Fraction
    color_primaries: str | None
    color_trc: str | None
    colorspace: str | None
    bit_rate: int
    total_frames: int
    gops: tuple[GopInfo, ...]
    compatible: bool
    reason: str = ""


@dataclass(frozen=True)
class GopSegment:
    kind: str         # "clean" or "dirty"
    start_gop: int    # inclusive
    end_gop: int      # exclusive
    start_frame: int  # inclusive, source frame index
    end_frame: int    # exclusive

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame


@dataclass
class ScanResult:
    dirty_intervals: list[tuple[int, int]]
    detections_by_src_frame: dict[int, list]
    cuts_by_src_frame: set[int]
    n_scanned: int
    scan_s: float
    workers: int


@dataclass
class ScannedWindow:
    win_index: int
    window: GopSegment
    segments: list[GopSegment]
    part_paths: list[Path]
    detections_by_src_frame: dict[int, list]
    cuts_by_src_frame: set[int]
    n_scanned: int
    scan_s: float
    mode: str  # "burst" or "bg"


def partition_gop_windows(gop_index: GopIndex, window_s: float = 120.0) -> list[GopSegment]:
    """Partition closed GOPs into sequential ~``window_s``-second windows aligned to GOP boundaries."""
    gops = gop_index.gops
    n_gops = len(gops)
    if n_gops == 0:
        return []
    target_s = max(10.0, float(window_s))
    windows: list[GopSegment] = []
    i = 0
    while i < n_gops:
        j = i + 1
        acc_s = gops[i].duration_s
        while j < n_gops and acc_s < target_s:
            acc_s += gops[j].duration_s
            j += 1
        windows.append(
            GopSegment(
                kind="window",
                start_gop=i,
                end_gop=j,
                start_frame=gops[i].start_frame,
                end_frame=gops[j - 1].end_frame,
            )
        )
        i = j

    # Fold a tiny tail window (<35% of target duration) into the previous window
    if len(windows) >= 2:
        last = windows[-1]
        last_dur = sum(gops[g].duration_s for g in range(last.start_gop, last.end_gop))
        if last_dur < target_s * 0.35:
            prev = windows[-2]
            windows[-2] = GopSegment(
                kind="window",
                start_gop=prev.start_gop,
                end_gop=last.end_gop,
                start_frame=prev.start_frame,
                end_frame=last.end_frame,
            )
            windows.pop()
    return windows


def plan_gop_segments_for_window(
    gop_index: GopIndex,
    window: GopSegment,
    dirty_intervals: list[tuple[int, int]],
    *,
    pad_frames: int = 16,
    merge_gap_gops: int = 1,
) -> list[GopSegment]:
    """Partition GOPs within a single ``window`` into alternating ``clean`` and ``dirty`` spans."""
    g0, g1 = window.start_gop, window.end_gop
    n_local = g1 - g0
    if n_local <= 0:
        return []

    dirty_flags = [False] * n_local
    if dirty_intervals:
        expanded = [
            (max(window.start_frame, int(s) - pad_frames), min(window.end_frame - 1, int(e) + pad_frames))
            for s, e in dirty_intervals
            if e >= s
        ]
        for local_i in range(n_local):
            g = gop_index.gops[g0 + local_i]
            gs, ge = g.start_frame, g.end_frame - 1
            for s, e in expanded:
                if s <= ge and e >= gs:
                    dirty_flags[local_i] = True
                    break

    if merge_gap_gops > 0 and any(dirty_flags):
        i = 0
        while i < n_local:
            if not dirty_flags[i]:
                i += 1
                continue
            j = i + 1
            while j < n_local and dirty_flags[j]:
                j += 1
            k = j
            while k < n_local and not dirty_flags[k]:
                k += 1
            if k < n_local and (k - j) <= merge_gap_gops:
                for m in range(j, k):
                    dirty_flags[m] = True
                continue
            i = k

    segments: list[GopSegment] = []
    i = 0
    while i < n_local:
        kind = "dirty" if dirty_flags[i] else "clean"
        j = i + 1
        while j < n_local and (("dirty" if dirty_flags[j] else "clean") == kind):
            j += 1
        segments.append(
            GopSegment(
                kind=kind,
                start_gop=g0 + i,
                end_gop=g0 + j,
                start_frame=gop_index.gops[g0 + i].start_frame,
                end_frame=gop_index.gops[g0 + j - 1].end_frame,
            )
        )
        i = j
    return segments


def _av_open_read(path: Path):
    """Open a media container for reading with PyAV, tolerating non-UTF-8 metadata tags (e.g. Shift-JIS)."""
    import av

    try:
        return av.open(str(path), metadata_errors="replace")
    except TypeError:
        return av.open(str(path))


def _clamp_monotonic_dts(pkt, prev_dts: int | None) -> int:
    """Ensure packet DTS strictly increases (prevents libavformat mux errors on repeated timestamps)."""
    dts = int(pkt.dts)
    if prev_dts is not None and dts <= prev_dts:
        step = prev_dts + 1 - dts
        pkt.dts = dts + step
        if pkt.pts is not None:
            pkt.pts = int(pkt.pts) + step
        return dts + step
    return dts


def extract_sub_gop_spans(
    win_path: Path,
    gop_index: GopIndex,
    window: GopSegment,
    sub_segments: list[GopSegment],
    out_dir: Path,
    *,
    prefix: str = "sub",
) -> list[Path]:
    """Slice a single window MP4 into its clean/dirty sub-spans (0-copy if 1 span)."""
    import av

    if not sub_segments:
        return []
    if len(sub_segments) == 1 and sub_segments[0].start_frame == window.start_frame and sub_segments[0].end_frame == window.end_frame:
        return [win_path]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    win_pts0 = gop_index.gops[window.start_gop].start_pts
    base_frame = window.start_frame

    inp = _av_open_read(win_path)
    try:
        iv = inp.streams.video[0]
        seg_i = 0
        cur_seg = sub_segments[0]
        cur_path = out_dir / f"{prefix}_{seg_i:04d}_{cur_seg.kind}.mp4"
        out = av.open(str(cur_path), mode="w")
        ov = out.add_stream_from_template(iv)
        paths.append(cur_path)

        shift = gop_index.gops[cur_seg.start_gop].start_pts - win_pts0
        prev_dts: int | None = None
        rel_pkt_idx = 0
        try:
            for pkt in inp.demux(iv):
                if pkt.dts is None:
                    continue
                global_idx = base_frame + rel_pkt_idx
                while global_idx >= cur_seg.end_frame:
                    out.close()
                    seg_i += 1
                    if seg_i >= len(sub_segments):
                        return paths
                    cur_seg = sub_segments[seg_i]
                    cur_path = out_dir / f"{prefix}_{seg_i:04d}_{cur_seg.kind}.mp4"
                    out = av.open(str(cur_path), mode="w")
                    ov = out.add_stream_from_template(iv)
                    paths.append(cur_path)
                    shift = gop_index.gops[cur_seg.start_gop].start_pts - win_pts0
                    prev_dts = None

                if global_idx >= cur_seg.start_frame:
                    pkt.stream = ov
                    if pkt.pts is not None:
                        pkt.pts -= shift
                    pkt.dts -= shift
                    prev_dts = _clamp_monotonic_dts(pkt, prev_dts)
                    out.mux(pkt)
                rel_pkt_idx += 1
        finally:
            try:
                out.close()
            except Exception:
                pass
    finally:
        inp.close()
    return paths


def _clean_color(val: str | None) -> str | None:
    if not val:
        return None
    low = str(val).strip().lower()
    if low in ("unknown", "reserved", "unspecified", ""):
        return None
    return low if low in _VALID_COLOR_VALUES else None


def index_gops(src_path: Path) -> GopIndex:
    """Index every GOP boundary in ``src_path`` using zero-decode PyAV packet inspection."""
    try:
        import av
    except ImportError:
        return GopIndex(
            codec_name="", profile="", pix_fmt="", width=0, height=0, sar=None,
            time_base=Fraction(1, 1), avg_frame_rate=Fraction(0, 1),
            color_primaries=None, color_trc=None, colorspace=None,
            bit_rate=0, total_frames=0, gops=(), compatible=False, reason="PyAV not installed",
        )

    c = _av_open_read(src_path)
    try:
        if not c.streams.video:
            return GopIndex(
                codec_name="", profile="", pix_fmt="", width=0, height=0, sar=None,
                time_base=Fraction(1, 1), avg_frame_rate=Fraction(0, 1),
                color_primaries=None, color_trc=None, colorspace=None,
                bit_rate=0, total_frames=0, gops=(), compatible=False, reason="no video stream",
            )
        v = c.streams.video[0]
        ctx = v.codec_context
        codec_name = (ctx.name or "").lower()
        profile = str(ctx.profile or "")
        pix_fmt = str(ctx.pix_fmt or "")
        width = int(ctx.width or 0)
        height = int(ctx.height or 0)
        sar = v.sample_aspect_ratio
        tb = v.time_base or Fraction(1, 1)
        rate = v.average_rate or v.base_rate or Fraction(0, 1)
        bit_rate = int(ctx.bit_rate or c.bit_rate or 0)

        color_primaries = _clean_color(getattr(ctx, "color_primaries", None) and str(ctx.color_primaries).lower())
        color_trc = _clean_color(getattr(ctx, "color_trc", None) and str(ctx.color_trc).lower())
        colorspace = _clean_color(getattr(ctx, "colorspace", None) and str(ctx.colorspace).lower())
        if color_primaries is None and hasattr(ctx, "color_primaries"):
            color_primaries = _clean_color(getattr(ctx.color_primaries, "name", None))
        if color_trc is None and hasattr(ctx, "color_trc"):
            color_trc = _clean_color(getattr(ctx.color_trc, "name", None))
        if colorspace is None and hasattr(ctx, "colorspace"):
            colorspace = _clean_color(getattr(ctx.colorspace, "name", None))
        if color_primaries is None or color_trc is None or colorspace is None:
            try:
                from kukkiri.tools import tool

                p = subprocess.run(
                    [
                        tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=color_primaries,color_transfer,color_space",
                        "-of", "default=noprint_wrappers=1", str(src_path),
                    ],
                    capture_output=True, encoding="utf-8", errors="replace", timeout=10,
                )
                if p.returncode == 0:
                    kv = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
                    color_primaries = color_primaries or _clean_color(kv.get("color_primaries"))
                    color_trc = color_trc or _clean_color(kv.get("color_transfer"))
                    colorspace = colorspace or _clean_color(kv.get("color_space"))
            except Exception:
                pass

        kfs: list[tuple[int, int, int]] = []  # (pkt_idx, pts, dts)
        pkt_pts: list[int | None] = []
        pkt_durs: list[int] = []
        idx = 0
        for pkt in c.demux(v):
            if pkt.dts is None:
                continue
            pts = pkt.pts if pkt.pts is not None else pkt.dts
            if pkt.is_keyframe:
                kfs.append((idx, int(pts), int(pkt.dts)))
            pkt_pts.append(int(pts))
            if pkt.duration is not None and pkt.duration > 0:
                pkt_durs.append(int(pkt.duration))
            idx += 1
        total_frames = idx
    finally:
        c.close()

    gops: list[GopInfo] = []
    open_count = 0
    for g, (s_idx, s_pts, s_dts) in enumerate(kfs):
        e_idx = kfs[g + 1][0] if g + 1 < len(kfs) else total_frames
        if g + 1 < len(kfs):
            e_pts = kfs[g + 1][1]
        else:
            last_pts = max(p for p in pkt_pts[s_idx:e_idx] if p is not None) if e_idx > s_idx else s_pts
            step = pkt_durs[-1] if pkt_durs else (int(round(float(1 / (rate * tb)))) if rate > 0 else 0)
            e_pts = last_pts + step
        span_pts = [p for p in pkt_pts[s_idx:e_idx] if p is not None]
        is_open = bool(span_pts and min(span_pts) < s_pts)
        if is_open:
            open_count += 1
        dur_s = max(0.0, float((e_pts - s_pts) * tb))
        gops.append(GopInfo(g, s_idx, e_idx, s_pts, s_dts, e_pts, dur_s, is_open))

    reason = ""
    if codec_name not in _SUPPORTED_CODECS:
        reason = f"unsupported codec {codec_name!r}"
    elif pix_fmt not in _SUPPORTED_PIX_FMTS:
        reason = f"unsupported pix_fmt {pix_fmt!r}"
    elif width <= 0 or height <= 0 or (width % 2) or (height % 2):
        reason = f"unsupported dimensions {width}x{height}"
    elif len(gops) < 2:
        reason = f"too few GOPs ({len(gops)})"
    elif kfs[0][0] != 0:
        reason = f"stream does not start with keyframe (first at {kfs[0][0]})"
    elif open_count > 0:
        reason = f"stream has {open_count} open GOP(s)"
    elif rate <= 0:
        reason = "unknown frame rate"
    elif pkt_durs:
        med = float(np.median(pkt_durs))
        if med > 0:
            p05, p95 = float(np.percentile(pkt_durs, 5)), float(np.percentile(pkt_durs, 95))
            if (p95 - p05) / med > 0.15:
                reason = f"variable frame rate (dur spread {p05:.0f}..{p95:.0f} vs median {med:.0f})"

    return GopIndex(
        codec_name=codec_name,
        profile=profile,
        pix_fmt=pix_fmt,
        width=width,
        height=height,
        sar=sar,
        time_base=tb,
        avg_frame_rate=rate,
        color_primaries=color_primaries,
        color_trc=color_trc,
        colorspace=colorspace,
        bit_rate=bit_rate,
        total_frames=total_frames,
        gops=tuple(gops),
        compatible=(reason == ""),
        reason=reason,
    )


def plan_gop_segments(
    gop_index: GopIndex,
    dirty_intervals: list[tuple[int, int]],
    *,
    pad_frames: int = 16,
    merge_gap_gops: int = 1,
) -> list[GopSegment]:
    """Partition ``gop_index.gops`` into alternating ``clean`` and ``dirty`` spans."""
    n_gops = len(gop_index.gops)
    if n_gops == 0:
        return []

    dirty_flags = [False] * n_gops
    if dirty_intervals:
        expanded = [
            (max(0, int(s) - pad_frames), min(gop_index.total_frames - 1, int(e) + pad_frames))
            for s, e in dirty_intervals
            if e >= s
        ]
        for g in gop_index.gops:
            g_start, g_end = g.start_frame, g.end_frame - 1
            for s, e in expanded:
                if s <= g_end and e >= g_start:
                    dirty_flags[g.index] = True
                    break

    if merge_gap_gops > 0 and any(dirty_flags):
        i = 0
        while i < n_gops:
            if not dirty_flags[i]:
                i += 1
                continue
            j = i + 1
            while j < n_gops and dirty_flags[j]:
                j += 1
            k = j
            while k < n_gops and not dirty_flags[k]:
                k += 1
            if k < n_gops and (k - j) <= merge_gap_gops:
                for m in range(j, k):
                    dirty_flags[m] = True
                continue
            i = k

    segments: list[GopSegment] = []
    i = 0
    while i < n_gops:
        kind = "dirty" if dirty_flags[i] else "clean"
        j = i + 1
        while j < n_gops and (("dirty" if dirty_flags[j] else "clean") == kind):
            j += 1
        segments.append(
            GopSegment(
                kind=kind,
                start_gop=i,
                end_gop=j,
                start_frame=gop_index.gops[i].start_frame,
                end_frame=gop_index.gops[j - 1].end_frame,
            )
        )
        i = j
    return segments


def _batch_hists_u8(batch_u8: np.ndarray, n: int) -> np.ndarray:
    """Compute normalized 512-bin 3D RGB histograms for ``batch_u8[:n]``."""
    hists = np.empty((n, 512), dtype=np.float32)
    for i in range(n):
        small = cv2.resize(batch_u8[i], (64, 36), interpolation=cv2.INTER_AREA)
        q = small.astype(np.int32) >> 5
        idx = (q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).reshape(-1)
        h = np.bincount(idx, minlength=512).astype(np.float32)
        hists[i] = h / float(idx.size)
    return hists


def _choose_scan_workers(gop_index: GopIndex, scan_workers: int = 0) -> int:
    """Pick optimal parallel FFmpeg decoder count for Stage-1 low-res scan."""
    n_gops = len(gop_index.gops)
    if scan_workers > 0:
        return min(scan_workers, max(1, n_gops))
    if n_gops < 8 or gop_index.total_frames < 1200:
        return 1
    cpus = os.cpu_count() or 4
    # On 44-96 vCPU TPU VMs: 8 parallel FFmpeg 384x384 decoders saturate CPU and keep TPU RF-DETR fed.
    auto = min(8, max(1, cpus // 5))
    return min(auto, max(1, n_gops // 4))


def _scan_one_shard(
    shard_path: Path,
    *,
    start_frame: int,
    stride: int,
    orig_hw: tuple[int, int],
    det,
    tpu_lock: threading.Lock,
    cut_tv: float,
    ffmpeg: str,
    dec_threads: int,
    flt_threads: int,
    lock_burst: int = 1,
    on_batch_done: Callable[[int], None] | None = None,
) -> tuple[dict[int, list], set[int], list[int], np.ndarray | None, np.ndarray | None]:
    """Decode one closed-GOP shard directly at detector resolution (384x384) and run RF-DETR."""
    from tpu.pipeline import FACE_LABEL, MOSAIC_LABEL

    res = int(getattr(det, "resolution", 384))
    batch_sz = int(getattr(det, "batch_size", 32))
    offset = start_frame % max(1, stride)
    first_local = (stride - offset) % stride if stride > 1 else 0

    vf_parts = []
    if stride > 1:
        if offset == 0:
            vf_parts.append(f"select=not(mod(n\\,{stride}))")
        else:
            vf_parts.append(f"select=not(mod(n+{offset}\\,{stride}))")
    vf_parts.append(f"scale={res}:{res}:flags=fast_bilinear")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-nostdin", "-loglevel", "error",
        "-threads", str(max(2, dec_threads)),
        "-i", str(shard_path),
        "-filter_threads", str(max(2, flt_threads)),
        "-vf", vf,
        "-vsync", "vfr",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
    _enlarge_pipe(proc.stdout)

    frame_bytes = res * res * 3
    burst_sz = max(1, int(lock_burst))
    bq: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue(maxsize=max(4, burst_sz * 2))
    read_err: list[BaseException] = []

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            while True:
                buf = np.zeros((batch_sz, res, res, 3), dtype=np.uint8)
                mv = memoryview(buf).cast("B")
                got = 0
                for bi in range(batch_sz):
                    off = bi * frame_bytes
                    end = off + frame_bytes
                    pos = off
                    while pos < end:
                        chunk = proc.stdout.readinto(mv[pos:end])
                        if not chunk:
                            break
                        pos += chunk
                    if pos < end:
                        break
                    got += 1
                if got == 0:
                    break
                bq.put((buf, got))
        except BaseException as e:
            read_err.append(e)
        finally:
            bq.put(None)

    rt = threading.Thread(target=_reader, daemon=True)
    rt.start()

    dets_by_src: dict[int, list] = {}
    cuts_by_src: set[int] = set()
    scanned_src_frames: list[int] = []
    first_hist: np.ndarray | None = None
    prev_hist: np.ndarray | None = None
    local_i = 0

    try:
        eof = False
        while not eof:
            # Accumulate up to `burst_sz` decoded 384x384 batches on CPU before acquiring `tpu_lock`.
            # When Stage 3 runs 2.4s LTX clips, bursting 16 batches (512 frames = ~190ms RF-DETR)
            # cuts lock waits from ~115x to ~7x (15-30x faster background S1 with <0.2s TPU pause).
            pending: list[tuple[np.ndarray, int, np.ndarray]] = []
            while len(pending) < burst_sz:
                item = bq.get()
                if item is None:
                    eof = True
                    break
                buf, n = item
                hists = _batch_hists_u8(buf, n)
                if first_hist is None and n > 0:
                    first_hist = hists[0].copy()
                prevs = np.concatenate([hists[:1] if prev_hist is None else prev_hist[None], hists[:-1]], axis=0)
                tv = 0.5 * np.abs(hists - prevs).sum(axis=1)
                prev_hist = hists[-1].copy()
                pending.append((buf, n, tv))

            if not pending:
                break

            with tpu_lock:
                if (
                    len(pending) >= 2
                    and getattr(det, "backend_used", "") == "jax"
                    and hasattr(det, "submit_resized_u8_async")
                ):
                    burst_hosts = []
                    prev_h = det.submit_resized_u8_async(pending[0][0])
                    for bi_p in range(1, len(pending)):
                        nxt_h = det.submit_resized_u8_async(pending[bi_p][0])
                        burst_hosts.append(det.fetch_resized_u8_host(prev_h))
                        prev_h = nxt_h
                    burst_hosts.append(det.fetch_resized_u8_host(prev_h))
                    burst_dets = None
                else:
                    burst_hosts = None
                    burst_dets = [det.detect_resized_u8(buf, n, orig_hw) for buf, n, _ in pending]

            if burst_dets is None and burst_hosts is not None:
                burst_dets = [det.decode_host_outputs(hp, n, orig_hw) for hp, (_, n, _) in zip(burst_hosts, pending)]

            for (_, n, tv), per_frame in zip(pending, burst_dets):
                for bi in range(n):
                    src_fi = start_frame + first_local + local_i * stride
                    scanned_src_frames.append(src_fi)
                    if tv[bi] > cut_tv and local_i > 0:
                        cuts_by_src.add(src_fi)
                    kept = [d for d in per_frame[bi] if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                    if kept:
                        dets_by_src[src_fi] = kept
                    local_i += 1
                if on_batch_done:
                    on_batch_done(n)
    finally:
        rt.join(timeout=5.0)
        rc = proc.wait()
        err_txt = ""
        try:
            err.seek(0)
            err_txt = err.read().decode(errors="replace")[-1000:]
        finally:
            err.close()

    if read_err:
        raise read_err[0]
    if rc != 0:
        raise FFmpegError(f"fast-scan ffmpeg decode failed ({rc}): {err_txt}")

    return dets_by_src, cuts_by_src, scanned_src_frames, first_hist, prev_hist


def _fast_scan_shards_async(
    shard_specs: list[tuple[Path, int]],
    *,
    stride: int,
    orig_hw: tuple[int, int],
    det,
    cut_tv: float,
    ffmpeg: str,
    dec_threads: int,
    flt_threads: int,
    on_batch_done: Callable[[int], None] | None = None,
) -> list[tuple[dict[int, list], set[int], list[int], np.ndarray | None, np.ndarray | None]]:
    """Central async double-buffered Stage-1 scanner for JAX/TPU RF-DETR.

    Decodes all ``W`` shards in parallel on CPU (FFmpeg ``fast_bilinear`` + histogram TV),
    streams batches into a single dedicated TPU dispatcher that overlaps batch ``k+1``
    H2D + TPU RF-DETR with batch ``k`` D2H, and hands compact host summaries off to a
    dedicated CPU postprocess thread (zero ``tpu_lock`` stalls, zero CPU decode stalls).
    """
    from tpu.pipeline import FACE_LABEL, MOSAIC_LABEL

    res = int(getattr(det, "resolution", 384))
    batch_sz = int(getattr(det, "batch_size", 32))
    frame_bytes = res * res * 3
    n_shards = len(shard_specs)

    shard_dets: list[dict[int, list]] = [{} for _ in range(n_shards)]
    shard_cuts: list[set[int]] = [set() for _ in range(n_shards)]
    shard_frames: list[list[int]] = [[] for _ in range(n_shards)]
    shard_first_h: list[np.ndarray | None] = [None] * n_shards
    shard_last_h: list[np.ndarray | None] = [None] * n_shards

    tpu_q: queue.Queue = queue.Queue(maxsize=max(8, n_shards * 2))
    post_q: queue.Queue = queue.Queue(maxsize=max(8, n_shards * 2))
    stop_ev = threading.Event()
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _record_err(exc: BaseException) -> None:
        with err_lock:
            errors.append(exc)
        stop_ev.set()

    def _put_abortable(q: queue.Queue, item) -> bool:
        while not stop_ev.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _decode_shard(s_idx: int, shard_path: Path, start_frame: int) -> None:
        offset = start_frame % max(1, stride)
        first_local = (stride - offset) % stride if stride > 1 else 0
        vf_parts = []
        if stride > 1:
            if offset == 0:
                vf_parts.append(f"select=not(mod(n\\,{stride}))")
            else:
                vf_parts.append(f"select=not(mod(n+{offset}\\,{stride}))")
        vf_parts.append(f"scale={res}:{res}:flags=fast_bilinear")
        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error",
            "-threads", str(max(2, dec_threads)),
            "-i", str(shard_path),
            "-filter_threads", str(max(2, flt_threads)),
            "-vf", ",".join(vf_parts),
            "-vsync", "vfr",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        err = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        _enlarge_pipe(proc.stdout)
        prev_hist: np.ndarray | None = None
        local_i = 0
        try:
            assert proc.stdout is not None
            while not stop_ev.is_set():
                buf = np.zeros((batch_sz, res, res, 3), dtype=np.uint8)
                mv = memoryview(buf).cast("B")
                got = 0
                for bi in range(batch_sz):
                    off = bi * frame_bytes
                    end = off + frame_bytes
                    pos = off
                    while pos < end:
                        chunk = proc.stdout.readinto(mv[pos:end])
                        if not chunk:
                            break
                        pos += chunk
                    if pos < end:
                        break
                    got += 1
                if got == 0:
                    break
                hists = _batch_hists_u8(buf, got)
                if shard_first_h[s_idx] is None:
                    shard_first_h[s_idx] = hists[0].copy()
                prevs = np.concatenate([hists[:1] if prev_hist is None else prev_hist[None], hists[:-1]], axis=0)
                tv = 0.5 * np.abs(hists - prevs).sum(axis=1)
                prev_hist = hists[-1].copy()
                if not _put_abortable(tpu_q, (s_idx, start_frame, first_local, local_i, buf, got, tv)):
                    break
                local_i += got
            shard_last_h[s_idx] = prev_hist
        except BaseException as exc:
            _record_err(exc)
        finally:
            if stop_ev.is_set() and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            rc = proc.wait()
            err_txt = ""
            try:
                err.seek(0)
                err_txt = err.read().decode(errors="replace")[-1000:]
            finally:
                err.close()
            if rc != 0 and not stop_ev.is_set():
                _record_err(FFmpegError(f"fast-scan ffmpeg decode failed ({rc}): {err_txt}"))

    def _tpu_dispatch() -> None:
        prev_meta = None
        prev_pending = None
        try:
            while not stop_ev.is_set():
                try:
                    item = tpu_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                s_idx, start_frame, first_local, local_off, buf, got, tv = item
                next_pending = det.submit_resized_u8_async(buf)
                if prev_pending is not None:
                    host_payload = det.fetch_resized_u8_host(prev_pending)
                    if not _put_abortable(post_q, (prev_meta, host_payload)):
                        prev_pending = None
                        break
                prev_meta = (s_idx, start_frame, first_local, local_off, got, tv)
                prev_pending = next_pending
            if prev_pending is not None and not stop_ev.is_set():
                host_payload = det.fetch_resized_u8_host(prev_pending)
                _put_abortable(post_q, (prev_meta, host_payload))
        except BaseException as exc:
            _record_err(exc)
        finally:
            post_q.put(None)

    def _postprocess() -> None:
        try:
            while True:
                item = post_q.get()
                if item is None:
                    break
                if stop_ev.is_set():
                    continue
                (s_idx, start_frame, first_local, local_off, got, tv), host_payload = item
                per_frame = det.decode_host_outputs(host_payload, got, orig_hw)
                dets_map = shard_dets[s_idx]
                cuts_set = shard_cuts[s_idx]
                frames_list = shard_frames[s_idx]
                for bi in range(got):
                    li = local_off + bi
                    src_fi = start_frame + first_local + li * stride
                    frames_list.append(src_fi)
                    if tv[bi] > cut_tv and li > 0:
                        cuts_set.add(src_fi)
                    kept = [d for d in per_frame[bi] if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                    if kept:
                        dets_map[src_fi] = kept
                if on_batch_done:
                    on_batch_done(got)
        except BaseException as exc:
            _record_err(exc)

    post_t = threading.Thread(target=_postprocess, name="tpu-scan-post", daemon=True)
    tpu_t = threading.Thread(target=_tpu_dispatch, name="tpu-scan-dispatch", daemon=True)
    post_t.start()
    tpu_t.start()

    try:
        with ThreadPoolExecutor(max_workers=n_shards, thread_name_prefix="tpu-scan-dec") as pool:
            futs = [pool.submit(_decode_shard, i, sp, sf) for i, (sp, sf) in enumerate(shard_specs)]
            for f in futs:
                f.result()
    finally:
        tpu_q.put(None)
        tpu_t.join()
        post_t.join()

    if errors:
        raise errors[0]

    return [
        (shard_dets[i], shard_cuts[i], shard_frames[i], shard_first_h[i], shard_last_h[i])
        for i in range(n_shards)
    ]


def fast_scan_mosaics(
    src_path: Path,
    gop_index: GopIndex,
    det,
    *,
    stride: int,
    cut_tv: float,
    gap: int,
    min_length: int,
    detect_batch: int = 32,
    scan_workers: int = 0,
    work_dir: Path | None = None,
    ffmpeg: str = "ffmpeg",
    progress: Callable[[float, int, int, float | None], None] | None = None,
) -> ScanResult:
    """Stage 1: Multi-way parallel 384x384 low-res scan feeding TPU RF-DETR.

    Caches per-frame detections and scene-cut flags in ``ScanResult`` so Stage 3
    never has to re-run RF-DETR on dirty GOP spans.
    """
    from tpu.pipeline import GappedTracker, is_face_track

    t0 = time.time()
    workers = _choose_scan_workers(gop_index, scan_workers)
    orig_hw = (gop_index.height, gop_index.width)
    est_scan = max(1, -(-gop_index.total_frames // max(1, stride)))

    # Build shard list (1 shard = read src_path directly; W>1 = single 0.5s PyAV split)
    sdir: Path | None = None
    if workers <= 1:
        shard_specs = [(src_path, 0)]
    else:
        n_gops = len(gop_index.gops)
        shard_segs: list[GopSegment] = []
        for w in range(workers):
            g0 = (w * n_gops) // workers
            g1 = ((w + 1) * n_gops) // workers
            if g1 > g0:
                shard_segs.append(
                    GopSegment(
                        kind="scan",
                        start_gop=g0,
                        end_gop=g1,
                        start_frame=gop_index.gops[g0].start_frame,
                        end_frame=gop_index.gops[g1 - 1].end_frame,
                    )
                )
        sdir = (work_dir or Path(tempfile.mkdtemp(prefix="kukkiri_scan_"))) / "scan_shards"
        shard_paths = extract_gop_spans(src_path, gop_index, shard_segs, sdir)
        shard_specs = [(p, seg.start_frame) for p, seg in zip(shard_paths, shard_segs)]
        workers = len(shard_specs)

    cpus = os.cpu_count() or 4
    dec_threads = max(2, min(16, cpus // workers))
    flt_threads = max(2, min(8, cpus // (workers * 2)))
    tpu_lock = threading.Lock()
    prog_lock = threading.Lock()
    done_total = [0]
    last_log = [0.0]

    def _on_batch(cnt: int) -> None:
        with prog_lock:
            done_total[0] += cnt
            now = time.time()
            if progress and (now - last_log[0] > 2.0 or done_total[0] >= est_scan):
                last_log[0] = now
                rate = done_total[0] / max(now - t0, 1e-3)
                eta = max(0.0, est_scan - done_total[0]) / max(rate, 1e-3)
                progress(min(100.0, 100.0 * done_total[0] / est_scan), done_total[0], est_scan, eta)

    try:
        if getattr(det, "backend_used", "") == "jax" and hasattr(det, "submit_resized_u8_async"):
            shard_results = _fast_scan_shards_async(
                shard_specs,
                stride=stride,
                orig_hw=orig_hw,
                det=det,
                cut_tv=cut_tv,
                ffmpeg=ffmpeg,
                dec_threads=dec_threads,
                flt_threads=flt_threads,
                on_batch_done=_on_batch,
            )
        elif workers == 1:
            shard_results = [
                _scan_one_shard(
                    shard_specs[0][0],
                    start_frame=shard_specs[0][1],
                    stride=stride,
                    orig_hw=orig_hw,
                    det=det,
                    tpu_lock=tpu_lock,
                    cut_tv=cut_tv,
                    ffmpeg=ffmpeg,
                    dec_threads=dec_threads,
                    flt_threads=flt_threads,
                    on_batch_done=_on_batch,
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tpu-scan") as pool:
                futs = [
                    pool.submit(
                        _scan_one_shard,
                        sp,
                        start_frame=sf,
                        stride=stride,
                        orig_hw=orig_hw,
                        det=det,
                        tpu_lock=tpu_lock,
                        cut_tv=cut_tv,
                        ffmpeg=ffmpeg,
                        dec_threads=dec_threads,
                        flt_threads=flt_threads,
                        on_batch_done=_on_batch,
                    )
                    for sp, sf in shard_specs
                ]
                shard_results = [f.result() for f in futs]
    finally:
        if sdir is not None:
            shutil.rmtree(sdir, ignore_errors=True)

    # Merge shard detections & scene cuts (including cross-shard seam histogram check)
    all_dets: dict[int, list] = {}
    all_cuts: set[int] = set()
    all_frames: list[int] = []
    prev_tail_hist: np.ndarray | None = None
    for dets_s, cuts_s, frames_s, first_h, last_h in shard_results:
        if prev_tail_hist is not None and first_h is not None and frames_s:
            if float(0.5 * np.abs(first_h - prev_tail_hist).sum()) > cut_tv:
                all_cuts.add(frames_s[0])
        all_dets.update(dets_s)
        all_cuts.update(cuts_s)
        all_frames.extend(frames_s)
        if last_h is not None:
            prev_tail_hist = last_h

    # Single fast linear pass through GappedTracker so cross-shard tracks stay unbroken
    tk = GappedTracker(max_gap=gap, min_length=min_length)
    tk.mosaic_at = lambda _fi, _cells: True
    dirty_intervals: list[tuple[int, int]] = []

    def _collect(tracks) -> None:
        for tr in tracks:
            if is_face_track(tr):
                continue
            s_src = all_frames[tr.start] if tr.start < len(all_frames) else tr.start * stride
            e_base = all_frames[min(tr.end, len(all_frames) - 1)] if all_frames else tr.end * stride
            e_src = min(gop_index.total_frames - 1, e_base + stride - 1)
            dirty_intervals.append((s_src, e_src))

    for fi, src_fi in enumerate(all_frames):
        if src_fi in all_cuts and fi > 0:
            _collect(tk.finish())
        _collect(tk.push(fi, all_dets.get(src_fi, [])))
    _collect(tk.finish())

    return ScanResult(
        dirty_intervals=dirty_intervals,
        detections_by_src_frame=all_dets,
        cuts_by_src_frame=all_cuts,
        n_scanned=len(all_frames),
        scan_s=time.time() - t0,
        workers=workers,
    )


class WindowedScanScheduler:
    """Priority-driven lookahead S1 scanner that yields CPU to S2/S3/S4 once runway is built.

    CPU scheduling policy:
    - **Priority 1 (Startup burst on window 0)**: Uses ``burst_workers`` (default 2-3 decoders)
      to scan the first ~``window_s`` seconds quickly so S2/S3/S4 start restoring within seconds
      instead of waiting for a full-movie scan.
    - **Priority 2 (Steady-state throttled background on windows 1..N-1)**: Drops down to
      1 lightweight FFmpeg decoder (``bg_threads`` threads, default 4) so 85-90% of host vCPUs
      belong to S2 (full-res decode), S3 (parallel crop/blend), and S4 (``libx264`` encode).
    - **Lookahead backpressure**: Bounded output queue (``maxsize=lookahead_windows``) pauses S1
      automatically with 0% CPU and 0% TPU whenever enough windows are queued ahead.
    """

    def __init__(
        self,
        src_path: Path,
        gop_index: GopIndex,
        det,
        *,
        tpu_lock: threading.Lock,
        stride: int,
        cut_tv: float,
        gap: int,
        min_length: int,
        work_dir: Path,
        ffmpeg: str = "ffmpeg",
        window_s: float = 120.0,
        lookahead_windows: int = 2,
        burst_workers: int = 0,
        bg_threads: int = 8,
        bg_lock_burst: int = 16,
        progress: Callable[[float, int, int, float | None], None] | None = None,
    ) -> None:
        self.src_path = src_path
        self.gop_index = gop_index
        self.det = det
        self.tpu_lock = tpu_lock
        self.stride = stride
        self.cut_tv = cut_tv
        self.gap = gap
        self.min_length = min_length
        self.work_dir = work_dir
        self.ffmpeg = ffmpeg
        self.window_s = window_s
        self.lookahead_windows = max(1, int(lookahead_windows))
        self.bg_threads = max(2, int(bg_threads))
        self.bg_lock_burst = max(1, int(bg_lock_burst))
        self.progress = progress

        cpus = os.cpu_count() or 4
        if burst_workers > 0:
            self.burst_workers = burst_workers
        else:
            # Moderate startup burst (2-3 decoders) — fast runway without flooding all cores
            self.burst_workers = min(3, max(1, cpus // 12))

        self.windows = partition_gop_windows(gop_index, window_s=window_s)
        self._out_q: queue.Queue[ScannedWindow | None] = queue.Queue(maxsize=self.lookahead_windows)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self.total_scanned = 0
        self.total_scan_s = 0.0
        self._thread = threading.Thread(target=self._run, name="tpu-windowed-scan", daemon=True)
        self._thread.start()

    def _scan_window_burst(self, win_path: Path, win: GopSegment, w_idx: int):
        n_win_gops = win.end_gop - win.start_gop
        workers = min(self.burst_workers, max(1, n_win_gops // 4))
        orig_hw = (self.gop_index.height, self.gop_index.width)
        cpus = os.cpu_count() or 4

        if workers <= 1 or n_win_gops < 8:
            return [
                _scan_one_shard(
                    win_path,
                    start_frame=win.start_frame,
                    stride=self.stride,
                    orig_hw=orig_hw,
                    det=self.det,
                    tpu_lock=self.tpu_lock,
                    cut_tv=self.cut_tv,
                    ffmpeg=self.ffmpeg,
                    dec_threads=max(2, min(12, cpus // 2)),
                    flt_threads=max(2, min(6, cpus // 4)),
                )
            ]

        shard_segs: list[GopSegment] = []
        for w in range(workers):
            lg0 = win.start_gop + (w * n_win_gops) // workers
            lg1 = win.start_gop + ((w + 1) * n_win_gops) // workers
            if lg1 > lg0:
                shard_segs.append(
                    GopSegment(
                        kind="scan",
                        start_gop=lg0,
                        end_gop=lg1,
                        start_frame=self.gop_index.gops[lg0].start_frame,
                        end_frame=self.gop_index.gops[lg1 - 1].end_frame,
                    )
                )
        sdir = self.work_dir / f"win_{w_idx:04d}_burst"
        shard_paths = extract_sub_gop_spans(win_path, self.gop_index, win, shard_segs, sdir, prefix="burst")
        dec_t = max(2, min(10, cpus // (workers * 2)))
        flt_t = max(2, min(4, dec_t // 2))
        with ThreadPoolExecutor(max_workers=len(shard_paths), thread_name_prefix="tpu-burst-scan") as pool:
            futs = [
                pool.submit(
                    _scan_one_shard,
                    sp,
                    start_frame=seg.start_frame,
                    stride=self.stride,
                    orig_hw=orig_hw,
                    det=self.det,
                    tpu_lock=self.tpu_lock,
                    cut_tv=self.cut_tv,
                    ffmpeg=self.ffmpeg,
                    dec_threads=dec_t,
                    flt_threads=flt_t,
                )
                for sp, seg in zip(shard_paths, shard_segs)
            ]
            return [f.result() for f in futs]

    def _run(self) -> None:
        from tpu.pipeline import GappedTracker, is_face_track

        try:
            t_split = time.time()
            if len(self.windows) == 1:
                win_paths = [self.src_path]
            else:
                win_paths = extract_gop_spans(
                    self.src_path, self.gop_index, self.windows, self.work_dir / "windows"
                )
            logger.info(
                "TPU lookahead scheduler: prepared %d window(s) (~%.0fs each, burst=%d, bg_threads=%d, lookahead=%d) in %.2fs",
                len(self.windows),
                self.window_s,
                self.burst_workers,
                self.bg_threads,
                self.lookahead_windows,
                time.time() - t_split,
            )

            tk = GappedTracker(max_gap=self.gap, min_length=self.min_length)
            tk.mosaic_at = lambda _fi, _cells: True
            prev_tail_hist: np.ndarray | None = None
            global_fi = 0
            fi_to_src: dict[int, int] = {}
            est_scan = max(1, -(-self.gop_index.total_frames // max(1, self.stride)))
            t_start = time.time()

            for w_idx, (win, win_path) in enumerate(zip(self.windows, win_paths)):
                if self._stop.is_set():
                    break
                tw0 = time.time()
                mode = "burst" if w_idx == 0 else "bg"
                if mode == "burst":
                    shard_results = self._scan_window_burst(win_path, win, w_idx)
                else:
                    # Steady-state low-CPU background scanner: 1 lightweight FFmpeg decoder
                    # bursting `bg_lock_burst` batches per TPU lock acquisition to avoid lock-wait stalls
                    shard_results = [
                        _scan_one_shard(
                            win_path,
                            start_frame=win.start_frame,
                            stride=self.stride,
                            orig_hw=(self.gop_index.height, self.gop_index.width),
                            det=self.det,
                            tpu_lock=self.tpu_lock,
                            cut_tv=self.cut_tv,
                            ffmpeg=self.ffmpeg,
                            dec_threads=self.bg_threads,
                            flt_threads=max(2, self.bg_threads // 2),
                            lock_burst=self.bg_lock_burst,
                        )
                    ]

                win_dets: dict[int, list] = {}
                win_cuts: set[int] = set()
                win_frames: list[int] = []
                for dets_s, cuts_s, frames_s, first_h, last_h in shard_results:
                    if prev_tail_hist is not None and first_h is not None and frames_s:
                        if float(0.5 * np.abs(first_h - prev_tail_hist).sum()) > self.cut_tv:
                            win_cuts.add(frames_s[0])
                    win_dets.update(dets_s)
                    win_cuts.update(cuts_s)
                    win_frames.extend(frames_s)
                    if last_h is not None:
                        prev_tail_hist = last_h

                dirty_intervals: list[tuple[int, int]] = []

                def _collect_track(tr, *, active_tail: bool = False) -> None:
                    if is_face_track(tr):
                        return
                    s_src = fi_to_src.get(tr.start, win.start_frame)
                    e_src = (
                        win.end_frame - 1
                        if active_tail
                        else min(win.end_frame - 1, fi_to_src.get(tr.end, win.end_frame - 1) + self.stride - 1)
                    )
                    s_clamped = max(win.start_frame, s_src)
                    if e_src >= s_clamped:
                        dirty_intervals.append((s_clamped, e_src))

                for src_fi in win_frames:
                    fi_to_src[global_fi] = src_fi
                    if src_fi in win_cuts and global_fi > 0:
                        for tr in tk.finish():
                            _collect_track(tr)
                    for tr in tk.push(global_fi, win_dets.get(src_fi, [])):
                        _collect_track(tr)
                    global_fi += 1

                if w_idx == len(self.windows) - 1:
                    for tr in tk.finish():
                        _collect_track(tr)
                else:
                    # Keep tk alive across window boundary, while conservatively marking active tail dirty in this window
                    for tr in tk.active:
                        _collect_track(tr, active_tail=True)

                # Prune old fi_to_src entries no longer referenced by active tracks
                min_active = min((tr.start for tr in tk.active), default=global_fi)
                for old_k in [k for k in fi_to_src if k < min_active]:
                    fi_to_src.pop(old_k, None)

                sub_segs = plan_gop_segments_for_window(
                    self.gop_index,
                    win,
                    dirty_intervals,
                    pad_frames=max(16, 8 * self.stride),
                    merge_gap_gops=1,
                )
                sub_paths = extract_sub_gop_spans(
                    win_path,
                    self.gop_index,
                    win,
                    sub_segs,
                    self.work_dir / f"win_{w_idx:04d}_spans",
                    prefix=f"w{w_idx:03d}",
                )
                scan_dt = time.time() - tw0
                self.total_scanned += len(win_frames)
                self.total_scan_s += scan_dt

                n_dirty_f = sum(s.n_frames for s in sub_segs if s.kind == "dirty")
                win_dur = win.n_frames / max(float(self.gop_index.avg_frame_rate), 1e-3)
                logger.info(
                    "TPU S1 [%s] window %d/%d: %d frames in %.1fs (%.1fx realtime); %.1f%% dirty (%d dirty / %d clean span)",
                    mode,
                    w_idx + 1,
                    len(self.windows),
                    len(win_frames),
                    scan_dt,
                    win_dur / max(scan_dt, 1e-3),
                    100.0 * n_dirty_f / max(1, win.n_frames),
                    sum(1 for s in sub_segs if s.kind == "dirty"),
                    sum(1 for s in sub_segs if s.kind == "clean"),
                )
                if self.progress and w_idx == 0:
                    elapsed = time.time() - t_start
                    self.progress(
                        min(100.0, 100.0 * self.total_scanned / est_scan),
                        self.total_scanned,
                        est_scan,
                        max(0.0, est_scan - self.total_scanned) / max(self.total_scanned / max(elapsed, 1e-3), 1e-3),
                    )

                sw = ScannedWindow(
                    win_index=w_idx,
                    window=win,
                    segments=sub_segs,
                    part_paths=sub_paths,
                    detections_by_src_frame=win_dets,
                    cuts_by_src_frame=win_cuts,
                    n_scanned=len(win_frames),
                    scan_s=scan_dt,
                    mode=mode,
                )
                # Bounded put: automatically pauses S1 when lookahead_windows are already queued ahead!
                while not self._stop.is_set():
                    try:
                        self._out_q.put(sw, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._error = e
        finally:
            while True:
                try:
                    self._out_q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def get_next_window(self) -> ScannedWindow | None:
        item = self._out_q.get()
        if item is None and self._error is not None:
            raise self._error
        return item

    def abort(self) -> None:
        self._stop.set()
        while True:
            try:
                self._out_q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=10.0)


class PrefetchedSegment:
    """In-memory pre-decoded dirty GOP span backed by ``TpuFrameStore`` ring buffer."""

    def __init__(
        self,
        seg_index: int,
        segment: GopSegment,
        raw_path: Path,
        frames: TpuFrameStore,
        *,
        scan_dets: dict[int, list] | None = None,
        scan_cuts: set[int] | None = None,
    ) -> None:
        self.seg_index = seg_index
        self.segment = segment
        self.raw_path = raw_path
        self.frames = frames
        self.scan_dets = scan_dets if scan_dets is not None else {}
        self.scan_cuts = scan_cuts if scan_cuts is not None else set()
        self.batch_q: queue.Queue[list[np.ndarray] | None] = queue.Queue(maxsize=16)
        self.error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, name=f"tpu-prefetch-{seg_index}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        try:
            for batch in self.frames.iter_batches():
                self.batch_q.put(batch)
        except BaseException as e:
            self.error = e
        finally:
            self.batch_q.put(None)

    def stop(self) -> None:
        self.frames.stop()
        while self._thread.is_alive():
            try:
                self.batch_q.get(timeout=0.2)
            except queue.Empty:
                continue
        self._thread.join(timeout=5.0)


class DynamicSpanPrefetcher:
    """Stage 2: Streaming background pre-decoder fed dynamically by ``WindowedScanScheduler``."""

    def __init__(
        self,
        *,
        stride: int,
        batch: int,
        budget_bytes: int,
        min_window: int,
        ffmpeg: str,
        prefetch_ahead: int = 1,
    ) -> None:
        self._stride = stride
        self._batch = batch
        self._budget_bytes = budget_bytes
        self._min_window = min_window
        self._ffmpeg = ffmpeg
        self._in_q: queue.Queue[tuple[int, GopSegment, Path, dict[int, list], set[int]] | None] = queue.Queue(maxsize=8)
        self._out_q: queue.Queue[PrefetchedSegment | None] = queue.Queue(maxsize=max(1, prefetch_ahead))
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="tpu-dyn-prefetcher", daemon=True)
        self._thread.start()

    def submit(
        self,
        seg_id: int,
        segment: GopSegment,
        raw_path: Path,
        scan_dets: dict[int, list],
        scan_cuts: set[int],
    ) -> None:
        while not self._stop.is_set():
            try:
                self._in_q.put((seg_id, segment, raw_path, scan_dets, scan_cuts), timeout=0.5)
                return
            except queue.Full:
                continue

    def finish_inputs(self) -> None:
        while not self._stop.is_set():
            try:
                self._in_q.put(None, timeout=0.5)
                return
            except queue.Full:
                continue

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    item = self._in_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    break
                seg_id, seg, raw_path, scan_dets, scan_cuts = item
                frames = TpuFrameStore(
                    raw_path,
                    batch=self._batch,
                    scale_to=None,
                    budget_bytes=self._budget_bytes,
                    min_window=self._min_window,
                    stride=self._stride,
                    ffmpeg=self._ffmpeg,
                )
                pf = PrefetchedSegment(
                    seg_id, seg, raw_path, frames, scan_dets=scan_dets, scan_cuts=scan_cuts
                )
                while not self._stop.is_set():
                    try:
                        self._out_q.put(pf, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                else:
                    pf.stop()
                    break
        except BaseException as e:
            self._error = e
        finally:
            while True:
                try:
                    self._out_q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def get_next(self) -> PrefetchedSegment | None:
        item = self._out_q.get()
        if item is None and self._error is not None:
            raise self._error
        return item

    def abort(self) -> None:
        self._stop.set()
        for q in (self._in_q, self._out_q):
            while True:
                try:
                    x = q.get_nowait()
                    if isinstance(x, PrefetchedSegment):
                        x.stop()
                except queue.Empty:
                    break
        self._thread.join(timeout=5.0)


class SpanPrefetcher:
    """Stage 2: Decoupled background pre-decoder keeping the next dirty span hot in RAM."""

    def __init__(
        self,
        dirty_items: list[tuple[int, GopSegment, Path]],
        *,
        stride: int,
        batch: int,
        budget_bytes: int,
        min_window: int,
        ffmpeg: str,
        prefetch_ahead: int = 1,
    ) -> None:
        self._items = dirty_items
        self._stride = stride
        self._batch = batch
        self._budget_bytes = budget_bytes
        self._min_window = min_window
        self._ffmpeg = ffmpeg
        # Bounded queue: holds at most `prefetch_ahead` pre-decoding spans ahead of the active one
        self._q: queue.Queue[PrefetchedSegment | None] = queue.Queue(maxsize=max(1, prefetch_ahead))
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop, name="tpu-span-prefetcher", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            for seg_i, seg, raw_path in self._items:
                if self._stop.is_set():
                    break
                frames = TpuFrameStore(
                    raw_path,
                    batch=self._batch,
                    scale_to=None,
                    budget_bytes=self._budget_bytes,
                    min_window=self._min_window,
                    stride=self._stride,
                    ffmpeg=self._ffmpeg,
                )
                pf = PrefetchedSegment(seg_i, seg, raw_path, frames)
                while not self._stop.is_set():
                    try:
                        self._q.put(pf, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                else:
                    pf.stop()
                    break
        except BaseException as e:
            self._error = e
        finally:
            while True:
                try:
                    self._q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    if self._stop.is_set():
                        break

    def get_next(self) -> PrefetchedSegment | None:
        item = self._q.get()
        if item is None and self._error is not None:
            raise self._error
        return item

    def abort(self) -> None:
        self._stop.set()
        while True:
            try:
                pf = self._q.get_nowait()
            except queue.Empty:
                break
            if pf is not None:
                pf.stop()
        self._thread.join(timeout=5.0)


def extract_gop_spans(
    src_path: Path,
    gop_index: GopIndex,
    segments: list[GopSegment],
    out_dir: Path,
) -> list[Path]:
    """Slice ``src_path`` into per-segment lossless MP4 files in a single PyAV pass."""
    import av

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if not segments:
        return paths

    inp = _av_open_read(src_path)
    try:
        iv = inp.streams.video[0]
        seg_i = 0
        cur_seg = segments[0]
        cur_path = out_dir / f"seg_{seg_i:04d}_{cur_seg.kind}.mp4"
        out = av.open(str(cur_path), mode="w")
        ov = out.add_stream_from_template(iv)
        paths.append(cur_path)

        shift = gop_index.gops[cur_seg.start_gop].start_pts
        prev_dts: int | None = None
        pkt_idx = 0
        try:
            for pkt in inp.demux(iv):
                if pkt.dts is None:
                    continue
                while pkt_idx >= cur_seg.end_frame:
                    out.close()
                    seg_i += 1
                    if seg_i >= len(segments):
                        return paths
                    cur_seg = segments[seg_i]
                    cur_path = out_dir / f"seg_{seg_i:04d}_{cur_seg.kind}.mp4"
                    out = av.open(str(cur_path), mode="w")
                    ov = out.add_stream_from_template(iv)
                    paths.append(cur_path)
                    shift = gop_index.gops[cur_seg.start_gop].start_pts
                    prev_dts = None

                if pkt_idx >= cur_seg.start_frame:
                    pkt.stream = ov
                    if pkt.pts is not None:
                        pkt.pts -= shift
                    pkt.dts -= shift
                    prev_dts = _clamp_monotonic_dts(pkt, prev_dts)
                    out.mux(pkt)
                pkt_idx += 1
        finally:
            try:
                out.close()
            except Exception:
                pass
    finally:
        inp.close()
    return paths


class MatchedSegmentWriter:
    """Async CPU FFmpeg writer producing MP4 segments whose codec params match ``gop_index``."""

    def __init__(
        self,
        out_path: Path,
        gop_index: GopIndex,
        *,
        qp: int,
        max_bitrate: int | None,
        preset: str = "veryfast",
        ffmpeg: str = "ffmpeg",
        queue_size: int = 256,
    ) -> None:
        w, h = gop_index.width, gop_index.height
        fps_str = f"{gop_index.avg_frame_rate.numerator}/{gop_index.avg_frame_rate.denominator}"
        threads = _cpu_threads()
        hevc = gop_index.codec_name == "hevc"

        if hevc:
            prof = _X265_PROFILES.get(gop_index.profile.lower())
            enc = [
                "-c:v", "libx265", "-preset", preset,
                "-x265-params", f"pools={threads}:log-level=error:repeat-headers=1",
                *(["-profile:v", prof] if prof else []),
            ]
        else:
            prof = _X264_PROFILES.get(gop_index.profile.lower())
            enc = [
                "-c:v", "libx264", "-preset", preset, "-threads", str(threads),
                "-x264-params", "sps-id=1:repeat-headers=1",
                *(["-profile:v", prof] if prof else []),
            ]

        if max_bitrate:
            peak = str(int(max_bitrate * 1.5))
            enc += ["-b:v", str(int(max_bitrate)), "-maxrate", peak, "-bufsize", peak]
        else:
            enc += ["-crf", str(qp + 5 if hevc else qp)]

        color_args: list[str] = []
        if gop_index.color_primaries:
            color_args += ["-color_primaries", gop_index.color_primaries]
        if gop_index.color_trc:
            color_args += ["-color_trc", gop_index.color_trc]
        if gop_index.colorspace:
            color_args += ["-colorspace", gop_index.colorspace]

        tb_args: list[str] = []
        if gop_index.time_base.numerator == 1 and gop_index.time_base.denominator > 0:
            tb_args = ["-video_track_timescale", str(gop_index.time_base.denominator)]

        vf = (EVEN + FROM_BGR) if (w % 2 or h % 2) else FROM_BGR
        if gop_index.pix_fmt == "yuv420p10le":
            vf = vf.replace("format=yuv420p", "format=yuv420p10le")
        if gop_index.sar and gop_index.sar != Fraction(1, 1):
            vf = f"{vf},setsar={gop_index.sar.numerator}/{gop_index.sar.denominator}"

        cmd = [
            ffmpeg, "-y", "-nostdin", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", fps_str,
            "-i", "-",
            "-filter_threads", str(_filter_threads()),
            "-vf", vf,
            *enc,
            *color_args,
            *tb_args,
            "-bf", "0",
            "-an",
            str(out_path),
        ]
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._err)
        _enlarge_pipe(self._p.stdin)
        self.n = 0
        self._aborted = False
        self._write_err: BaseException | None = None
        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(1, queue_size))
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._p.stdin is not None
        try:
            while not self._aborted:
                item = self._q.get()
                if item is None:
                    return
                try:
                    self._p.stdin.write(item.data)
                except OSError:
                    if not self._aborted:
                        self._write_err = FFmpegError(self._errors())
                    return
        except BaseException as e:
            if not self._aborted:
                self._write_err = e

    def write(self, frame_bgr: np.ndarray, times: int = 1) -> None:
        if times <= 0:
            return
        arr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        for _ in range(times):
            while not self._aborted:
                if self._write_err is not None:
                    raise self._write_err
                try:
                    self._q.put(arr, timeout=0.5)
                    self.n += 1
                    break
                except queue.Full:
                    continue
            else:
                raise FFmpegError("matched segment encoder aborted")

    def close(self) -> None:
        try:
            while self._thread.is_alive() and self._write_err is None and not self._aborted:
                try:
                    self._q.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue
            self._thread.join()
            if self._p.stdin is not None and not self._p.stdin.closed:
                try:
                    self._p.stdin.close()
                except OSError:
                    pass
            if self._write_err is not None:
                raise self._write_err
            if self._p.wait() != 0:
                raise FFmpegError(self._errors())
        finally:
            if not self._err.closed:
                self._err.close()

    def abort(self) -> None:
        self._aborted = True
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        try:
            if self._p.poll() is None:
                self._p.kill()
            if self._p.stdin is not None and not self._p.stdin.closed:
                try:
                    self._p.stdin.close()
                except OSError:
                    pass
            self._thread.join(timeout=5.0)
            self._p.wait()
        finally:
            if not self._err.closed:
                self._err.close()

    def _errors(self) -> str:
        if self._p.stdin is not None and not self._p.stdin.closed:
            try:
                self._p.stdin.close()
            except OSError:
                pass
        rc = self._p.wait()
        if self._err.closed:
            return f"matched segment ffmpeg ended ({rc})"
        self._err.seek(0)
        return f"matched segment ffmpeg ended ({rc}): " + self._err.read().decode(errors="replace")[-2000:]


def wrap_segment_to_ts(
    mp4_path: Path,
    ts_path: Path,
    *,
    codec_name: str,
    ffmpeg: str = "ffmpeg",
) -> Path:
    """Pure bitstream copy wrapping an MP4 segment into Annex-B MPEG-TS (zero re-encode)."""
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    bsf = "hevc_mp4toannexb" if codec_name == "hevc" else "h264_mp4toannexb"
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-nostdin", "-loglevel", "error",
            "-i", str(mp4_path),
            "-c:v", "copy", "-bsf:v", bsf, "-an",
            str(ts_path),
        ],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not ts_path.is_file():
        raise FFmpegError(f"failed to wrap segment {mp4_path.name} to Annex-B TS: {proc.stderr[-1000:]}")
    return ts_path


def concat_gop_segments(
    part_paths: list[Path],
    src_path: Path,
    dst_path: Path,
    *,
    codec_name: str,
    work_dir: Path,
    subtitles: Path | None = None,
    comment: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Losslessly concatenate clean + restored GOP segments (MP4 or pre-wrapped TS) with audio & subtitles."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    is_mp4 = dst_path.suffix.lower() in (".mp4", ".mov")
    hevc = codec_name == "hevc"

    ts_dir = work_dir / "ts_parts"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_paths: list[Path] = []
    for idx, p in enumerate(part_paths):
        if p.suffix.lower() == ".ts":
            ts_paths.append(p)
        else:
            ts = ts_dir / f"part_{idx:04d}.ts"
            ts_paths.append(wrap_segment_to_ts(p, ts, codec_name=codec_name, ffmpeg=ffmpeg))

    lst = ts_dir / "concat.txt"
    lst.write_text(
        "\n".join(
            f"file '{ts.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for ts in ts_paths
        ) + "\n",
        encoding="utf-8",
    )

    audio_src = ensure_muxable_audio(src_path, work_dir, ffmpeg=ffmpeg) if is_mp4 else src_path
    audio_codecs = _audio_codecs(audio_src)
    if not audio_codecs or not is_mp4 or all(c in MP4_AUDIO for c in audio_codecs):
        audio_args = ["-c:a", "copy"]
    else:
        audio_args = ["-c:a", "aac", "-b:a", "192k"]

    sub_inputs: list[str] = []
    sub_opts: list[str] = []
    if subtitles is not None:
        same_src = subtitles.resolve() == audio_src.resolve()
        sub_opts, _ = subtitle_options(subtitle_codecs(subtitles), dst_path, 1 if same_src else 2)
        if sub_opts and not same_src:
            sub_inputs = ["-i", str(subtitles)]

    tag_args = ["-tag:v", "hev1" if hevc else "avc3"] if is_mp4 else []
    mp4_flags = ["-movflags", "+faststart"] if is_mp4 else []
    comment_args = ["-metadata", f"comment={comment}"] if comment else []

    def _run_mux(a_args: list[str], s_in: list[str], s_opt: list[str]) -> subprocess.CompletedProcess[str]:
        cmd = [
            ffmpeg, "-y", "-nostdin", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst),
            "-i", str(audio_src),
            *s_in,
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "copy",
            *tag_args,
            *a_args,
            *s_opt,
            *comment_args,
            *mp4_flags,
            str(dst_path),
        ]
        return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")

    proc = _run_mux(audio_args, sub_inputs, sub_opts)
    if (proc.returncode != 0 or not dst_path.is_file()) and sub_opts:
        logger.warning(
            "TPU smart-remux: could not keep subtitles (%s); retrying without subtitles",
            proc.stderr.strip()[-300:],
        )
        sub_inputs, sub_opts = [], []
        proc = _run_mux(audio_args, [], [])
    if (proc.returncode != 0 or not dst_path.is_file()) and audio_args == ["-c:a", "copy"] and audio_codecs:
        logger.warning(
            "TPU smart-remux: audio stream-copy failed (%s); retrying with AAC re-encode",
            proc.stderr.strip()[-300:],
        )
        proc = _run_mux(["-c:a", "aac", "-b:a", "192k"], sub_inputs, sub_opts)
    if proc.returncode != 0 or not dst_path.is_file():
        raise FFmpegError(f"failed to concat smart-remux segments: {proc.stderr[-1500:]}")
    try:
        probe(dst_path)
    except NoVideoTrack as e:
        dst_path.unlink(missing_ok=True)
        raise FFmpegError(f"smart-remux output has no video track: {e}") from None
