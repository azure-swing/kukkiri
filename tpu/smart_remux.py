"""Fast low-resolution mosaic scan + lossless GOP stream-copy smart remux for TPU VMs.

On Cloud TPU / Colab TPU VMs (no NVDEC / NVENC), decoding full 1080p/4K frames and
software re-encoding every untouched frame with ``libx264`` caps mosaic-free throughput
at ~50-65 fps (~1.7x-2.2x realtime).

Smart GOP remux eliminates that bottleneck on sparse-mosaic videos:
1. **Pass 1 (Low-res fast scan)**: FFmpeg decodes directly to the detector's native
   ``384x384`` resolution (14x smaller pipe payload, zero Python ``cv2.resize``) and
   streams batches into TPU RF-DETR + ``GappedTracker`` (~15x-25x realtime on 1080p60).
2. **GOP planning**: Maps candidate non-face mosaic tracks onto exact closed-GOP
   boundaries (with safety padding and small-gap merging).
3. **Pass 2 (Lossless clean copy + full-res dirty restore)**:
   - Clean GOPs are copied bit-for-bit with zero decoding/re-encoding via PyAV packet
     demux/mux (~0.5s total for a 650 MB file).
   - Dirty GOPs are restored at full resolution using the exact TPU LTX + BasicVSR++
     pipeline and encoded with matched codec/profile/color/timescale/fps + in-band
     parameter sets (``sps-id=1:repeat-headers=1``).
   - All parts are concatenated losslessly (via Annex-B ``.ts`` + ``avc3``/``hev1``
     for MP4/MOV) with original audio and subtitles preserved.
"""

from __future__ import annotations

import logging
import queue
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from kukkiri.errors import FFmpegError
from kukkiri.video_io import MP4_AUDIO, subtitle_codecs, subtitle_options
from tpu.video_io import (
    EVEN,
    FROM_BGR,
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

    c = av.open(str(src_path))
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

    # Compatibility checks for bit-exact lossless GOP copy + concat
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
        # Reject strongly VFR streams where frame durations vary widely (>15% spread)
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
    """Partition ``gop_index.gops`` into alternating ``clean`` and ``dirty`` spans.

    Args:
        gop_index: Indexed closed GOPs of the source video.
        dirty_intervals: Candidate mosaic spans ``(start_src_frame, end_src_frame)`` inclusive.
        pad_frames: Extra source frames added on both ends of each dirty interval before
            snapping outward to GOP boundaries, preserving temporal context.
        merge_gap_gops: Merge two dirty runs separated by at most this many clean GOPs.
    """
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

    # Merge tiny clean gaps between dirty runs to avoid redundant split/concat overhead
    if merge_gap_gops > 0 and any(dirty_flags):
        i = 0
        while i < n_gops:
            if not dirty_flags[i]:
                i += 1
                continue
            j = i + 1
            while j < n_gops and dirty_flags[j]:
                j += 1
            # Clean gap [j, k)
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


def _cut_flags_u8(batch_u8: np.ndarray, n: int, prev_hist: np.ndarray | None, cut_tv: float) -> tuple[list[bool], np.ndarray]:
    """Fast 3D histogram scene-cut detection directly on ``(B, res, res, 3)`` uint8 batches."""
    hists = np.empty((n, 512), dtype=np.float32)
    for i in range(n):
        small = cv2.resize(batch_u8[i], (64, 36), interpolation=cv2.INTER_AREA)
        q = (small.astype(np.int32) >> 5)
        idx = (q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).reshape(-1)
        h = np.bincount(idx, minlength=512).astype(np.float32)
        hists[i] = h / float(idx.size)
    prevs = np.concatenate([hists[:1] if prev_hist is None else prev_hist[None], hists[:-1]], axis=0)
    tv = 0.5 * np.abs(hists - prevs).sum(axis=1)
    return (tv > cut_tv).tolist(), hists[-1]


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
    ffmpeg: str = "ffmpeg",
    progress: Callable[[float, int, int, float | None], None] | None = None,
) -> tuple[list[tuple[int, int]], int, float]:
    """Pass 1: Decode directly at detector resolution (384x384) and scan for mosaic tracks.

    Returns ``(dirty_src_intervals, n_scanned_frames, scan_seconds)``.
    Intervals are inclusive source-frame index pairs ``(src_start, src_end)``.
    """
    from tpu.pipeline import FACE_LABEL, MOSAIC_LABEL, GappedTracker, is_face_track

    t0 = time.time()
    res = int(getattr(det, "resolution", 384))
    batch_sz = int(getattr(det, "batch_size", detect_batch))
    orig_hw = (gop_index.height, gop_index.width)
    est_scan = max(1, -(-gop_index.total_frames // max(1, stride)))

    vf_parts = []
    if stride > 1:
        vf_parts.append(f"select=not(mod(n\\,{stride}))")
    vf_parts.append(f"scale={res}:{res}:flags=bilinear")
    vf = ",".join(vf_parts)

    cmd = [
        ffmpeg, "-nostdin", "-loglevel", "error",
        "-threads", str(_cpu_threads()),
        "-i", str(src_path),
        "-filter_threads", str(_filter_threads()),
        "-vf", vf,
        "-vsync", "vfr",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    err = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
    _enlarge_pipe(proc.stdout)

    frame_bytes = res * res * 3
    bq: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue(maxsize=4)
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
                    if pos == off:
                        break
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

    rt = threading.Thread(target=_reader, name="tpu-fast-scan-decode", daemon=True)
    rt.start()

    tk = GappedTracker(max_gap=gap, min_length=min_length)
    # Pass 1 is conservative: never reject candidates due to 384x384 downscale blur;
    # Pass 2 runs full-resolution _looks_mosaic_np on every dirty GOP.
    tk.mosaic_at = lambda _fi, _cells: True
    dirty_intervals: list[tuple[int, int]] = []
    prev_hist = None
    fi = 0
    last_log = 0.0

    def _collect(tracks) -> None:
        for tr in tracks:
            if is_face_track(tr):
                continue
            s_src = tr.start * stride
            e_src = min(gop_index.total_frames - 1, (tr.end + 1) * stride - 1)
            dirty_intervals.append((s_src, e_src))

    try:
        while True:
            item = bq.get()
            if item is None:
                break
            buf, n = item
            cuts, prev_hist = _cut_flags_u8(buf, n, prev_hist, cut_tv)
            per_frame = det.detect_resized_u8(buf, n, orig_hw)
            for cut, dets in zip(cuts, per_frame):
                dets = [d for d in dets if d.label in (MOSAIC_LABEL, FACE_LABEL)]
                if cut and fi > 0:
                    _collect(tk.finish())
                _collect(tk.push(fi, dets))
                fi += 1
            now = time.time()
            if progress and (now - last_log > 2.0 or fi >= est_scan):
                last_log = now
                rate = fi / max(now - t0, 1e-3)
                eta = max(0.0, est_scan - fi) / max(rate, 1e-3)
                progress(min(100.0, 100.0 * fi / est_scan), fi, est_scan, eta)
        _collect(tk.finish())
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

    return dirty_intervals, fi, time.time() - t0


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

    inp = av.open(str(src_path))
    try:
        iv = inp.streams.video[0]
        seg_i = 0
        cur_seg = segments[0]
        cur_path = out_dir / f"seg_{seg_i:04d}_{cur_seg.kind}.mp4"
        out = av.open(str(cur_path), mode="w")
        ov = out.add_stream_from_template(iv)
        paths.append(cur_path)

        # Preserve exact B-frame (pts - dts) delay by subtracting the SAME offset from both.
        shift = gop_index.gops[cur_seg.start_gop].start_pts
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

                if pkt_idx >= cur_seg.start_frame:
                    pkt.stream = ov
                    if pkt.pts is not None:
                        pkt.pts -= shift
                    pkt.dts -= shift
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
    """Async CPU FFmpeg writer producing MP4 segments whose codec params match ``gop_index``.

    Writes in-band parameter sets with distinct ``sps-id=1`` (H.264) / ``repeat-headers=1``
    (HEVC) and identical frame rate, timescale, profile, pixel format, and color tags so
    restored dirty GOPs concatenate cleanly with lossless-copied clean GOPs.
    """

    def __init__(
        self,
        out_path: Path,
        gop_index: GopIndex,
        *,
        qp: int,
        max_bitrate: int | None,
        preset: str = "veryfast",
        ffmpeg: str = "ffmpeg",
        queue_size: int = 32,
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


def concat_gop_segments(
    part_paths: list[Path],
    src_path: Path,
    dst_path: Path,
    *,
    codec_name: str,
    work_dir: Path,
    subtitles: Path | None = None,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Losslessly concatenate clean + restored MP4 GOP segments with original audio & subtitles."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    is_mp4 = dst_path.suffix.lower() in (".mp4", ".mov")
    hevc = codec_name == "hevc"
    bsf = "hevc_mp4toannexb" if hevc else "h264_mp4toannexb"

    # Convert each MP4 part to Annex-B MPEG-TS (pure bitstream copy, zero re-encode)
    # so every IDR keyframe carries in-band SPS/PPS cleanly across original + libx264/x265 boundaries.
    ts_dir = work_dir / "ts_parts"
    ts_dir.mkdir(parents=True, exist_ok=True)
    ts_paths: list[Path] = []
    for idx, p in enumerate(part_paths):
        ts = ts_dir / f"part_{idx:04d}.ts"
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-nostdin", "-loglevel", "error",
                "-i", str(p),
                "-c:v", "copy", "-bsf:v", bsf, "-an",
                str(ts),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not ts.is_file():
            raise FFmpegError(f"failed to wrap segment {p.name} to Annex-B TS: {proc.stderr[-1000:]}")
        ts_paths.append(ts)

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

    cmd = [
        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(lst),
        "-i", str(audio_src),
        *sub_inputs,
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "copy",
        *tag_args,
        *audio_args,
        *sub_opts,
        *mp4_flags,
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not dst_path.is_file():
        raise FFmpegError(f"failed to concat smart-remux segments: {proc.stderr[-1500:]}")
