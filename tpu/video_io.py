"""Zero-PyTorch FFmpeg video decoding, encoding, transcoding, and muxing for TPU VMs.

Reuses kukkiri's pure-Python/FFmpeg/PyAV utilities (``kukkiri.video_io`` and ``kukkiri.mux``)
to preserve every transcoding feature on Google Cloud TPU / Colab:
- Full container/codec compatibility (MP4, MKV, MOV, AVI, WMV, TS, WebM, FLV, ...)
- Automatic SAR, rotation metadata, VFR (variable frame rate) frame-repeat sync
- Embedded audio stream copy + embedded subtitle preservation (MP4 text / MKV full)
- Live HLS preview streaming (``--live``) while restoring
- Fast keyframe section cutting (``--start`` / ``--duration``)
- Automatic damaged-stream repair via FFmpeg remux/re-encode
- Multi-core CPU encoding (``libx264`` / ``libx265``) tuned for 44+ vCPU TPU VMs
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

from kukkiri.errors import FFmpegError, SourceTruncated
from kukkiri.mux import LiveMuxer, fragment_idr_period
from kukkiri.tools import tool
from kukkiri.video_io import (
    ENCODE_MAX_SIDE,
    FROM_BGR,
    STANDARD_FPS,
    TO_BGR,
    _cadence_fps,
    _dense_fps,
    cut_section,
    frame_rate_mode,
    frame_repeats,
    plausible_fps,
    probe,
    subtitle_codecs,
)

logger = logging.getLogger(__name__)

VBR_PEAK = 1.5
TAIL_S = 3.0
REORDERED = 2


def output_size(height: int, width: int, max_pixels: int | None) -> tuple[int, int] | None:
    """Compute even-aligned target ``(height, width)`` when scaling is needed."""
    f = (1920 * 1080 / (height * width)) ** 0.5 if max_pixels and height * width > max_pixels else 1.0
    f = min(f, ENCODE_MAX_SIDE / max(height, width, 1))
    if f >= 1.0:
        return None
    return int(height * f / 2) * 2, int(width * f / 2) * 2


def stream_rate(info: dict, *, ltx: bool = True, max_fps: float | None = None, name: str = "", video: Path | None = None) -> tuple[float, int]:
    """Determine effective output FPS and frame stride (matches ``kukkiri.remaster.stream_rate``)."""
    fps = float(info.get("fps") or 30.0)
    n_frames = int(info.get("nb_frames") or 0)
    duration = float(info.get("video_duration") or 0)
    real = plausible_fps(fps, n_frames, duration, video)
    if real != fps and video is not None and _cadence_fps(video) is None:
        own = fps if fps <= 1.05 * STANDARD_FPS[-1] else _dense_fps(video)
        if own:
            try:
                uneven = bool(frame_repeats(video, own, n_frames, duration))
            except (OSError, subprocess.CalledProcessError, ValueError):
                uneven = False
            if uneven:
                fps = own
                while duration > 0 and n_frames / duration < fps / 2 * 1.05 and fps > 30 * 1.05:
                    fps /= 2
                real = fps
    if real != fps:
        logger.warning("%s: declares %.3f fps but holds %d frames over %.0f s: stamping at %.3f", name, fps, n_frames, duration, real)
        fps = real
    cap_fps = max_fps if max_fps is not None else (30.0 if ltx else 0.0)
    stride = 1
    while cap_fps and fps / stride > cap_fps * 1.05:
        stride += 1
    return fps, stride


def fit_codec(src: Path, codec: str, height: int, width: int, max_pixels: int | None) -> tuple[str, bool]:
    """Select HEVC automatically when frame dimensions exceed H.264's 4096px limit."""
    size = output_size(height, width, max_pixels)
    h, w = size if size else (height, width)
    if codec == "h264" and max(h, w) > 4096:
        logger.info("%s: %dx%d exceeds H.264 4096px limit -> switching encoder to HEVC", src.name, w, h)
        return "hevc", True
    return codec, False


def subtitle_source(src: Path, dst: Path, section: bool = False) -> Path | None:
    """Return ``src`` when embedded subtitles can be preserved into ``dst``."""
    if section:
        return None
    codecs = subtitle_codecs(src)
    if not codecs:
        return None
    if dst.suffix.lower() == ".mkv":
        return src
    text_codecs = {"subrip", "ass", "ssa", "webvtt", "mov_text", "text"}
    if any(c in text_codecs for c in codecs):
        return src
    return None


def repair_source_sw(video: Path, out_dir: Path, ffmpeg: str = "ffmpeg") -> Path:
    """Re-encode a damaged/truncated source into a clean MP4 using software FFmpeg."""
    out = Path(out_dir) / "repaired.mp4"
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-err_detect", "ignore_err", "-i", str(video),
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-c:a", "copy", "-movflags", "+faststart",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out.is_file():
        raise FFmpegError(f"failed to repair {video.name}: {proc.stderr[-1000:]}")
    return out


def prepare_section(
    src: Path,
    work_dir: Path,
    *,
    start: float | None = None,
    duration: float | None = None,
    ffmpeg: str = "ffmpeg",
) -> tuple[Path, bool]:
    """Cut a section if ``start`` or ``duration`` is specified, else return ``(src, False)``."""
    if start is None and duration is None:
        return src, False
    cut_out = Path(work_dir) / f"section{src.suffix or '.mp4'}"
    cut_section(src, cut_out, start or 0.0, duration, ffmpeg=ffmpeg)
    return cut_out, True


def _lost_at_end(video: Path, lost: int, fps: float) -> bool:
    try:
        length = probe(video)["video_duration"]
        for part in (["-read_intervals", f"{max(0.0, length - TAIL_S):.3f}%+{length + 1:.3f}"], []):
            proc = subprocess.run(
                [tool("ffprobe"), "-v", "quiet", "-select_streams", "v:0", *part,
                 "-show_entries", "frame=best_effort_timestamp_time:stream=start_time", "-of", "json", str(video)],
                capture_output=True, encoding="utf-8", errors="replace",
            )
            j = json.loads(proc.stdout, strict=False)
            times = sorted(float(f["best_effort_timestamp_time"]) for f in j.get("frames", []))
            if times:
                break
        n = round((float(j["streams"][0]["start_time"]) + length - times[0]) * fps)
    except (OSError, FFmpegError, ValueError, LookupError):
        return False
    missing = set(range(n)) - {round((t - times[0]) * fps) for t in times}
    return len(times) + lost == n and len(missing) == lost and min(missing) >= n - lost - REORDERED


class TpuFrameStore:
    """Streaming FFmpeg frame reader storing BGR uint8 NumPy arrays with bounded RAM backpressure.

    Zero PyTorch dependency; mirrors ``kukkiri.video_io_sw.FfmpegFrameStore`` and supports
    random indexed reads inside the active sliding window + ``release(fi)`` memory reclamation.
    """

    def __init__(
        self,
        video: Path,
        *,
        batch: int = 32,
        scale_to: tuple[int, int] | None = None,
        budget_bytes: int = 4 << 30,
        min_window: int = 256,
        stride: int = 1,
        ffmpeg: str = "ffmpeg",
        start: int = 0,
        end: int | None = None,
    ) -> None:
        info = probe(video)
        self.video = Path(video)
        self.ffmpeg = ffmpeg
        self.stride = max(1, int(stride))
        self.batch = max(1, int(batch))
        self.device = None  # signals pure NumPy frames (no torch Tensor)
        self._src_hw = self.hw = (int(info["height"]), int(info["width"]))
        self._expected = int(info.get("nb_frames") or 0)
        self._src_fps = float(info.get("fps") or 30.0)
        total = self._expected or round(self._src_fps * float(info.get("duration") or 0.0))
        self._first = -(-start // self.stride) * self.stride
        self._end = end
        self.n = len(range(self._first, total if end is None else end, self.stride))
        self.fps = self._src_fps / self.stride
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        frame_bytes = max(1, self.hw[0] * self.hw[1] * 3)
        self.max_window = max(min_window, int(budget_bytes // frame_bytes)) if budget_bytes > 0 else max(min_window, 1 << 20)
        self._buf: dict[int, np.ndarray] = {}
        self._cv = threading.Condition()
        self._head = 0
        self._low = 0
        self.decoded = 0
        self._done = False
        self._stopped = False

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> np.ndarray:
        with self._cv:
            while idx not in self._buf:
                if self._done or self._stopped:
                    raise IndexError(f"frame {idx} unavailable (decoded={self._head}, low={self._low})")
                self._cv.wait(timeout=0.5)
            return self._buf[idx]

    def release(self, idx: int) -> None:
        with self._cv:
            self._buf.pop(idx, None)
            if idx >= self._low:
                self._low = idx + 1
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

    def _raw_batches(self):
        h, w = self._src_hw
        cmd = [
            self.ffmpeg, "-loglevel", "error", "-noautorotate",
            "-i", str(self.video), "-map", "0:v:0",
            *frame_rate_mode(self.ffmpeg, "passthrough"),
            "-vf", TO_BGR, "-f", "rawvideo", "-",
        ]
        err = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        got = 0
        try:
            while not self._stopped:
                buf = np.empty((self.batch, h, w, 3), np.uint8)
                mv, off = memoryview(buf).cast("B"), 0
                while off < buf.nbytes:
                    k = p.stdout.readinto(mv[off:])
                    if not k:
                        break
                    off += k
                n = off // (h * w * 3)
                got += n
                if n:
                    yield buf[:n]
                if n < self.batch:
                    break
            rc = p.wait()
            err.seek(0)
            why = err.read().decode(errors="replace")[-2000:]
            if not self._stopped:
                if not got:
                    raise FFmpegError(f"no frames could be read from {self.video.name} ({rc}): {why}")
                lost = self._expected - got
                if (rc or why) and lost > 0 and not (lost <= 2 and _lost_at_end(self.video, lost, self._src_fps)):
                    raise SourceTruncated(got, self._expected, self._src_fps)
        finally:
            if p.poll() is None:
                p.kill()
            if p.stdout is not None:
                p.stdout.close()
            p.wait()
            err.close()

    def iter_batches(self):
        src_idx = 0
        try:
            for batch in self._raw_batches():
                keep = [
                    k for k in range(len(batch))
                    if (src_idx + k) % self.stride == 0
                    and (src_idx + k) >= self._first
                    and (self._end is None or (src_idx + k) < self._end)
                ]
                src_idx += len(batch)
                if not keep:
                    if self._end is not None and src_idx >= self._end:
                        break
                    continue
                with self._cv:
                    while self._head - self._low > self.max_window and not self._stopped:
                        self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
                if self.scale_to is not None:
                    th, tw = self.scale_to
                    out = [cv2.resize(batch[k], (tw, th), interpolation=cv2.INTER_AREA) for k in keep]
                else:
                    out = [batch[k].copy() for k in keep]
                with self._cv:
                    for arr in out:
                        self._buf[self._head] = arr
                        self._head += 1
                    self.decoded = self._head
                    self._cv.notify_all()
                yield out
        finally:
            with self._cv:
                self._done = True
                self.n = self._head
                self._cv.notify_all()


def encoder_args(codec: str, qp: int, max_bitrate: int | None, preset: str = "veryfast") -> list[str]:
    hevc = codec == "hevc"
    threads = str(min(16, max(2, os.cpu_count() or 4)))
    lib = ["-c:v", "libx265" if hevc else "libx264", "-preset", preset, "-threads", threads]
    if max_bitrate:
        peak = str(int(max_bitrate * VBR_PEAK))
        return [*lib, "-b:v", str(int(max_bitrate)), "-maxrate", peak, "-bufsize", peak]
    return [*lib, "-crf", str(qp + 5 if hevc else qp)]


class TpuVideoWriter:
    """Zero-PyTorch FFmpeg encoder piping elementary H.264/HEVC stream into ``kukkiri.mux.LiveMuxer``."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        qp: int,
        stream,
        *,
        max_bitrate: int | None = None,
        idr_period: int | None = None,
        ffmpeg: str = "ffmpeg",
        codec: str = "h264",
        preset: str = "veryfast",
    ) -> None:
        enc = encoder_args(codec, qp, max_bitrate, preset=preset)
        cmd = [
            ffmpeg, "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
            "-i", "-", "-vf", FROM_BGR, *enc,
            "-bf", "0", *(["-g", str(idr_period)] if idr_period else []),
            "-f", codec, "-",
        ]
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stream, stderr=self._err)
        self.n = 0

    def write(self, frame_bgr: np.ndarray) -> None:
        try:
            self._p.stdin.write(np.ascontiguousarray(frame_bgr, dtype=np.uint8).data)
        except OSError:
            raise FFmpegError(self._errors()) from None
        self.n += 1

    def close(self) -> None:
        try:
            self._p.stdin.close()
        except OSError:
            pass
        if self._p.wait() != 0:
            raise FFmpegError(self._errors())
        self._err.close()

    def _errors(self) -> str:
        rc = self._p.wait()
        self._err.seek(0)
        return f"ffmpeg encoder ended ({rc}): " + self._err.read().decode(errors="replace")[-2000:]

    def abort(self) -> None:
        try:
            self._p.kill()
            self._p.wait()
        finally:
            self._err.close()


def concat_video_parts(part_paths: list[Path], src: Path, dst: Path, *, ffmpeg: str = "ffmpeg", subtitles: Path | None = None) -> None:
    """Losslessly concatenate multi-chip TPU video shards and re-mux original audio + subtitles."""
    with tempfile.TemporaryDirectory(prefix="kukkiri_concat_") as td:
        lst = Path(td) / "parts.txt"
        lst.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in part_paths) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(lst),
            "-i", str(src),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "copy", "-c:a", "copy",
        ]
        if subtitles is not None:
            cmd += ["-map", "1:s?", "-c:s", "copy" if dst.suffix.lower() == ".mkv" else "mov_text"]
        if dst.suffix.lower() == ".mp4":
            cmd += ["-movflags", "+faststart"]
        cmd.append(str(dst))
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise FFmpegError(f"failed to concatenate TPU shards: {proc.stderr[-1500:]}")


__all__ = [
    "LiveMuxer",
    "TpuFrameStore",
    "TpuVideoWriter",
    "concat_video_parts",
    "fit_codec",
    "fragment_idr_period",
    "output_size",
    "prepare_section",
    "repair_source_sw",
    "stream_rate",
    "subtitle_source",
]
