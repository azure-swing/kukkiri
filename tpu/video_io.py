"""Zero-PyTorch FFmpeg video decoding, encoding, transcoding, and muxing for TPU VMs.

Reuses kukkiri's pure-Python/FFmpeg/PyAV utilities (``kukkiri.video_io`` and ``kukkiri.mux``)
while eliminating all PyTorch/NVDEC/NVENC assumptions for CPU-only FFmpeg on Google Cloud TPU
and Colab TPU VMs (44-96 vCPUs):
- Full container/codec compatibility (MP4, MKV, MOV, AVI, WMV, TS, WebM, FLV, ...)
- Automatic audio-only AAC transcoding for non-MP4 audio (WMA/Vorbis/DTS/FLAC) with zero video re-encode
- Automatic SAR, rotation metadata, odd-dimension padding, VFR frame-repeat sync
- Embedded audio stream copy + embedded subtitle preservation (MP4 text / MKV full)
- Live HLS preview streaming (``--live``) while restoring
- Zero-PyTorch keyframe section cutting (``--start`` / ``--duration``)
- Automatic damaged-stream repair via multi-core software FFmpeg
- High-throughput CPU decode/encode (FFmpeg-side scaling & stride decimation, zero-copy
  per-frame pipe reads, enlarged Linux pipes via ``F_SETPIPE_SZ``, bounded async encoder queue,
  and explicit ``libx264``/``libx265`` thread pool control)
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from kukkiri.errors import FFmpegError, SourceTruncated
from kukkiri.mux import LiveMuxer, fragment_idr_period
from kukkiri.tools import tool
from kukkiri.video_io import (
    ACCURATE,
    ENCODE_MAX_SIDE,
    EVEN,
    FROM_BGR,
    MP4_AUDIO,
    STANDARD_FPS,
    TO_BGR,
    _all_frames_read,
    _cadence_fps,
    _dense_fps,
    _ffmpeg_version,
    _keyframe_before,
    frame_rate_mode,
    frame_repeats,
    plausible_fps,
    probe,
    subtitle_codecs,
    subtitle_options,
)

logger = logging.getLogger(__name__)

VBR_PEAK = 1.5
TAIL_S = 3.0
REORDERED = 2
_F_SETPIPE_SZ = 1031


def _cpu_threads(cap: int = 16) -> int:
    return min(cap, max(2, os.cpu_count() or 4))


def _filter_threads(cap: int = 8) -> int:
    return min(cap, max(2, (os.cpu_count() or 4) // 2))


def _enlarge_pipe(stream, sizes: tuple[int, ...] = (4 << 20, 2 << 20, 1 << 20)) -> None:
    """Increase Linux pipe capacity from 64 KiB up to 1-4 MiB to cut rawvideo context switches."""
    if stream is None:
        return
    try:
        import fcntl

        fd = stream.fileno()
    except (ImportError, OSError, AttributeError, ValueError):
        return
    for sz in sizes:
        try:
            fcntl.fcntl(fd, _F_SETPIPE_SZ, sz)
            return
        except OSError:
            continue


def _audio_codecs(video: Path) -> list[str]:
    try:
        proc = subprocess.run(
            [
                tool("ffprobe"), "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(video),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return []
    if proc.returncode != 0:
        return []
    return [line.strip().lower() for line in proc.stdout.splitlines() if line.strip()]


def probe_ffmpeg_capabilities(ffmpeg: str = "ffmpeg") -> dict:
    """Inspect FFmpeg, ffprobe, PyAV, and software H.264/HEVC encoder availability on a TPU VM."""
    ffmpeg_path = shutil.which(ffmpeg) or ffmpeg
    try:
        ffprobe_path = tool("ffprobe")
    except Exception:
        ffprobe_path = shutil.which("ffprobe")

    ver = _ffmpeg_version(ffmpeg)
    ver_str = f"{ver[0]}.{ver[1]}" if ver != (0, 0) else "unknown"
    if ver_str == "unknown":
        try:
            first_line = subprocess.run(
                [ffmpeg, "-version"],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            ).stdout.splitlines()[0]
            parts = first_line.split()
            if len(parts) >= 3 and parts[0].lower() == "ffmpeg" and parts[1].lower() == "version":
                ver_str = parts[2]
        except (OSError, subprocess.TimeoutExpired, IndexError):
            pass
    has_x264 = False
    has_x265 = False
    try:
        enc_out = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        ).stdout
        has_x264 = "libx264" in enc_out
        has_x265 = "libx265" in enc_out
    except (OSError, subprocess.TimeoutExpired):
        pass

    pyav_ver: str | None = None
    try:
        import av

        pyav_ver = getattr(av, "__version__", "installed")
    except Exception:
        pyav_ver = None

    return {
        "ffmpeg": ffmpeg_path,
        "ffprobe": ffprobe_path,
        "ffmpeg_version": ver_str,
        "encoders": {"libx264": has_x264, "libx265": has_x265},
        "pyav": pyav_ver,
    }


def output_size(height: int, width: int, max_pixels: int | None) -> tuple[int, int] | None:
    """Compute even-aligned target ``(height, width)`` when scaling is needed."""
    f = (max_pixels / (height * width)) ** 0.5 if max_pixels and height * width > max_pixels else 1.0
    f = min(f, ENCODE_MAX_SIDE / max(height, width, 1))
    if f >= 1.0:
        return None
    return int(height * f / 2) * 2, int(width * f / 2) * 2


def stream_rate(
    info: dict,
    *,
    ltx: bool = True,
    max_fps: float | None = None,
    name: str = "",
    video: Path | None = None,
) -> tuple[float, int]:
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


def ensure_muxable_audio(src: Path, work_dir: Path, ffmpeg: str = "ffmpeg") -> Path:
    """Ensure ``LiveMuxer`` receives MP4-compatible audio without re-encoding video.

    TPU VMs skip GPU's ``gpu_readable_source`` (no NVDEC), so sources like ``.wmv/.mkv/.avi/.webm``
    with WMA/Vorbis/DTS/FLAC/Opus audio would crash ``LiveMuxer``'s fragmented MP4 muxer.
    When incompatible audio is detected, this transcodes audio-only into a lightweight ``.m4a``
    file (<1 s) so the video stream stays completely untouched.
    """
    codecs = _audio_codecs(src)
    if not codecs or all(c in MP4_AUDIO for c in codecs):
        return src
    out = Path(work_dir) / "audio_aac.m4a"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
        "-i", str(src),
        "-vn", "-map", "0:a",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        raise FFmpegError(f"failed to transcode audio ({codecs}) for {src.name}: {proc.stderr[-1000:]}")
    logger.info("TPU audio: transcoded %s audio (%s) -> AAC for MP4 muxing (zero video re-encode)", src.name, ",".join(codecs))
    return out


def repair_source_sw(video: Path, out_dir: Path, ffmpeg: str = "ffmpeg") -> Path:
    """Re-encode a damaged/truncated source into a clean MP4 using multi-core software FFmpeg."""
    out = Path(out_dir) / "repaired.mp4"
    try:
        info = probe(video)
        w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    except Exception:
        w, h = 0, 0
    big = max(w, h) > ENCODE_MAX_SIDE
    threads = _cpu_threads()
    if big:
        vcodec = [
            "-c:v", "libx265", "-preset", "veryfast", "-crf", "17",
            "-x265-params", f"pools={threads}:log-level=error", "-tag:v", "hvc1",
        ]
    else:
        vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", str(threads)]

    audio_codecs = _audio_codecs(video)
    audio_args = ["-c:a", "copy"] if (not audio_codecs or all(c in MP4_AUDIO for c in audio_codecs)) else ["-c:a", "aac", "-b:a", "192k"]
    vf_args = ["-vf", EVEN.rstrip(",")] if (w % 2 or h % 2) else []

    cmd = [
        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
        "-threads", str(threads),
        "-err_detect", "ignore_err", "-i", str(video),
        "-map", "0:v:0", "-map", "0:a?",
        *vf_args,
        *vcodec,
        "-pix_fmt", "yuv420p",
        *frame_rate_mode(ffmpeg, "cfr"),
        *audio_args,
        "-movflags", "+faststart",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out.is_file():
        raise FFmpegError(f"failed to repair {video.name}: {proc.stderr[-1000:]}")
    return out


def cut_section_sw(
    video: Path,
    out: Path,
    start: float,
    duration: float | None,
    ffmpeg: str = "ffmpeg",
) -> tuple[Path, float]:
    """Zero-PyTorch section cutter (stream-copy fast path + multi-core software fallback).

    Unlike ``kukkiri.video_io.cut_section``, never imports ``kukkiri.video_io_gpu`` (which
    requires ``torch``) and does not reject AV1/VP9/10-bit/MKV stream copies that software
    FFmpeg decodes natively on TPU VMs.
    """
    info = probe(video)
    key = _keyframe_before(video, start)
    if key is not None:
        length = duration + start - key if duration else max(float(info.get("duration") or 0.0) - key, 0.0)
        cmd = [
            ffmpeg, "-y", "-nostdin", "-loglevel", "error",
            "-ss", f"{key:.6f}", "-i", str(video),
            *(["-t", f"{length:.3f}"] if duration else []),
            "-map", "0:v:0", "-map", "0:a?",
            "-c", "copy", str(out),
        ]
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
        if proc.returncode == 0 and out.is_file() and out.stat().st_size > 0 and _all_frames_read(out):
            return out, key

    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    big = max(w, h) > ENCODE_MAX_SIDE
    threads = _cpu_threads()
    if big:
        vcodec = [
            "-c:v", "libx265", "-preset", "veryfast", "-crf", "17",
            "-x265-params", f"pools={threads}:log-level=error", "-tag:v", "hvc1",
        ]
    else:
        vcodec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-threads", str(threads)]

    vf_args = ["-vf", EVEN.rstrip(",")] if (w % 2 or h % 2) else []
    mp4_flags = ["-movflags", "+faststart"] if out.suffix.lower() in (".mp4", ".mov") else []
    cmd = [
        ffmpeg, "-y", "-nostdin", "-loglevel", "error",
        "-threads", str(threads),
        "-ss", f"{start:.3f}", "-i", str(video),
        *(["-t", f"{duration:.3f}"] if duration else []),
        "-map", "0:v:0", "-map", "0:a?",
        *vf_args,
        *vcodec,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        *mp4_flags,
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not out.is_file():
        raise FFmpegError(f"failed to cut section from {video.name}: {proc.stderr[-1500:]}")
    return out, start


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
    cut_section_sw(src, cut_out, start or 0.0, duration, ffmpeg=ffmpeg)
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


def _read_exact_into(stream, buf: np.ndarray) -> int:
    """Read raw bytes directly into ``buf``, returning exact bytes read."""
    mv = memoryview(buf).cast("B")
    off, total = 0, mv.nbytes
    while off < total:
        k = stream.readinto(mv[off:])
        if not k:
            break
        off += k
    return off


class TpuFrameStore:
    """Streaming CPU-FFmpeg frame reader storing BGR uint8 NumPy arrays with bounded RAM backpressure.

    Optimized for TPU VMs (no NVDEC):
    - Multi-threaded FFmpeg decode (``-threads``) & ``swscale`` (``-filter_threads``)
    - Enlarged Linux pipe buffer (``F_SETPIPE_SZ`` up to 4 MiB)
    - FFmpeg-side downscaling (``scale_to``) and stride decimation (``select``) so dropped/oversized
      pixels never cross the OS pipe or trigger single-threaded Python ``cv2.resize``
    - Zero-copy per-frame ``readinto`` allocation so ``release(idx)`` reclaims RAM immediately
    - Deadlock-free abort handling (never calls ``p.wait()`` before ``p.kill()`` when stopped)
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
        # Push stride decimation into FFmpeg when reading the full stream from frame 0
        self._ffmpeg_select = self.stride > 1 and self._first == 0 and self._end is None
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

    def _build_decode_vf(self) -> str:
        parts: list[str] = []
        if self._ffmpeg_select:
            parts.append(f"select=not(mod(n\\,{self.stride}))")
        if self.scale_to is not None:
            th, tw = self.scale_to
            # Scale + YUV->BGR inside multi-threaded swscale (4x less pipe traffic on 4K->1080p)
            parts.append(
                f"scale={tw}:{th}:in_color_matrix=bt601:out_range=pc:"
                f"flags=area+accurate_rnd+full_chroma_int+full_chroma_inp,format=bgr24"
            )
        else:
            parts.append(TO_BGR)
        return ",".join(parts)

    def _raw_kept_batches(self):
        out_h, out_w = self.hw
        frame_bytes = out_h * out_w * 3
        dec_threads = str(_cpu_threads())
        flt_threads = str(_filter_threads())
        cmd = [
            self.ffmpeg, "-nostdin", "-loglevel", "error",
            "-threads", dec_threads,
            "-noautorotate",
            "-i", str(self.video), "-map", "0:v:0",
            *frame_rate_mode(self.ffmpeg, "passthrough"),
            "-filter_threads", flt_threads,
            "-vf", self._build_decode_vf(),
            "-f", "rawvideo", "-",
        ]
        err = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=0)
        assert p.stdout is not None
        _enlarge_pipe(p.stdout)

        got = 0
        src_idx = 0
        discard_buf: np.ndarray | None = None
        try:
            eof = False
            while not self._stopped and not eof:
                kept: list[np.ndarray] = []
                while len(kept) < self.batch and not self._stopped:
                    if not self._ffmpeg_select and self._end is not None and src_idx >= self._end:
                        eof = True
                        break
                    want = self._ffmpeg_select or (
                        src_idx >= self._first
                        and (src_idx % self.stride == 0)
                        and (self._end is None or src_idx < self._end)
                    )
                    if want:
                        frame = np.empty((out_h, out_w, 3), dtype=np.uint8)
                        nread = _read_exact_into(p.stdout, frame)
                        if nread < frame_bytes:
                            eof = True
                            break
                        kept.append(frame)
                    else:
                        if discard_buf is None:
                            discard_buf = np.empty((out_h, out_w, 3), dtype=np.uint8)
                        nread = _read_exact_into(p.stdout, discard_buf)
                        if nread < frame_bytes:
                            eof = True
                            break
                    got += 1
                    src_idx += 1
                if kept:
                    yield kept

            # Only wait for clean exit when NOT aborted; on abort, kill first in `finally` to avoid pipe deadlock.
            if not self._stopped and (self._end is None or self._ffmpeg_select):
                rc = p.wait()
                err.seek(0)
                why = err.read().decode(errors="replace")[-2000:]
                if not got:
                    raise FFmpegError(f"no frames could be read from {self.video.name} ({rc}): {why}")
                if self._expected > 0:
                    if self._ffmpeg_select:
                        expected_got = len(range(0, self._expected, self.stride))
                        lost_src = (expected_got - got) * self.stride
                    else:
                        lost_src = self._expected - got
                    if (rc or why) and lost_src > 0 and not (
                        lost_src <= 2 and _lost_at_end(self.video, lost_src, self._src_fps)
                    ):
                        got_src = got * self.stride if self._ffmpeg_select else got
                        raise SourceTruncated(got_src, self._expected, self._src_fps)
        finally:
            if p.poll() is None:
                p.kill()
            if p.stdout is not None:
                try:
                    p.stdout.close()
                except OSError:
                    pass
            p.wait()
            err.close()

    def iter_batches(self):
        try:
            for out in self._raw_kept_batches():
                with self._cv:
                    while self._head - self._low > self.max_window and not self._stopped:
                        self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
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
    threads = _cpu_threads()
    if hevc:
        # libx265 ignores FFmpeg's -threads and over-subscribes 44-96 vCPU TPU VMs unless pools=N is set
        lib = [
            "-c:v", "libx265", "-preset", preset,
            "-x265-params", f"pools={threads}:log-level=error",
        ]
    else:
        lib = ["-c:v", "libx264", "-preset", preset, "-threads", str(threads)]
    if max_bitrate:
        peak = str(int(max_bitrate * VBR_PEAK))
        return [*lib, "-b:v", str(int(max_bitrate)), "-maxrate", peak, "-bufsize", peak]
    return [*lib, "-crf", str(qp + 5 if hevc else qp)]


class TpuVideoWriter:
    """Zero-PyTorch async CPU-FFmpeg encoder piping H.264/HEVC elementary stream into ``LiveMuxer``.

    Features for TPU VMs (no NVENC):
    - Automatic odd-dimension even padding (``EVEN + FROM_BGR``) so libx264/libx265 never crashes
    - Explicit ``libx264``/``libx265`` thread pool & ``-filter_threads`` control + enlarged pipe buffer
    - Bounded background writer thread (default 32 frames) so CPU software encoder spikes never stall TPU
    - Deadlock-free error reporting and abort cleanup
    """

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
        queue_size: int = 32,
    ) -> None:
        enc = encoder_args(codec, qp, max_bitrate, preset=preset)
        vf = (EVEN + FROM_BGR) if (width % 2 or height % 2) else FROM_BGR
        cmd = [
            ffmpeg, "-nostdin", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}",
            "-i", "-",
            "-filter_threads", str(_filter_threads()),
            "-vf", vf,
            *enc,
            "-bf", "0", *(["-g", str(idr_period)] if idr_period else []),
            "-f", codec, "-",
        ]
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stream, stderr=self._err)
        _enlarge_pipe(self._p.stdin)
        self.n = 0
        self._aborted = False
        self._write_err: BaseException | None = None
        self._q: queue.Queue[np.ndarray | None] | None = queue.Queue(maxsize=queue_size) if queue_size > 0 else None
        self._thread: threading.Thread | None = None
        if self._q is not None:
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()

    def _writer_loop(self) -> None:
        assert self._q is not None and self._p.stdin is not None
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

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._write_err is not None:
            raise self._write_err
        arr = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        if self._q is None:
            assert self._p.stdin is not None
            try:
                self._p.stdin.write(arr.data)
            except OSError:
                raise FFmpegError(self._errors()) from None
            self.n += 1
            return

        while not self._aborted:
            if self._write_err is not None:
                raise self._write_err
            try:
                self._q.put(arr, timeout=0.5)
                self.n += 1
                return
            except queue.Full:
                continue
        raise FFmpegError("ffmpeg encoder aborted")

    def close(self) -> None:
        try:
            if self._q is not None and self._thread is not None:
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

    def _errors(self) -> str:
        # Close stdin before wait() so ffmpeg never deadlocks waiting for EOF on error
        if self._p.stdin is not None and not self._p.stdin.closed:
            try:
                self._p.stdin.close()
            except OSError:
                pass
        rc = self._p.wait()
        if self._err.closed:
            return f"ffmpeg encoder ended ({rc})"
        self._err.seek(0)
        return f"ffmpeg encoder ended ({rc}): " + self._err.read().decode(errors="replace")[-2000:]

    def abort(self) -> None:
        self._aborted = True
        if self._q is not None:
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
            if self._thread is not None:
                self._thread.join(timeout=5.0)
            self._p.wait()
        finally:
            if not self._err.closed:
                self._err.close()


def concat_video_parts(
    part_paths: list[Path],
    src: Path,
    dst: Path,
    *,
    ffmpeg: str = "ffmpeg",
    subtitles: Path | None = None,
    comment: str | None = None,
) -> None:
    """Losslessly concatenate multi-chip TPU video shards and re-mux original audio + subtitles."""
    with tempfile.TemporaryDirectory(prefix="kukkiri_concat_") as td:
        lst = Path(td) / "parts.txt"
        lines = [f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in part_paths]
        lst.write_text("\n".join(lines) + "\n", encoding="utf-8")

        is_mp4 = dst.suffix.lower() in (".mp4", ".mov")
        audio_codecs = _audio_codecs(src)
        if not audio_codecs or not is_mp4 or all(c in MP4_AUDIO for c in audio_codecs):
            audio_args = ["-c:a", "copy"]
        else:
            audio_args = ["-c:a", "aac", "-b:a", "192k"]

        sub_inputs: list[str] = []
        sub_opts: list[str] = []
        if subtitles is not None:
            same_src = subtitles.resolve() == src.resolve()
            sub_opts, _ = subtitle_options(subtitle_codecs(subtitles), dst, 1 if same_src else 2)
            if sub_opts and not same_src:
                sub_inputs = ["-i", str(subtitles)]

        comment_args = ["-metadata", f"comment={comment}"] if comment else []
        mp4_flags = ["-movflags", "+faststart"] if is_mp4 else []

        def _run_mux(a_args: list[str], s_in: list[str], s_opt: list[str]) -> subprocess.CompletedProcess[str]:
            cmd = [
                ffmpeg, "-y", "-nostdin", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-i", str(src),
                *s_in,
                "-map", "0:v:0", "-map", "1:a?",
                "-c:v", "copy",
                *a_args,
                *s_opt,
                *comment_args,
                *mp4_flags,
                str(dst),
            ]
            return subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")

        proc = _run_mux(audio_args, sub_inputs, sub_opts)
        if proc.returncode != 0 and sub_opts:
            logger.warning("TPU concat: could not keep subtitles (%s); retrying without subtitles", proc.stderr.strip()[-300:])
            sub_inputs, sub_opts = [], []
            proc = _run_mux(audio_args, [], [])
        if proc.returncode != 0 and audio_args == ["-c:a", "copy"] and audio_codecs:
            logger.warning("TPU concat: audio stream-copy failed (%s); retrying with AAC re-encode", proc.stderr.strip()[-300:])
            proc = _run_mux(["-c:a", "aac", "-b:a", "192k"], sub_inputs, sub_opts)
        if proc.returncode != 0:
            raise FFmpegError(f"failed to concatenate TPU shards: {proc.stderr[-1500:]}")


__all__ = [
    "LiveMuxer",
    "TpuFrameStore",
    "TpuVideoWriter",
    "concat_video_parts",
    "cut_section_sw",
    "ensure_muxable_audio",
    "fit_codec",
    "fragment_idr_period",
    "output_size",
    "prepare_section",
    "probe_ffmpeg_capabilities",
    "repair_source_sw",
    "stream_rate",
    "subtitle_source",
]
