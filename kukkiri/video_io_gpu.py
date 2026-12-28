from __future__ import annotations

import json
import logging
import queue
import subprocess
import threading
import time
from pathlib import Path

import torch

from kukkiri.errors import FFmpegError
from kukkiri.tools import tool
from kukkiri.video_io import VBR_PEAK

logger = logging.getLogger(__name__)

_NVC_LOCK = (
    threading.Lock()
)


GPU_READABLE_CONTAINERS = {"mp4", "mov"}
GPU_READABLE_PIX_FMTS = {"h264": {"yuv420p", "yuvj420p"}, "hevc": {"yuv420p", "yuvj420p", "yuv420p10le"}}
MUXABLE_AUDIO = {"aac", "mp3", "ac3", "eac3"}
NVENC_H264 = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "constqp", "-qp", "16"]
X264_H264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14"]
NVENC_HEVC = ["-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "constqp", "-qp", "18", "-tag:v", "hvc1"]
X265_HEVC = ["-c:v", "libx265", "-preset", "veryfast", "-crf", "17", "-tag:v", "hvc1"]


def _run_reencode(cmd: list[str], vcodec_at: int) -> subprocess.CompletedProcess:
    from kukkiri.video_io import ENCODE_MAX_SIDE, probe

    try:
        info = probe(Path(cmd[cmd.index("-i") + 1]))
        big = max(int(info.get("width") or 0), int(info.get("height") or 0)) > ENCODE_MAX_SIDE
    except Exception:
        big = False
    gpu, cpu = (NVENC_HEVC, X265_HEVC) if big else (NVENC_H264, X264_H264)
    from kukkiri import device

    run = None
    if device.nv_video():
        run = subprocess.run(cmd[:vcodec_at] + gpu + cmd[vcodec_at:], capture_output=True, text=True)
        if run.returncode != 0:
            logger.warning(f"NVENC re-encode failed ({run.returncode}), retrying on the CPU: {run.stderr[-300:]}")
    if run is None or run.returncode != 0:
        run = subprocess.run(cmd[:vcodec_at] + cpu + cmd[vcodec_at:], capture_output=True, text=True)
    return run


def repair_source(video: Path, out_dir: Path, ffmpeg: str = "ffmpeg") -> Path:
    out = Path(out_dir) / "source_repaired.mp4"
    streams = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
         str(video)],
        capture_output=True, text=True,
    )
    audio_ok = streams.returncode == 0 and all(a in MUXABLE_AUDIO for a in streams.stdout.split())
    cmd = [ffmpeg, "-v", "error", "-y", "-i", str(video), "-map", "0:v:0", "-map", "0:a?"]
    at = len(cmd)
    from kukkiri.video_io import frame_rate_mode

    cmd += ["-pix_fmt", "yuv420p", *frame_rate_mode(ffmpeg, "cfr")]
    cmd += ["-c:a", "copy"] if audio_ok else ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", str(out)]
    t = time.time()
    run = _run_reencode(cmd, at)
    if run.returncode != 0 or not out.exists():
        raise FFmpegError(f"could not repair {Path(video).name} ({run.returncode}): {run.stderr[-500:]}")
    logger.info(f"{Path(video).name}: repaired copy in {time.time() - t:.0f} s")
    return out


def _field_coded(video: Path) -> bool:
    try:
        run = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+2", "-count_packets",
             "-count_frames", "-show_entries", "stream=nb_read_packets,nb_read_frames", "-of", "json", str(video)],
            capture_output=True, text=True, timeout=30,
        )
        st = json.loads(run.stdout)["streams"][0]
        return int(st["nb_read_packets"]) > 1.5 * int(st["nb_read_frames"])
    except (subprocess.TimeoutExpired, ValueError, KeyError, IndexError, TypeError) as e:
        logger.warning(f"{Path(video).name}: field-coding probe failed, assuming frame-coded: {e!r}")
        return False


LEAD_PACKETS = 300


def _unshown_lead(video: Path) -> int:
    try:
        run = subprocess.run(
            [tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+#{LEAD_PACKETS}",
             "-show_entries", "packet=flags", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 0
    return sum("D" in line for line in run.stdout.split())


def gpu_readable_source(video: Path, out_dir: Path, ffmpeg: str = "ffmpeg", only_check: bool = False) -> Path | None:
    streams = subprocess.run(
        [tool("ffprobe"), "-v", "error", "-show_entries", "format=format_name:stream=codec_type,codec_name,pix_fmt", "-of",
         "json", str(video)],
        capture_output=True, text=True,
    )
    if streams.returncode != 0:
        raise FFmpegError(f"ffprobe could not read {Path(video).name} ({streams.returncode}): {streams.stderr[-500:]}")
    j = json.loads(streams.stdout)
    codecs = {}
    for st in j.get("streams", []):
        codecs.setdefault(st.get("codec_type"), st.get("codec_name"))
    container_ok = bool(GPU_READABLE_CONTAINERS & set(j.get("format", {}).get("format_name", "").split(",")))
    pix_fmt = next((st.get("pix_fmt") for st in j.get("streams", []) if st.get("codec_type") == "video"), None)
    video_ok = pix_fmt in GPU_READABLE_PIX_FMTS.get(codecs.get("video"), ())
    field = codecs.get("video") == "h264" and _field_coded(video)
    video_ok = video_ok and not field
    audio = [st.get("codec_name") for st in j.get("streams", []) if st.get("codec_type") == "audio"]
    audio_ok = all(a in MUXABLE_AUDIO for a in audio)
    from kukkiri import device

    if audio_ok and not field and device.rocm():
        return Path(video)
    if container_ok and video_ok and audio_ok:
        lead = _unshown_lead(video) if "mov" in j.get("format", {}).get("format_name", "") else 0
        if lead <= 1:
            return Path(video)
        if only_check:
            return None
        logger.warning(f"{Path(video).name}: starts with {lead}{'+' if lead >= LEAD_PACKETS else ''} frames it does not show "
                       "(a cut made without re-encoding): converting first")
        video_ok = False
    if only_check:
        return None
    out = Path(out_dir) / "source_readable.mp4"
    from kukkiri.video_io import frame_rate_mode

    vcodec = ["-c:v", "copy"] if video_ok else ["-pix_fmt", "yuv420p", *frame_rate_mode(ffmpeg, "cfr")]
    acodec = ["-c:a", "copy"] if audio_ok else ["-c:a", "aac", "-b:a", "192k"]
    cmd = [ffmpeg, "-v", "error", "-y", "-i", str(video), "-map", "0:v:0", "-map", "0:a?"]
    at = len(cmd)
    cmd += [*vcodec, *acodec, "-movflags", "+faststart", str(out)]
    t = time.time()
    run = subprocess.run(cmd, capture_output=True, text=True) if video_ok else _run_reencode(cmd, at)
    if run.returncode != 0:
        raise FFmpegError(f"could not make {Path(video).name} readable ({run.returncode}): {run.stderr[-500:]}")
    logger.info(
        f"{Path(video).name} ({j.get('format', {}).get('format_name')}, {codecs.get('video')} {pix_fmt}"
        f"/{codecs.get('audio')})"
        f" -> {'remux' if video_ok else 're-encode'} in {time.time() - t:.1f} s"
    )
    return out


class _CAI:
    def __init__(self, d: dict):
        self.__cuda_array_interface__ = d


def _frame_to_tensor(fr, device: str) -> torch.Tensor:
    view = fr.cuda()[0]
    t = torch.as_tensor(_CAI(view.__cuda_array_interface__), device=device)
    return t.flip(-1).contiguous()


def _decoded_hw(video: Path, meta, gpu_id: int = 0) -> tuple[int, int]:
    import PyNvVideoCodec as nvc
    from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

    hw = (int(meta.height), int(meta.width))
    try:
        with _NVC_LOCK:
            dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
            frames = dec.get_batch_frames(1)
            got = tuple(int(x) for x in frames[0].cuda()[0].__cuda_array_interface__["shape"][:2]) if frames else hw
            del frames, dec
        if got != hw:
            logger.warning(
                f"{Path(video).name}: NVDEC metadata says {hw[1]}x{hw[0]}, frames decode at {got[1]}x{got[0]}"
            )
        return got
    except Exception as e:
        logger.warning(f"{Path(video).name}: trial decode failed, using NVDEC's {hw[1]}x{hw[0]}: {e!r}")
        return hw


def _decode(store, n: int, keep=None) -> tuple[list[torch.Tensor], int]:
    out, got = [], 0
    while got < n:
        with _NVC_LOCK:
            fr = store.dec.get_batch_frames(1)
        if not fr:
            break
        if keep is None or keep(got):
            out += GpuFrameStore._convert(store, fr)
            torch.cuda.current_stream().synchronize()
        got += 1
    return out, got


class GpuFrameStore:

    def __init__(
        self,
        video: Path,
        device: str = "cuda",
        gpu_id: int = 0,
        batch: int = 32,
        scale_to: tuple[int, int] | None = None,
    ):
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

        self.dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
        meta = self.dec.get_stream_metadata()
        self.n = int(meta.num_frames)
        self.hw = _decoded_hw(video, meta, gpu_id)
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        self.fps = float(meta.average_fps)
        self.device, self.batch = device, batch
        self._buf: dict = {}
        self._next = 0
        self._lock = threading.Lock()
        self.decoded = 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> torch.Tensor:
        with self._lock:
            while i >= self._next:
                frames, _ = _decode(self, self.batch)
                if not frames:
                    self.n = self._next
                    raise IndexError(i)
                for t in frames:
                    self._buf[self._next] = t
                    self._next += 1
                torch.cuda.current_stream().synchronize()
                self.decoded = self._next
            return self._buf[i]

    def release(self, i: int) -> None:
        with self._lock:
            self._buf.pop(i, None)

    def iter_batches(self):
        while True:
            batch, _ = _decode(self, self.batch)
            if not batch:
                return
            torch.cuda.current_stream().synchronize()
            yield batch

    def _convert(self, frames) -> list[torch.Tensor]:
        if self.scale_to is None:
            out = [_frame_to_tensor(fr, self.device) for fr in frames]
            if out and tuple(out[0].shape[:2]) != tuple(self.hw):
                raise RuntimeError(f"decoded frames are {tuple(out[0].shape[:2])}, expected {tuple(self.hw)}")
            return out
        out = []
        for fr in frames:
            x = _frame_to_tensor(fr, self.device)[None].permute(0, 3, 1, 2).half()
            x = torch.nn.functional.interpolate(x, size=self.scale_to, mode="area")
            out.append(x.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous())
        return out


class SharedFrameStore:

    def __init__(
        self,
        video: Path,
        device: str = "cuda",
        gpu_id: int = 0,
        batch: int = 32,
        scale_to: tuple[int, int] | None = None,
        budget_bytes: int = 6 << 30,
        min_window: int = 256,
        stride: int = 1,
        start: int = 0,
        end: int | None = None,
    ):
        import PyNvVideoCodec as nvc
        from PyNvVideoCodec.decoders.SimpleDecoder import SimpleDecoder

        self.dec = SimpleDecoder(str(video), gpu_id, 0, 0, True, 0, 0, 0, 4, nvc.OutputColorType.RGB)
        meta = self.dec.get_stream_metadata()
        self.stride = stride
        total = int(meta.num_frames)
        self._end = end
        if start:
            with _NVC_LOCK:
                self.dec.seek_to_index(start)
        self._src = start
        self.n = len(range(-(-start // stride) * stride, total if end is None else end, stride))
        self.hw = _decoded_hw(video, meta, gpu_id)
        self.fps = float(meta.average_fps) / stride
        self.device, self.batch = device, batch
        self.scale_to = None if scale_to is None or tuple(scale_to) == self.hw else tuple(scale_to)
        if self.scale_to is not None:
            self.hw = self.scale_to
        self.max_window = max(min_window, int(budget_bytes // (self.hw[0] * self.hw[1] * 3)))
        self._buf: dict = {}
        self._cv = threading.Condition()
        self._head = 0
        self._low = 0
        self._done = False
        self._stopped = False
        self.decoded = 0

    def __len__(self) -> int:
        return self.n

    def iter_batches(self):
        try:
            while True:
                with self._cv:
                    while self._head - self._low > self.max_window and not self._stopped:
                        self._cv.wait(timeout=0.5)
                if self._stopped:
                    return
                want = self.batch if self._end is None else min(self.batch, self._end - self._src)
                if want <= 0:
                    return
                first = self._src
                batch, got = _decode(self, want, keep=lambda k: (first + k) % self.stride == 0)
                if not got:
                    return
                self._src += got
                if not batch:
                    continue
                torch.cuda.current_stream().synchronize()
                with self._cv:
                    for t in batch:
                        if self._head >= self._low:
                            self._buf[self._head] = t
                        self._head += 1
                    self.decoded = self._head
                    self._cv.notify_all()
                yield batch
        finally:
            with self._cv:
                self._done = True
                self.n = self._head
                self._cv.notify_all()

    def __getitem__(self, i: int) -> torch.Tensor:
        with self._cv:
            while i >= self._head and not self._done:
                self._cv.wait(timeout=0.5)
            if i >= self._head:
                raise IndexError(i)
            return self._buf[i]

    def release(self, i: int) -> None:
        with self._cv:
            self._buf.pop(i, None)
            self._low = max(self._low, i + 1)
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()


class GpuVideoWriter:

    def __init__(
        self,
        out: Path,
        width: int,
        height: int,
        fps: float,
        qp: int = 14,
        preset: str = "P4",
        ffmpeg: str = "ffmpeg",
        max_bitrate: int | None = None,
        multipass: bool = False,
        stream=None,
        idr_period: int | None = None,
        codec: str = "h264",
    ):
        import PyNvVideoCodec as nvc

        self.out, self.fps, self.ffmpeg = Path(out), fps, ffmpeg
        self.raw = self.out.with_suffix(f".{codec}")
        self._stream = stream
        if max_bitrate:
            avg = int(max_bitrate)
            rc = dict(rc="vbr", bitrate=avg, maxbitrate=int(avg * VBR_PEAK), vbvbufsize=int(avg * VBR_PEAK))
            if multipass:
                rc["multipass"] = "fullres"
        else:
            rc = dict(rc="constqp", constqp=qp)
        refs = {"numrefl0": 1} if torch.cuda.get_device_capability() < (8, 9) else {}
        self.enc = nvc.CreateEncoder(
            width,
            height,
            "ABGR",
            False,
            codec=codec,
            preset=preset,
            tuning_info="high_quality",
            fps=fps,
            bf=0,
            **({"idrperiod": int(idr_period)} if idr_period else {}),
            **refs,
            **rc,
        )
        self._f = stream if stream is not None else open(self.raw, "wb")
        self._alpha = torch.full((height, width, 1), 255, dtype=torch.uint8, device="cuda")
        self._nbuf = 8
        self._bufs = [torch.empty((height, width, 4), dtype=torch.uint8, device="cuda") for _ in range(self._nbuf)]
        self._q: queue.Queue = queue.Queue(maxsize=self._nbuf - 3)
        self._err: list = []
        self.n = 0
        self._th = threading.Thread(target=self._encode_loop, daemon=True)
        self._th.start()

    def _encode_loop(self) -> None:
        try:
            stream = torch.cuda.Stream()
            n = 0
            while True:
                item = self._q.get()
                if item is None:
                    return
                frame, ev = item
                x = self._bufs[n % self._nbuf]
                with torch.cuda.stream(stream):
                    stream.wait_event(ev)
                    frame.record_stream(stream)
                    x[..., :3] = frame.flip(-1)
                    x[..., 3] = self._alpha[..., 0]
                stream.synchronize()
                n += 1
                with _NVC_LOCK:
                    pkts = self.enc.Encode(x)
                for p in pkts:
                    self._f.write(p["data"])
        except BaseException as e:
            self._err.append(e)

    def write(self, frame_bgr: torch.Tensor) -> None:
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._put((frame_bgr, ev))
        self.n += 1

    def _put(self, item) -> None:
        while True:
            if self._err:
                raise RuntimeError(f"encoder thread died: {self._err[0]!r}")
            try:
                self._q.put(item, timeout=1)
                return
            except queue.Full:
                continue

    def abort(self) -> None:
        try:
            self._q.put(None, timeout=5)
        except queue.Full:
            return
        self._th.join(timeout=10)

    def close(self) -> Path:
        self._put(None)
        self._th.join()
        if self._err:
            raise RuntimeError(f"encoder thread died: {self._err[0]!r}")
        with _NVC_LOCK:
            pkts = self.enc.EndEncode()
        for p in pkts:
            self._f.write(p["data"])
        if self._stream is not None:
            self._f.flush()
            return self.out
        self._f.close()
        from kukkiri.mux import exact_frame_times

        rate, stamp = exact_frame_times(self.fps)
        proc = subprocess.run(
            [
                self.ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-r",
                rate,
                "-i",
                str(self.raw),
                "-c",
                "copy",
                *stamp,
                str(self.out),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        self.raw.unlink(missing_ok=True)
        return self.out
