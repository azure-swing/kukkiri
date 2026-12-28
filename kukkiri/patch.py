from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from kukkiri.errors import Explained, FFmpegError
from kukkiri.tools import tool

FORMAT, VERSION = "kukkiri-patch", 1
WRITER = 2
PATCH_TAG = "KUKKIRI_PATCH"
SUFFIX = ".patch.mkv"
PATCH_CRF, PATCH_CRF_SMALL, SMALL_SIDE = 24, 18, 720
QUALITY_ENV = "KUKKIRI_PATCH_QUALITY"


def patch_crf(width: int, height: int) -> int:
    default = PATCH_CRF_SMALL if min(width, height) < SMALL_SIDE else PATCH_CRF
    try:
        crf = int(os.environ.get(QUALITY_ENV, ""))
    except ValueError:
        return default
    return crf if 0 <= crf <= 51 else default
MASK_CRF = 32
MASK_SCALE = 2
PRESET = "veryfast"
HASH_BYTES = 8 << 20
HASH_SAMPLES, HASH_SAMPLE_BYTES = 16, 1 << 20
ALPHA_MIN = 1 / 255
GPU_READER, FFMPEG_READER = "gpu", "ffmpeg"
TAG_MAX, FRAMES_MAX = 1 << 25, 10**8


class PatchMismatch(Explained):
    pass


def patch_path(dst: Path) -> Path:
    return Path(dst).with_name(Path(dst).stem + SUFFIX)


def applied_path(patch: Path) -> Path:
    return Path(patch).with_name(Path(patch).name.removesuffix(SUFFIX) + ".mp4")


def identity(video: Path) -> dict:
    from kukkiri.video_io import probe

    video = Path(video)
    size = video.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(video, "rb") as f:
        h.update(f.read(HASH_BYTES))
        if size > HASH_BYTES:
            f.seek(max(HASH_BYTES, size - HASH_BYTES))
            h.update(f.read(HASH_BYTES))
        for k in range(HASH_SAMPLES):
            f.seek(max(0, size - HASH_SAMPLE_BYTES) * k // (HASH_SAMPLES - 1))
            h.update(f.read(HASH_SAMPLE_BYTES))
    info = probe(video)
    return {"size": size, "sha256": h.hexdigest(), "frames": info["nb_frames"], "duration": round(info["video_duration"], 3),
            "width": info["width"], "height": info["height"], "fps": round(info["fps"], 6)}


def size_problem(width: int, height: int) -> str | None:
    if width % 2 or height % 2:
        return f"it has an odd width or height ({width}x{height})"
    return None


def starts_unshown(video: Path) -> bool:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
                           "-show_entries", "packet=flags", "-of", "csv=p=0", str(video)],
                          capture_output=True, encoding="utf-8", errors="replace")
    return "D" in proc.stdout.strip().split("\n")[0]


def pack_repeats(repeats: list[int] | None) -> list[list[int]] | None:
    if not repeats:
        return None
    runs: list[list[int]] = []
    for r in repeats:
        if runs and runs[-1][1] == r:
            runs[-1][0] += 1
        else:
            runs.append([1, int(r)])
    return runs


def unpack_repeats(runs: list[list[int]] | None) -> list[int] | None:
    return [r for n, r in runs for _ in range(n)] if runs else None


def frame_plan(n_out: int, stride: int = 1, repeats: list[int] | None = None) -> list[tuple[int, int]]:
    plan, done, i = [], 0, 0
    while done < n_out:
        times = repeats[i] if repeats and i < len(repeats) else 1
        times = min(times, n_out - done)
        plan.append((i * stride, times))
        done += times
        i += 1
    return plan


def fits(frames: int, stride: int, total: int) -> bool:
    last = (frames - 1) * stride
    return last <= total <= last + 1 + stride


def _ffmetadata(tags: dict[str, str]) -> str:
    def esc(s: str) -> str:
        for c in "\\=;#\n":
            s = s.replace(c, "\\" + c)
        return s

    return ";FFMETADATA1\n" + "".join(f"{k}={esc(v)}\n" for k, v in tags.items())


NVDEC_MATRIX = {"smpte170m": "bt601", "bt470bg": "bt601", "fcc": "fcc", "smpte240m": "smpte240m", "bt2020nc": "bt2020",
                "bt2020c": "bt2020"}


def colour_tags(video: Path) -> list[str]:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=color_space,color_primaries,color_transfer", "-of", "json", str(video)],
                          capture_output=True, encoding="utf-8", errors="replace")
    try:
        st = json.loads(proc.stdout)["streams"][0]
    except (ValueError, LookupError, TypeError):
        return []
    out = []
    for key, opt in (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc")):
        v = str(st.get(key) or "")
        if re.fullmatch(r"[a-z0-9-]+", v) and v not in ("unknown", "reserved"):
            out += [opt, v]
    return out


def nvdec_matrix(video: Path) -> str:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=color_space,width,height", "-of", "json", str(video)],
                          capture_output=True, encoding="utf-8", errors="replace")
    try:
        st = json.loads(proc.stdout)["streams"][0]
        tag, w, h = st.get("color_space", "unknown"), int(st["width"]), int(st["height"])
    except (ValueError, LookupError, TypeError):
        import logging

        logging.getLogger(__name__).warning(f"{Path(video).name}: colour matrix unknown, the patch assumes BT.601")
        return "bt601"
    if tag in NVDEC_MATRIX:
        return NVDEC_MATRIX[tag]
    if tag in ("unknown", "", "reserved", "unspecified"):
        return "bt601" if w <= 720 and h <= 576 else "bt709"
    return "bt709"


EDGE_PAD = 8


def _edge_padded(color, valid, rects=None):
    import torch
    import torch.nn.functional as F

    h, w = valid.shape[1:]
    if not rects:
        rows, cols = valid[0].any(1), valid[0].any(0)
        if not bool(rows.any()):
            return color
        ys, xs = torch.nonzero(rows)[:, 0], torch.nonzero(cols)[:, 0]
        rects = [(int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)]
    out = color.clone()
    for x0, y0, x1, y1 in rects:
        y0, y1, x0, x1 = max(y0 - EDGE_PAD, 0), min(y1 + EDGE_PAD, h), max(x0 - EDGE_PAD, 0), min(x1 + EDGE_PAD, w)
        c, m = out[:, y0:y1, x0:x1], valid[:, y0:y1, x0:x1].to(color.dtype)
        for _ in range(EDGE_PAD):
            num, den = F.avg_pool2d((c * m)[None], 3, 1, 1)[0], F.avg_pool2d(m[None], 3, 1, 1)[0]
            grow = (den > 0) & (m == 0)
            c = torch.where(grow, num / den.clamp_min(1e-6), c)
            m = torch.maximum(m, grow.to(m.dtype))
        out[:, y0:y1, x0:x1] = c
    return out


class PatchWriter:

    def __init__(self, path: Path, width: int, height: int, fps: float, meta: dict, ffmpeg: str = "ffmpeg",
                 matrix: str = "bt601"):
        from kukkiri.video_io import from_bgr

        self.path, self.hw, self.meta, self.ffmpeg = Path(path), (height, width), meta, ffmpeg
        self._part = self.path.with_name(self.path.name + ".part")
        self._coded = self.path.with_name(self.path.name + ".coded.part")
        small = f"{-(-width // MASK_SCALE)}:{-(-height // MASK_SCALE)}"
        graph = (f"[0:v]split[c][a];[c]{from_bgr(matrix)}[v];"
                 f"[a]alphaextract,scale={small}:flags=area,format=gray[m]")
        x264 = ["libx264", "-preset", PRESET, "-bf", "0"]
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{width}x{height}", "-r",
               f"{fps:.6f}", "-i", "-", "-filter_complex", graph, "-map", "[v]", "-map", "[m]",
               "-c:v:0", *x264, "-crf:v:0", str(patch_crf(width, height)), "-pix_fmt:v:0", "yuv420p",
               "-c:v:1", *x264, "-crf:v:1", str(MASK_CRF), "-pix_fmt:v:1", "gray", "-color_range:v:1", "pc",
               "-f", "matroska", str(self._coded)]
        self._err = tempfile.TemporaryFile()
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._err)
        self._empty = bytes(height * width * 4)
        self.n = self.frames = 0

    def write(self, layer: dict, times: int = 1) -> None:
        self.frames += 1
        if times <= 0:
            return
        data = self._empty
        if layer:
            import torch

            a = layer["alpha"]
            valid = a >= ALPHA_MIN
            color = _edge_padded(torch.where(valid, layer["color"] / a.clamp_min(ALPHA_MIN), 0.0), valid, layer.get("rects"))
            bgra = torch.cat([color, a * 255.0 * valid]).round().clamp(0, 255)
            bgra = bgra.to(torch.uint8).permute(1, 2, 0).contiguous()
            data = bgra.cpu().numpy().data
        try:
            for _ in range(times):
                self._p.stdin.write(data)
        except OSError:
            raise FFmpegError(self._errors()) from None
        self.n += times

    def close(self) -> None:
        try:
            self._p.stdin.close()
        except OSError:
            pass
        meta = self._coded.with_name(self.path.name + ".txt.part")
        try:
            if self._p.wait() != 0:
                raise FFmpegError(self._errors())
            tag = json.dumps({"format": FORMAT, "version": VERSION, **self.meta, "writer": WRITER, "frames": self.frames},
                             separators=(",", ":"))
            meta.write_text(_ffmetadata({PATCH_TAG: tag}), encoding="utf-8")
            r = subprocess.run([self.ffmpeg, "-y", "-loglevel", "error", "-nostdin", "-i", str(self._coded), "-f", "ffmetadata",
                                "-i", str(meta), "-map", "0", "-c", "copy", "-map_metadata", "1", "-f", "matroska",
                                str(self._part)], capture_output=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                raise FFmpegError(f"the patch could not be finished ({r.returncode}): {r.stderr[-1000:]}")
            self._part.replace(self.path)
        finally:
            for p in (self._coded, meta, self._part):
                p.unlink(missing_ok=True)

    def _errors(self) -> str:
        rc = self._p.wait()
        self._err.seek(0)
        return f"the patch's encoder ended ({rc}): " + self._err.read().decode(errors="replace")[-2000:]

    def abort(self) -> None:
        self._p.kill()
        self._p.wait()
        for p in (self._part, self._coded):
            p.unlink(missing_ok=True)


def read_patch(patch: Path) -> tuple[dict, int]:
    proc = subprocess.run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                           "format_tags:stream=nb_read_packets", "-of", "json", str(patch)],
                          capture_output=True, encoding="utf-8", errors="replace")
    try:
        j = json.loads(proc.stdout)
        tags = {k.upper(): v for k, v in j["format"].get("tags", {}).items()}
        if len(tags[PATCH_TAG]) > TAG_MAX:
            raise ValueError(TAG_MAX)
        meta = json.loads(tags[PATCH_TAG])
        if meta["format"] != FORMAT:
            raise KeyError(FORMAT)
        n = int(j["streams"][0]["nb_read_packets"])
        version = int(meta["version"])
        int(meta.get("writer", 1))
        float(meta["fps"]), int(meta["frames"]), int(meta["source"]["size"]), str(meta["source"]["sha256"])
        if version <= VERSION:
            runs = [(int(k), int(r)) for k, r in meta.get("repeats") or []]
            if min((min(run) for run in runs), default=0) < 0 or sum(k for k, _ in runs) > FRAMES_MAX:
                raise ValueError(FRAMES_MAX)
            if not 0 < int(meta.get("stride", 1)) <= FRAMES_MAX:
                raise ValueError(FRAMES_MAX)
    except (ValueError, LookupError, TypeError):
        raise PatchMismatch(f"{Path(patch).name} is not a kukkiri patch file") from None
    if version > VERSION:
        raise PatchMismatch(f"{Path(patch).name} was made by a newer kukkiri (patch format {meta['version']}): update "
                            "kukkiri to apply it")
    return meta, n


def check_source(original: Path, meta: dict) -> None:
    want, have = meta["source"], identity(original)
    if (have["size"], have["sha256"]) == (want["size"], want["sha256"]):
        return
    differs = [f"{k} {have[k]} (the patch's video: {want.get(k)})" for k in ("width", "height", "frames", "duration", "fps", "size")
               if have[k] != want.get(k, have[k])]
    raise PatchMismatch(f"{Path(original).name} is not the video this patch was made from: "
                        + (", ".join(differs) if differs else "same size and length, different content")
                        + ". A patch only applies to the exact file that was restored")


APPLY_QP = 16


def apply(original: Path, patch: Path, dst: Path, ffmpeg: str = "ffmpeg", subtitles: Path | None = None,
          progress=None) -> int:
    from kukkiri.mux import LiveMuxer, output_comment
    from kukkiri.video_io import encoder_args, frame_rate_mode, probe

    original, patch, dst = Path(original), Path(patch), Path(dst)
    meta, n_out = read_patch(patch)
    check_source(original, meta)
    info = probe(original)
    w, h, fps = info["width"], info["height"], float(meta["fps"])
    stride = int(meta.get("stride", 1))
    plan = frame_plan(n_out, stride, unpack_repeats(meta.get("repeats")))
    count = (f"{original.name} does not have the frames the patch was made from: " + "{} where the restore read {}. "
             "The patch cannot be applied to it")
    dst.parent.mkdir(parents=True, exist_ok=True)
    mux = LiveMuxer(original, dst, fps, n_out / fps, ffmpeg=ffmpeg, sar=info.get("sar"), size=(w, h),
                    rotation=info.get("rotation", 0), subtitles=subtitles, comment=output_comment(meta))
    r = Fraction(fps).limit_denominator(1001)
    stamp = f"settb={r.denominator}/{r.numerator},setpts=N"
    trim = "erosion," if int(meta.get("writer", 1)) < 2 else ""
    graph = (f"[0:v]{stamp}[o];[1:v:0]{stamp}[c];[1:v:1]{trim}scale={w}:{h}:flags=bilinear,format=gray,{stamp}[m];"
             "[c][m]alphamerge[p];[o][p]overlay=format=yuv420:eof_action=pass:repeatlast=0[v]")
    rate = int(info.get("bit_rate") or 0)
    lay = [ffmpeg, "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", f"{fps:.6f}",
           "-i", "-", "-i", str(patch), "-filter_complex", graph, "-map", "[v]", "-pix_fmt", "yuv420p",
           *frame_rate_mode(ffmpeg, "passthrough"), *encoder_args("h264", APPLY_QP, rate or None), *colour_tags(original),
           "-bf", "0", "-f", "h264", "-"]
    read = [ffmpeg, "-loglevel", "error", "-noautorotate", "-i", str(original), "-map", "0:v:0",
            *frame_rate_mode(ffmpeg, "passthrough"), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    errs = [tempfile.TemporaryFile(), tempfile.TemporaryFile()]
    procs = []
    try:
        procs.append(subprocess.Popen(lay, stdin=subprocess.PIPE, stdout=mux.stdin, stderr=errs[0]))
        procs.append(subprocess.Popen(read, stdout=subprocess.PIPE, stderr=errs[1], bufsize=0))
        size, done, at, frame = w * h * 3 // 2, 0, 0, None
        for want, times in plan:
            while at <= want:
                buf = _read_exact(procs[1].stdout, size)
                if buf is None:
                    break
                frame, at = buf, at + 1
            if frame is None:
                raise FFmpegError(f"no frames could be read from {original.name}: {_tail(errs[1])}")
            if at < want:
                raise PatchMismatch(count.format(f"{at} frames", f"{int(meta['frames']) * stride} or so"))
            for _ in range(times):
                procs[0].stdin.write(frame)
            done += times
            if progress:
                progress(done, n_out)
        more = 0
        while more <= stride and _read_exact(procs[1].stdout, size) is not None:
            more += 1
        if more > stride:
            raise PatchMismatch(count.format(f"more than {at + stride} frames", f"{at + stride - 1} at most"))
        procs[1].kill()
        procs[0].stdin.close()
        if procs[0].wait() != 0:
            raise FFmpegError(f"could not lay the patch over {original.name} ({procs[0].returncode}): {_tail(errs[0])}")
        mux.close()
    except BaseException as e:
        for p in procs:
            p.kill()
        mux.kill()
        if isinstance(e, OSError) and procs and procs[0].wait() != 0:
            raise FFmpegError(f"could not lay the patch over {original.name}: {_tail(errs[0])}") from e
        raise
    finally:
        for p in procs:
            p.wait()
            for s in (p.stdin, p.stdout):
                if s is not None and not s.closed:
                    s.close()
        for f in errs:
            f.close()
    return n_out


def _read_exact(stream, size: int) -> bytes | None:
    buf = bytearray(size)
    view, got = memoryview(buf), 0
    while got < size:
        k = stream.readinto(view[got:])
        if not k:
            return None
        got += k
    return bytes(buf)


def _tail(err) -> str:
    err.seek(0)
    return err.read().decode(errors="replace")[-1000:].strip()
