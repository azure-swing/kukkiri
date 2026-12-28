"""End-to-end FFmpeg transcoding, tracking, blending, and muxing test for the TPU pipeline.

Uses mock detector/restorer objects so it verifies the entire video I/O, audio muxing,
tracker, seam crossfading, local-mean color matching, and section cutting stack without
requiring 17 GB weights.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kukkiri.video_io import probe
from tpu.detector_jax import Detection
from tpu.pipeline import TpuConfig, restore_video


class _DummyDetector:
    def detect_frames(self, frames_bgr: list[np.ndarray], batch_size: int = 32) -> list[list[Detection]]:
        out = []
        for f in frames_bgr:
            h, w = f.shape[:2]
            mask = np.zeros((h // 4, w // 4), dtype=bool)
            mask[h // 16 : h // 8, w // 16 : w // 8] = True
            out.append([Detection(box=(w // 4, h // 4, w // 2, h // 2), score=0.95, label=0, mask=mask)])
        return out


class _DummyVSR:
    def restore_canvases(self, clips: list[np.ndarray]) -> list[np.ndarray]:
        return [c.copy() for c in clips]

    def restore_canvas(self, crops: np.ndarray) -> np.ndarray:
        return crops.copy()


class _DummyLtx:
    canvas = 512

    def restore_clip(self, tr, sp, cc, lead=None) -> np.ndarray:
        return cc.crops.copy()

    def restore_canvas(self, crops: np.ndarray, lead=None) -> np.ndarray:
        return crops.copy()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_e2e_transcode_track_restore_mux(tmp_path: Path, monkeypatch):
    src = tmp_path / "sample.mp4"
    dst = tmp_path / "restored.mp4"
    # Generate a 1-second 320x240 30fps video WITH an audio track
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src),
        ],
        check=True,
    )

    # Bypass weight download in unit test
    monkeypatch.setattr("tpu.pipeline.ensure_weights", lambda wdir, model, **kw: (tmp_path, "ltx-v1.1"))
    monkeypatch.setattr("tpu.pipeline.detect_tpu", lambda: type("Info", (), {"summary": "MockTPU", "is_tpu": False, "backend": "cpu"})())
    monkeypatch.setattr("tpu.pipeline.preferred_compute_dtype", lambda info=None: np.float32)

    cfg = TpuConfig(model="kiyo-ltx-v1.1", warm=False, ltx_min_size=0.05)
    res = restore_video(
        src,
        dst,
        weights_dir=tmp_path,
        config=cfg,
        detector=_DummyDetector(),
        restorer=_DummyVSR(),
        ltx_restorer=_DummyLtx(),
    )
    assert dst.is_file()
    assert res.frames >= 28
    assert res.frames_touched > 0
    assert res.n_tracks >= 1
    out_info = probe(dst)
    assert out_info["width"] == 320
    assert out_info["height"] == 240


def test_output_size_respects_custom_max_pixels():
    from tpu.video_io import output_size

    h, w = output_size(2160, 3840, 1280 * 720)
    assert (h, w) == (720, 1280)
    assert output_size(720, 1280, 1920 * 1080) is None


def test_build_clip_canvas_np_matches_reference():
    from types import SimpleNamespace

    from kukkiri.geometry import build_clip_canvas
    from tpu.pipeline import build_clip_canvas_np

    rng = np.random.default_rng(11)
    frames = [rng.integers(0, 256, (180, 240, 3), dtype=np.uint8) for _ in range(20)]
    tr = SimpleNamespace(
        start=0,
        boxes={i: (40 + i, 30, 120 + i, 110) for i in range(20)},
        bounds=None,
    )
    idxs = list(range(20))
    ref = build_clip_canvas(tr, idxs, frames, 128)
    got = build_clip_canvas_np(tr, idxs, frames, 128)
    assert got.rects == ref.rects
    assert got.sizes == ref.sizes
    assert got.pads == ref.pads
    np.testing.assert_array_equal(got.crops, ref.crops)


def test_looks_mosaic_np_matches_reference_without_torch():
    from tpu.pipeline import _looks_mosaic_np

    # Synthetic 360x360 image with a crisp 10px checkerboard mosaic inside a 180x180 region
    h, w = 360, 360
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    block = 10
    for y in range(60, 240, block):
        for x in range(60, 240, block):
            val = 30 if ((y // block) + (x // block)) % 2 == 0 else 220
            img[y : y + block, x : x + block] = val
    mask = np.zeros((h // 4, w // 4), dtype=bool)
    mask[15:60, 15:60] = True

    assert _looks_mosaic_np(img, mask) is True
    assert _looks_mosaic_np(np.full((h, w, 3), 128, dtype=np.uint8), mask) is False

    # If torch is installed, confirm exact parity with kukkiri.geometry.looks_mosaic
    try:
        from kukkiri.geometry import looks_mosaic

        assert _looks_mosaic_np(img, mask) == looks_mosaic(img, mask)
    except ImportError:
        pass


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_tpu_patch_writer_zero_torch(tmp_path: Path):
    from tpu.pipeline import _edge_padded_np, _make_tpu_patch_writer

    # Verify 8px edge padding fills halo pixels outside the valid mask with foreground color
    valid = np.zeros((1, 64, 64), dtype=bool)
    valid[0, 24:40, 24:40] = True
    color = np.zeros((3, 64, 64), dtype=np.float32)
    color[:, 24:40, 24:40] = np.array([100.0, 150.0, 200.0], dtype=np.float32)[:, None, None]
    padded = _edge_padded_np(color, valid, [(24, 24, 40, 40)])
    np.testing.assert_allclose(padded[:, 20, 32], [100.0, 150.0, 200.0], atol=1e-4)
    np.testing.assert_allclose(padded[:, 16, 32], [100.0, 150.0, 200.0], atol=1e-4)
    np.testing.assert_allclose(padded[:, 10, 32], [0.0, 0.0, 0.0], atol=1e-4)

    patch_file = tmp_path / "out.patch.mkv"
    pw = _make_tpu_patch_writer(patch_file, 64, 64, 30.0, {"model": "kiyo-ltx-v1.2"})
    layer = {
        "color": np.full((3, 64, 64), 128.0, dtype=np.float32),
        "alpha": np.full((1, 64, 64), 0.5, dtype=np.float32),
        "rects": [(0, 0, 64, 64)],
    }
    pw.write(layer, 1)
    pw.write({}, 1)
    pw.close()
    assert patch_file.is_file() and patch_file.stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_prepare_section_zero_torch(tmp_path: Path, monkeypatch):
    """Verify --start/--duration section cutting works with zero PyTorch installed."""
    import sys
    from tpu.video_io import prepare_section

    src = tmp_path / "sec_in.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    cut_path, is_sec = prepare_section(src, tmp_path, start=0.5, duration=1.0)
    assert is_sec is True
    assert cut_path.is_file() and cut_path.stat().st_size > 0
    info = probe(cut_path)
    assert info["width"] == 160 and info["height"] == 120


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_non_mp4_audio_muxing_and_repair(tmp_path: Path):
    """Verify non-MP4 audio (wmav2) works in both ensure_muxable_audio+LiveMuxer and repair_source_sw."""
    from kukkiri.mux import LiveMuxer
    from tpu.video_io import TpuVideoWriter, ensure_muxable_audio, repair_source_sw

    mkv = tmp_path / "in_wma.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "wmav2",
            str(mkv),
        ],
        check=True,
    )

    repaired = repair_source_sw(mkv, tmp_path)
    assert repaired.is_file() and repaired.stat().st_size > 0

    audio_src = ensure_muxable_audio(mkv, tmp_path)
    assert audio_src != mkv and audio_src.is_file()

    out_mp4 = tmp_path / "muxed.mp4"
    mux = LiveMuxer(audio_src, out_mp4, 30.0, 1.0, codec="h264")
    writer = TpuVideoWriter(160, 120, 30.0, 18, mux.stdin, codec="h264")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    for _ in range(30):
        writer.write(frame)
    writer.close()
    mux.close()
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_odd_dims_ffmpeg_scale_stride_and_abort(tmp_path: Path):
    """Verify odd-dim encoding, FFmpeg-side scale+stride decimation, and deadlock-free stop()."""
    from kukkiri.mux import LiveMuxer
    from tpu.video_io import TpuFrameStore, TpuVideoWriter, encoder_args

    # 1. libx265 pools param
    x265_args = encoder_args("hevc", 14, None)
    assert "libx265" in x265_args and "-x265-params" in x265_args

    # 2. Odd 161x120 encodes cleanly without libx264 crash
    src = tmp_path / "v60.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=60:duration=1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(src),
        ],
        check=True,
    )
    out_odd = tmp_path / "odd.mp4"
    mux = LiveMuxer(src, out_odd, 30.0, 0.5, codec="h264")
    writer = TpuVideoWriter(161, 120, 30.0, 18, mux.stdin, codec="h264")
    f_odd = np.zeros((120, 161, 3), dtype=np.uint8)
    for _ in range(15):
        writer.write(f_odd)
    writer.close()
    mux.close()
    odd_info = probe(out_odd)
    assert odd_info["width"] == 162 and odd_info["height"] == 120

    # 3. FFmpeg-side scale_to + stride=2 decimation
    store = TpuFrameStore(src, batch=8, scale_to=(90, 160), stride=2)
    frames = [f for b in store.iter_batches() for f in b]
    assert len(frames) == 30
    assert frames[0].shape == (90, 160, 3) and frames[0].dtype == np.uint8

    # 4. Deadlock-free stop() mid-stream
    store2 = TpuFrameStore(src, batch=4)
    it = store2.iter_batches()
    first = next(it)
    assert len(first) == 4
    store2.stop()
    for _ in it:
        pass


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_e2e_full_frame_async_with_wmav2_and_section(tmp_path: Path, monkeypatch):
    """Verify full-frame async decode/encode E2E with wmav2 audio and --start/--duration."""
    src = tmp_path / "ff_in.mkv"
    dst = tmp_path / "ff_out.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "wmav2",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setattr("tpu.pipeline.ensure_weights", lambda wdir, model, **kw: (tmp_path, "ltx-v1.1"))
    monkeypatch.setattr("tpu.pipeline.detect_tpu", lambda: type("Info", (), {"summary": "MockTPU", "is_tpu": False, "backend": "cpu"})())
    monkeypatch.setattr("tpu.pipeline.preferred_compute_dtype", lambda info=None: np.float32)

    cfg = TpuConfig(model="kiyo-ltx-v1.1", warm=False, full_frame=True, start_s=0.3, duration_s=0.8)
    res = restore_video(
        src,
        dst,
        weights_dir=tmp_path,
        config=cfg,
        ltx_restorer=_DummyLtx(),
    )
    assert dst.is_file() and dst.stat().st_size > 0
    assert res.frames >= 20
    assert res.n_clips == 1
    info = probe(dst)
    assert info["width"] == 160 and info["height"] == 120


def test_full_frame_multiple_seams_match_fp32_reference():
    """A 181-frame video gives two full clips and a 13-frame final clip."""
    from kukkiri.geometry import LEAD, clip_spans, clip_weights
    from tpu.pipeline import _full_frame_restore_tpu

    rng = np.random.default_rng(33)
    video = rng.integers(0, 256, (181, 17, 35, 3), dtype=np.uint8)
    spans = clip_spans(0, len(video) - 1)
    restored = [rng.integers(0, 256, (len(sp), 17, 35, 3), dtype=np.uint8) for sp in spans]
    released, output, calls = [], [], []

    class Stream:
        def iter_batches(self):
            for i in range(0, len(video), 32):
                yield list(video[i : i + 32])

        def release(self, i):
            released.append(i)

        def stop(self):
            pass

    class Model:
        def restore_canvas(self, x, lead):
            index = len(calls)
            calls.append(index)
            pad = ((0, 0), (0, 15), (0, 29), (0, 0))
            np.testing.assert_array_equal(x, np.pad(video[spans[index]], pad, mode="edge"))
            if index:
                previous = restored[index - 1][-12:][:LEAD]
                np.testing.assert_array_equal(lead, np.pad(previous, pad, mode="edge"))
            else:
                assert lead is None
            return np.pad(restored[index], pad, mode="edge")

    expected = np.zeros_like(video, dtype=np.float32)
    for span, wt, y in zip(spans, clip_weights(spans), restored, strict=True):
        expected[span] += y.astype(np.float32) * np.asarray([wt[i] for i in span], np.float32)[:, None, None, None]

    assert _full_frame_restore_tpu(Stream(), Model(), lambda i, frame: output.append(frame)) == len(video)
    assert released == list(range(len(video)))
    assert len(calls) == 3
    np.testing.assert_array_equal(output, np.clip(expected + 0.5, 0, 255).astype(np.uint8))
