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
    monkeypatch.setattr("tpu.pipeline.ensure_weights", lambda wdir, model: (tmp_path, "ltx-v1.1"))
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
    from tpu.pipeline import _make_tpu_patch_writer

    patch_file = tmp_path / "out.patch.mkv"
    pw = _make_tpu_patch_writer(patch_file, 64, 64, 30.0, {"model": "kiyo-ltx-v1.1"})
    layer = {
        "color": np.full((3, 64, 64), 128.0, dtype=np.float32),
        "alpha": np.full((1, 64, 64), 0.5, dtype=np.float32),
    }
    pw.write(layer, 1)
    pw.write({}, 1)
    pw.close()
    assert patch_file.is_file() and patch_file.stat().st_size > 0
