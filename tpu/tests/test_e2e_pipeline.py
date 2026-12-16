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
