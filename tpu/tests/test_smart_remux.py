"""Unit and end-to-end FFmpeg/PyAV tests for tpu.smart_remux."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from tpu.cli import build_parser
from tpu.smart_remux import (
    GopIndex,
    GopInfo,
    MatchedSegmentWriter,
    concat_gop_segments,
    extract_gop_spans,
    index_gops,
    plan_gop_segments,
)


def _fake_gop_index(n_gops: int = 10, gop_len: int = 120) -> GopIndex:
    gops = tuple(
        GopInfo(
            index=i,
            start_frame=i * gop_len,
            end_frame=(i + 1) * gop_len,
            start_pts=i * gop_len * 1001,
            start_dts=i * gop_len * 1001,
            end_pts=(i + 1) * gop_len * 1001,
            duration_s=2.0,
            is_open=False,
        )
        for i in range(n_gops)
    )
    return GopIndex(
        codec_name="h264",
        profile="Main",
        pix_fmt="yuv420p",
        width=1920,
        height=1080,
        sar=Fraction(1, 1),
        time_base=Fraction(1, 60000),
        avg_frame_rate=Fraction(60000, 1001),
        color_primaries="bt709",
        color_trc="bt709",
        colorspace="bt709",
        bit_rate=6_000_000,
        total_frames=n_gops * gop_len,
        gops=gops,
        compatible=True,
    )


def test_plan_gop_segments_zero_dirty() -> None:
    idx = _fake_gop_index(8, 60)
    segs = plan_gop_segments(idx, [])
    assert len(segs) == 1
    assert segs[0].kind == "clean"
    assert segs[0].start_frame == 0
    assert segs[0].end_frame == 480


def test_plan_gop_segments_sparse_and_gap_merge() -> None:
    idx = _fake_gop_index(10, 100)
    # GOP 1 dirty, GOP 3 dirty (1-GOP gap at GOP 2 -> merged into 1..4), GOP 8 dirty (4-GOP gap -> stays separate)
    segs = plan_gop_segments(idx, [(120, 150), (330, 360), (820, 850)], pad_frames=10, merge_gap_gops=1)
    assert [(s.kind, s.start_gop, s.end_gop) for s in segs] == [
        ("clean", 0, 1),
        ("dirty", 1, 4),
        ("clean", 4, 8),
        ("dirty", 8, 9),
        ("clean", 9, 10),
    ]
    assert sum(s.n_frames for s in segs) == idx.total_frames
    for a, b in zip(segs, segs[1:]):
        assert a.end_frame == b.start_frame


def test_cli_smart_remux_flag() -> None:
    p = build_parser()
    a1 = p.parse_args(["restore", "in.mp4"])
    assert a1.smart_remux is True
    assert a1.scan_mode == "all-first"
    assert a1.scan_workers == 0
    assert a1.scan_window_s == 120.0
    assert a1.lookahead_windows == 2
    a2 = p.parse_args(
        [
            "restore", "in.mp4", "--no-smart-remux", "--scan-mode", "windowed",
            "--scan-workers", "3", "--scan-window-s", "90", "--lookahead-windows", "3",
        ]
    )
    assert a2.smart_remux is False
    assert a2.scan_mode == "windowed"
    assert a2.scan_workers == 3
    assert a2.scan_window_s == 90.0
    assert a2.lookahead_windows == 3


def test_slice_scan_for_segments_isolation() -> None:
    from tpu.pipeline import _slice_scan_for_segments
    from tpu.smart_remux import GopSegment

    segs = [
        GopSegment("clean", 0, 1, 0, 30),
        GopSegment("dirty", 1, 2, 30, 60),
        GopSegment("dirty", 2, 3, 60, 90),
    ]
    dets = {10: ["a"], 29: ["edge1"], 30: ["d1"], 59: ["edge2"], 60: ["d2"], 89: ["d3"]}
    cuts = {5, 29, 35, 59, 70}
    sd, sc = _slice_scan_for_segments(segs, dets, cuts, stride=2)
    assert 0 not in sd and 0 not in sc
    assert sd[1] == {29: ["edge1"], 30: ["d1"], 59: ["edge2"]}
    assert sd[2] == {59: ["edge2"], 60: ["d2"], 89: ["d3"]}
    assert sc[1] == {29, 35, 59}
    assert sc[2] == {59, 70}
    # Mutating one segment's dict does not affect another
    sd[1].pop(59)
    assert 59 in sd[2]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_smart_remux_all_first_reuses_cache_and_skips_clean(tmp_path: Path, monkeypatch) -> None:
    """Verify default all-first mode uses fast_scan_mosaics, skips clean stream-copy without LTX, and never re-scans 100% dirty."""
    from tpu.detector_jax import Detection
    from tpu.pipeline import TpuConfig, restore_video

    src = tmp_path / "all_first_src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
            "-c:a", "aac", "-b:a", "64k",
            str(src),
        ],
        check=True,
    )
    monkeypatch.setattr("tpu.pipeline.ensure_weights", lambda wdir, model, **kw: (tmp_path, "ltx-v1.1"))
    monkeypatch.setattr("tpu.pipeline.detect_tpu", lambda: type("Info", (), {"summary": "MockTPU", "is_tpu": False, "backend": "cpu"})())
    monkeypatch.setattr("tpu.pipeline.preferred_compute_dtype", lambda info=None: np.float32)

    class _CleanDet:
        resolution = 64
        batch_size = 16
        backend_used = "jax"

        def detect_resized_u8(self, batch_u8, n, orig_hw):
            return [[] for _ in range(n)]

        def detect_frames(self, frames_bgr, batch_size=32):
            raise AssertionError("detect_frames must never be called in smart-remux all-first mode")

    def _boom(*args, **kwargs):
        raise AssertionError("LTX/VSR should not be loaded for a 0% dirty video")

    monkeypatch.setattr("tpu.pipeline.JaxLtxRestorer", _boom)
    monkeypatch.setattr("tpu.pipeline.JaxVideoRestorer", _boom)

    clean_out = tmp_path / "clean_out.mp4"
    res_clean = restore_video(
        src,
        clean_out,
        weights_dir=tmp_path,
        config=TpuConfig(model="kiyo-ltx-v1.1", warm=False, smart_remux=True, scan_mode="all-first"),
        detector=_CleanDet(),
    )
    assert clean_out.is_file() and res_clean.frames == 90 and res_clean.frames_touched == 0

    # 100% dirty video: must reuse Stage-1 cached detections (never call detect_frames) and run with tpu_lock=None
    seen_locks = []
    orig_restore = __import__("tpu.pipeline", fromlist=["_restore_dirty_segment_decoupled"])._restore_dirty_segment_decoupled

    def _spy_restore(*args, **kwargs):
        seen_locks.append(kwargs.get("tpu_lock"))
        return orig_restore(*args, **kwargs)

    monkeypatch.setattr("tpu.pipeline._restore_dirty_segment_decoupled", _spy_restore)

    class _DirtyDet:
        resolution = 64
        batch_size = 16
        backend_used = "jax"

        def detect_resized_u8(self, batch_u8, n, orig_hw):
            return [[Detection(box=(10, 10, 80, 80), score=0.95, label=0, mask=None)] for _ in range(n)]

        def detect_frames(self, frames_bgr, batch_size=32):
            raise AssertionError("100% dirty video must reuse Stage-1 detections instead of re-scanning")

    class _DummyLtx:
        canvas = 512

        def restore_clip(self, tr, sp, cc, lead=None):
            return cc.crops.copy()

    dirty_out = tmp_path / "dirty_out.mp4"
    res_dirty = restore_video(
        src,
        dirty_out,
        weights_dir=tmp_path,
        config=TpuConfig(model="kiyo-ltx-v1.1", warm=False, smart_remux=True, scan_mode="all-first", ltx_min_size=0.0),
        detector=_DirtyDet(),
        ltx_restorer=_DummyLtx(),
    )
    assert dirty_out.is_file() and res_dirty.frames == 90 and res_dirty.n_tracks >= 1
    assert seen_locks and all(lk is None for lk in seen_locks)


def test_partition_gop_windows_folds_short_tail() -> None:
    from tpu.smart_remux import partition_gop_windows

    # 10 GOPs x 2.0s = 20s; window_s=10s -> 2 exact windows of 5 GOPs each
    idx = _fake_gop_index(10, 60)
    wins = partition_gop_windows(idx, window_s=10.0)
    assert [(w.start_gop, w.end_gop) for w in wins] == [(0, 5), (5, 10)]
    assert sum(w.n_frames for w in wins) == idx.total_frames

    # 11 GOPs x 2.0s = 22s; window_s=10s -> tiny 2s tail folds into window 1
    idx11 = _fake_gop_index(11, 60)
    wins11 = partition_gop_windows(idx11, window_s=10.0)
    assert [(w.start_gop, w.end_gop) for w in wins11] == [(0, 5), (5, 11)]
    assert sum(w.n_frames for w in wins11) == idx11.total_frames


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_windowed_scan_scheduler_burst_then_bg(tmp_path: Path) -> None:
    """Verify WindowedScanScheduler bursts window 0, drops to bg on window 1+, and feeds DynamicSpanPrefetcher."""
    import threading

    from tpu.detector_jax import Detection
    from tpu.smart_remux import DynamicSpanPrefetcher, WindowedScanScheduler

    src = tmp_path / "win_src.mp4"
    # 12 seconds @ 30fps, 1s GOPs -> 12 GOPs (360 frames); window_s=10.0? Use 24s? Keep fast: 22s @ 10fps (220 frames, 1s GOPs)!
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=22",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "10", "-keyint_min", "10", "-sc_threshold", "0", "-bf", "0",
            str(src),
        ],
        check=True,
    )
    idx = index_gops(src)
    assert idx.compatible and len(idx.gops) == 22

    # Emit mosaics only on frames 10..29 (inside window 0) and 140..159 (inside window 1)
    class _SelectiveDet:
        resolution = 64
        batch_size = 16

        def __init__(self) -> None:
            self.calls = 0

        def detect_resized_u8(self, batch_u8, n, orig_hw):
            self.calls += 1
            # Emit mosaic on every frame in window 0's first call and window 1
            return [[Detection(box=(10, 10, 40, 40), score=0.9, label=0, mask=None)] for _ in range(n)]

    det = _SelectiveDet()
    sched = WindowedScanScheduler(
        src,
        idx,
        det,
        tpu_lock=threading.Lock(),
        stride=1,
        cut_tv=0.9,
        gap=4,
        min_length=2,
        work_dir=tmp_path / "sched_work",
        window_s=10.0,
        lookahead_windows=1,
        burst_workers=2,
        bg_threads=2,
    )
    got_wins = []
    while True:
        sw = sched.get_next_window()
        if sw is None:
            break
        got_wins.append(sw)

    assert len(got_wins) == 2
    assert got_wins[0].mode == "burst"
    assert got_wins[1].mode == "bg"
    assert sum(w.window.n_frames for w in got_wins) == idx.total_frames

    # Feed first window's dirty segments into DynamicSpanPrefetcher
    pf = DynamicSpanPrefetcher(
        stride=1,
        batch=16,
        budget_bytes=32 << 20,
        min_window=32,
        ffmpeg="ffmpeg",
        prefetch_ahead=1,
    )
    dirty_count = 0
    for seg_i, (seg, path) in enumerate(zip(got_wins[0].segments, got_wins[0].part_paths)):
        if seg.kind == "dirty":
            pf.submit(seg_i, seg, path, got_wins[0].detections_by_src_frame, got_wins[0].cuts_by_src_frame)
            dirty_count += 1
    pf.finish_inputs()
    assert dirty_count >= 1
    got_pf = pf.get_next()
    assert got_pf is not None
    n_dec = 0
    while True:
        b = got_pf.batch_q.get()
        if b is None:
            break
        n_dec += len(b)
    assert n_dec == got_pf.segment.n_frames
    assert pf.get_next() is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_parallel_fast_scan_and_prefetcher(tmp_path: Path) -> None:
    """Verify multi-way parallel fast_scan_mosaics (2 shards) caches exact detections & SpanPrefetcher decodes cleanly."""
    from tpu.detector_jax import Detection
    from tpu.smart_remux import SpanPrefetcher, fast_scan_mosaics

    src = tmp_path / "scan_src.mp4"
    # 8 GOPs x 15 frames = 120 frames @ 30fps (4 seconds)
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=4",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "15", "-keyint_min", "15", "-sc_threshold", "0", "-bf", "0",
            str(src),
        ],
        check=True,
    )
    idx = index_gops(src)
    assert idx.compatible and len(idx.gops) == 8

    # Mock detector that emits a mosaic on every frame (triggers tracks across both shards!)
    class _FakeDet:
        resolution = 64
        batch_size = 16

        def detect_resized_u8(self, batch_u8, n, orig_hw):
            assert batch_u8.shape == (16, 64, 64, 3)
            out = []
            for _ in range(n):
                out.append([Detection(box=(10, 10, 50, 50), score=0.95, label=0, mask=None)])
            return out

    scan = fast_scan_mosaics(
        src,
        idx,
        _FakeDet(),
        stride=2,
        cut_tv=0.9,
        gap=4,
        min_length=2,
        scan_workers=2,
        work_dir=tmp_path / "work",
    )
    assert scan.workers == 2
    assert scan.n_scanned == 60
    assert len(scan.detections_by_src_frame) == 60
    assert len(scan.dirty_intervals) >= 1

    # Verify SpanPrefetcher decodes a dirty GOP span into RAM asynchronously
    segs = plan_gop_segments(idx, [(20, 40)], pad_frames=0, merge_gap_gops=0)
    raw_parts = extract_gop_spans(src, idx, segs, tmp_path / "raw")
    dirty_items = [(i, s, p) for i, (s, p) in enumerate(zip(segs, raw_parts)) if s.kind == "dirty"]
    pf = SpanPrefetcher(
        dirty_items,
        stride=2,
        batch=16,
        budget_bytes=64 << 20,
        min_window=32,
        ffmpeg="ffmpeg",
        prefetch_ahead=1,
    )
    got = pf.get_next()
    assert got is not None
    total_frames = 0
    while True:
        b = got.batch_q.get()
        if b is None:
            break
        total_frames += len(b)
    assert total_frames > 0
    assert pf.get_next() is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_index_extract_encode_concat_roundtrip(tmp_path: Path) -> None:
    """Synthetic 3-GOP H.264+AAC MP4 round-trips through lossless GOP copy + matched encode + concat."""
    src = tmp_path / "src.mp4"
    # 3 seconds @ 30fps with forced 1-second closed GOPs (30 frames each -> 90 frames total) + AAC audio
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "2",
            "-c:a", "aac", "-b:a", "64k",
            str(src),
        ],
        check=True,
    )

    idx = index_gops(src)
    assert idx.compatible, f"unexpected incompatibility: {idx.reason}"
    assert idx.codec_name == "h264"
    assert idx.total_frames == 90
    assert len(idx.gops) == 3

    # Mark only middle GOP (frames 30..60) dirty
    segs = plan_gop_segments(idx, [(35, 50)], pad_frames=2, merge_gap_gops=0)
    assert [s.kind for s in segs] == ["clean", "dirty", "clean"]

    raw_parts = extract_gop_spans(src, idx, segs, tmp_path / "raw")
    assert len(raw_parts) == 3

    # Re-encode the dirty middle GOP with MatchedSegmentWriter (solid color frames, exact 30 frames)
    dirty_out = tmp_path / "dirty_restored.mp4"
    w = MatchedSegmentWriter(dirty_out, idx, qp=18, max_bitrate=None, preset="ultrafast")
    frame = np.full((idx.height, idx.width, 3), 128, dtype=np.uint8)
    w.write(frame, times=segs[1].n_frames)
    w.close()
    assert w.n == segs[1].n_frames

    merged = tmp_path / "merged.mp4"
    concat_gop_segments(
        [raw_parts[0], dirty_out, raw_parts[2]],
        src,
        merged,
        codec_name=idx.codec_name,
        work_dir=tmp_path / "work",
    )
    assert merged.is_file() and merged.stat().st_size > 0

    # Verify zero decode warnings/errors and exact frame count + audio stream preserved
    dec = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(merged), "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    assert dec.stderr.strip() == ""

    probe_v = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,codec_tag_string",
            "-of", "csv=p=0", str(merged),
        ],
        capture_output=True, text=True, check=True,
    )
    assert "avc3" in probe_v.stdout
    assert "90" in probe_v.stdout

    probe_a = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name",
            "-of", "csv=p=0", str(merged),
        ],
        capture_output=True, text=True, check=True,
    )
    assert probe_a.stdout.strip() == "aac"


def test_grid_sample_nchw_mxu_matches_reference() -> None:
    """Verify separable MXU NCHW grid_sample matches reference grid_sample_nhwc (zeros, align_corners=False)."""
    import jax.numpy as jnp

    from tpu.detector_jax import _grid_sample_nchw_mxu
    from tpu.ops import grid_sample_nhwc

    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.standard_normal((16, 8, 16, 16)).astype(np.float32))
    grid = jnp.asarray(rng.uniform(-1.2, 1.2, (16, 20, 2, 2)).astype(np.float32))

    ref = jnp.transpose(
        grid_sample_nhwc(jnp.transpose(x, (0, 2, 3, 1)), grid, padding_mode="zeros", align_corners=False),
        (0, 3, 1, 2),
    )
    got_chunked = _grid_sample_nchw_mxu(x, grid, chunks=4)
    got_single = _grid_sample_nchw_mxu(x, grid, chunks=1)
    np.testing.assert_allclose(np.asarray(got_chunked), np.asarray(ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_single), np.asarray(ref), atol=1e-5, rtol=1e-5)


def test_rfdetr_seg_head_plan_and_topk_mask_decode() -> None:
    """Verify RF-DETR seg-head pattern detection and fused top-K packed mask decoding."""
    from tpu.detector_jax import JaxMosaicDetector, _find_rfdetr_seg_head_plan

    nodes = [
        ("Conv", ["in", "w"], ["pfeat"], {}),
        ("Einsum", ["pfeat", "membed"], ["ein_out"], {"equation": b"bchw,bnc->bnhw"}),
        ("Add", ["ein_out", "seg_bias"], ["masks"], {}),
    ]
    assert _find_rfdetr_seg_head_plan(nodes, ["dets", "labels", "masks"]) == (1, 2, "seg_bias")
    assert _find_rfdetr_seg_head_plan(nodes[:-1], ["dets", "labels", "ein_out"]) == (1, None, None)
    assert _find_rfdetr_seg_head_plan(nodes[:1], ["dets", "labels", "masks"]) is None

    # Verify packed top-K decode matches reference boolean masks
    rng = np.random.default_rng(7)
    n, q, k, hm, wm = 4, 32, 8, 12, 12
    dets = rng.uniform(0.1, 0.9, (n, q, 4)).astype(np.float32)
    scores = rng.uniform(0.0, 1.0, (n, q)).astype(np.float32)
    cls_ids = rng.integers(0, 2, (n, q), dtype=np.int32)
    keep = scores > 0.85
    # Top-k indices per frame
    top_q = np.argsort(-scores, axis=1)[:, :k].astype(np.int32)
    raw_masks = rng.random((n, k, hm, wm)) > 0.5
    packed = np.packbits(raw_masks.reshape(n, k, hm * wm), axis=-1)

    det_obj = object.__new__(JaxMosaicDetector)
    decoded = det_obj._decode_topk_outputs(dets, scores, cls_ids, keep, top_q, packed, n, (100, 200), (hm, wm))
    assert len(decoded) == n
    for bi in range(n):
        qs = np.flatnonzero(keep[bi])
        assert len(decoded[bi]) == len(qs)
        slot_map = {int(qv): si for si, qv in enumerate(top_q[bi])}
        for d, qv in zip(decoded[bi], qs):
            np.testing.assert_array_equal(d.mask, raw_masks[bi, slot_map[int(qv)]])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fast_scan_mosaics_async_dispatcher(tmp_path: Path) -> None:
    """Verify fast_scan_mosaics central async double-buffered dispatcher matches exact frames & hits."""
    from tpu.detector_jax import Detection
    from tpu.smart_remux import fast_scan_mosaics

    src = tmp_path / "async_scan.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=10:duration=12",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "10", "-keyint_min", "10", "-sc_threshold", "0", "-bf", "0",
            str(src),
        ],
        check=True,
    )
    idx = index_gops(src)
    assert idx.compatible and len(idx.gops) == 12

    class _MockAsyncJaxDet:
        backend_used = "jax"
        resolution = 64
        batch_size = 16

        def __init__(self) -> None:
            self.submitted = 0
            self.fetched = 0

        def submit_resized_u8_async(self, batch_u8):
            self.submitted += 1
            return ("pending", int(batch_u8.shape[0]))

        def fetch_resized_u8_host(self, pending):
            self.fetched += 1
            return pending

        def decode_host_outputs(self, host_payload, n, orig_hw):
            return [[Detection(box=(10, 10, 40, 40), score=0.9, label=0, mask=None)] for _ in range(n)]

    det = _MockAsyncJaxDet()
    res = fast_scan_mosaics(
        src,
        idx,
        det,
        stride=2,
        cut_tv=0.9,
        gap=4,
        min_length=2,
        scan_workers=2,
        work_dir=tmp_path / "work",
    )
    assert res.n_scanned == idx.total_frames // 2
    assert det.submitted == det.fetched and det.submitted > 0
    assert len(res.detections_by_src_frame) == res.n_scanned
    assert len(res.dirty_intervals) >= 1
    assert not (tmp_path / "work" / "scan_shards").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_smart_remux_handles_non_utf8_source_tags(tmp_path: Path) -> None:
    """Upstream #100: Shift-JIS / non-UTF-8 source tags must not crash PyAV index/extract or concat."""
    av = pytest.importorskip("av")
    from tpu.pipeline import _stream_copy_whole

    clean = tmp_path / "clean.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=duration=2",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-bf", "0",
            "-c:a", "aac",
            str(clean),
        ],
        check=True,
    )
    src = tmp_path / "shift_jis_tag.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-i", str(clean), "-c", "copy",
            "-metadata:s:a:0", "title=QXQXQXQXQXQXQXQXQXQX",
            str(src),
        ],
        check=True,
    )
    raw = src.read_bytes()
    at = raw.index(b"QXQXQXQXQXQXQXQXQXQX") + 8
    src.write_bytes(raw[:at] + b"\x8f\x8e\x8d" + raw[at + 3 :])

    if int(av.__version__.split(".")[0]) < 19:
        with pytest.raises(UnicodeDecodeError):
            av.open(str(src)).close()

    idx = index_gops(src)
    assert idx.compatible and idx.total_frames == 50

    segs = plan_gop_segments(idx, [(0, 24)])
    parts = extract_gop_spans(src, idx, segs, tmp_path / "spans")
    assert len(parts) == len(segs)

    dst_concat = tmp_path / "out_concat.mp4"
    concat_gop_segments(
        parts,
        src,
        dst_concat,
        codec_name=idx.codec_name,
        work_dir=tmp_path / "work_cat",
        comment="restored with kukkiri 0.19.8-tpu, kiyo-ltx-v1.2, detector v2",
    )
    assert dst_concat.is_file() and probe(dst_concat)["nb_frames"] == 50

    dst_copy = tmp_path / "out_copy.mp4"
    _stream_copy_whole(
        src,
        dst_copy,
        work=tmp_path / "work_copy",
        subtitles=None,
        comment="restored with kukkiri 0.19.8-tpu, kiyo-ltx-v1.2, detector v2",
        ffmpeg="ffmpeg",
    )
    assert dst_copy.is_file() and probe(dst_copy)["nb_frames"] == 50


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_smart_remux_handles_repeated_audio_timestamps_and_opus_audio(tmp_path: Path) -> None:
    """Upstream #92 + Opus-to-MP4 stream copy: repeated audio DTS and non-MP4 audio must still mux cleanly."""
    av = pytest.importorskip("av")
    from tpu.pipeline import _stream_copy_whole

    clean = tmp_path / "clean.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2",
            "-f", "lavfi", "-i", "sine=duration=2",
            "-c:v", "libx264", "-profile:v", "main", "-pix_fmt", "yuv420p",
            "-g", "25", "-keyint_min", "25", "-sc_threshold", "0", "-bf", "0",
            "-c:a", "aac",
            str(clean),
        ],
        check=True,
    )
    dup_mkv = tmp_path / "dup_audio_dts.mkv"
    with av.open(str(clean)) as i, av.open(str(dup_mkv), "w") as o:
        vs = o.add_stream_from_template(i.streams.video[0])
        as_ = o.add_stream_from_template(i.streams.audio[0])
        n = 0
        for pkt in i.demux():
            if pkt.size == 0:
                continue
            is_audio = pkt.stream.type == "audio"
            pkt.stream = as_ if is_audio else vs
            if is_audio and n == 2:
                o.mux(pkt)
                twin = av.Packet(bytes(pkt))
                twin.pts, twin.dts, twin.time_base, twin.stream = pkt.pts, pkt.dts, pkt.time_base, as_
                o.mux(twin)
            else:
                o.mux(pkt)
            n += int(is_audio)

    idx = index_gops(dup_mkv)
    assert idx.compatible
    segs = plan_gop_segments(idx, [(0, 24)])
    parts = extract_gop_spans(dup_mkv, idx, segs, tmp_path / "dup_spans")
    dst_dup = tmp_path / "out_dup.mp4"
    concat_gop_segments(parts, dup_mkv, dst_dup, codec_name=idx.codec_name, work_dir=tmp_path / "work_dup")
    streams_dup = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(dst_dup)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert sorted(streams_dup) == ["audio", "video"]

    # Also verify _stream_copy_whole when source has non-MP4 audio (Opus in MKV -> MP4 output)
    opus_mkv = tmp_path / "opus.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
            "-i", str(clean), "-c:v", "copy", "-c:a", "libopus", "-b:a", "64k",
            str(opus_mkv),
        ],
        check=True,
    )
    dst_opus = tmp_path / "out_opus.mp4"
    _stream_copy_whole(opus_mkv, dst_opus, work=tmp_path / "work_opus", subtitles=None, ffmpeg="ffmpeg")
    streams_opus = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "csv=p=0", str(dst_opus)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert any("video" in s for s in streams_opus) and any("aac" in s for s in streams_opus)


