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
    assert a1.scan_workers == 0
    assert a1.scan_window_s == 120.0
    assert a1.lookahead_windows == 2
    a2 = p.parse_args(
        ["restore", "in.mp4", "--no-smart-remux", "--scan-workers", "3", "--scan-window-s", "90", "--lookahead-windows", "3"]
    )
    assert a2.smart_remux is False
    assert a2.scan_workers == 3
    assert a2.scan_window_s == 90.0
    assert a2.lookahead_windows == 3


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
