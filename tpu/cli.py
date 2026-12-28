"""Command-line interface for running kukkiri on Google Cloud TPU / Colab TPU v6e.

Usage:
    python -m tpu check
    python -m tpu download-weights [weights_dir] --model kiyo-ltx-v1.2
    python -m tpu restore input.mp4 -o restored.mp4 --model kiyo-ltx-v1.2
    python -m tpu benchmark --model kiyo-ltx-v1.2 --quant w8a16 --frames 97
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

from kukkiri.weights import (
    DEFAULT_DETECTOR,
    DETECTOR_NAMES,
    MODELS,
    default_dir,
    detector_name,
    is_ltx,
    missing,
    select_detector,
    version_of,
)
from tpu.pipeline import TpuConfig, TpuProgressEvent, restore_video
from tpu.runtime import DEFAULT_LTX_FRAME_BUCKETS, configure_xla_cache, detect_tpu, preferred_compute_dtype
from tpu.video_io import probe_ffmpeg_capabilities
from tpu.weights import download_weights_fast, ensure_weights, read_safetensors_header


def _parse_seconds(text: str) -> float:
    parts = text.strip().split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise argparse.ArgumentTypeError(f"invalid time {text!r}; use seconds, mm:ss, or hh:mm:ss")


def _default_output(src: Path, model: str) -> Path:
    return src.with_name(f"{src.stem}.kukkiri-{model}.mp4")


def _cmd_check(args: argparse.Namespace) -> int:
    select_detector(args.detector)
    info = detect_tpu()
    cache = configure_xla_cache(args.xla_cache)
    ff = probe_ffmpeg_capabilities(args.ffmpeg)
    ver = version_of(args.model)
    wdir = Path(args.weights) if args.weights else default_dir(ver)
    miss = missing(wdir, ver)
    report = {
        "device": info.summary,
        "backend": info.backend,
        "is_tpu": info.is_tpu,
        "is_v6e": info.is_v6e,
        "device_count": info.device_count,
        "hbm_gb_per_chip": info.hbm_gb_per_chip,
        "cpu_count": os.cpu_count(),
        "compute_dtype": str(preferred_compute_dtype(info)),
        "xla_cache_dir": str(cache),
        "ffmpeg": ff["ffmpeg"],
        "ffprobe": ff["ffprobe"],
        "ffmpeg_version": ff["ffmpeg_version"],
        "ffmpeg_encoders": ff["encoders"],
        "pyav": ff["pyav"],
        "model": f"kiyo-{ver}",
        "detector": detector_name(ver),
        "weights_dir": str(wdir),
        "weights_missing": miss,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _parse_buckets(spec: str) -> tuple[int, ...]:
    text = spec.strip().lower()
    if text == "all":
        return DEFAULT_LTX_FRAME_BUCKETS
    vals = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not vals or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError(f"invalid bucket list {spec!r}; expected comma-separated positive ints or 'all'")
    return vals


def _cmd_download(args: argparse.Namespace) -> int:
    det_name = select_detector(args.detector)
    ver = version_of(args.model)
    dest = Path(args.folder) if args.folder else default_dir(ver)
    info = detect_tpu()
    do_precompile = (args.precompile is True) or (args.precompile is None and info.is_tpu and is_ltx(ver))

    if not do_precompile:
        download_weights_fast(dest, version=ver, detector=det_name, repair=args.repair, ltx_only=args.ltx_only)
        return 0

    cache_dir = configure_xla_cache(args.xla_cache)
    dtype = preferred_compute_dtype(info)
    buckets = _parse_buckets(args.precompile_buckets)
    print(
        f"Downloading kiyo-{ver} (detector {det_name}) into {dest} while precompiling XLA cache ({cache_dir}) "
        f"on {info.summary} (buckets={buckets}, quant={args.quant}, attention={args.attention})..."
    )

    jobs: queue.Queue = queue.Queue()
    precompile_errors: list[str] = []
    precompile_done: list[str] = []
    prompt_shape_holder: list[tuple[int, ...]] = [(1, 1024, 4096)]
    detector_queued = threading.Event()
    vae_queued = threading.Event()
    restorer_queued = threading.Event()

    def _compiler_worker() -> None:
        from kukkiri.geometry import LEAD
        import numpy as np
        from tpu.basicvsrpp_jax import JaxVideoRestorer
        from tpu.detector_jax import JaxMosaicDetector
        from tpu.ltx_restorer import precompile_ltx_denoise
        from tpu.ltx_vae import JaxLtxVae

        while True:
            item = jobs.get()
            if item is None:
                jobs.task_done()
                break
            kind = item[0]
            try:
                if kind == "ltx":
                    _, hdr, meta = item
                    res = precompile_ltx_denoise(
                        hdr,
                        meta,
                        prompt_shape=prompt_shape_holder[0],
                        quant_mode=args.quant,
                        attention_backend=args.attention,
                        dtype=dtype,
                        buckets=buckets,
                    )
                    precompile_done.append(
                        f"ltx({res['backend']}/{res['quant']}, buckets={res['buckets']}, {res['compile_s']}s)"
                    )
                elif kind == "detector":
                    _, onnx_path = item
                    t0 = time.time()
                    det = JaxMosaicDetector(onnx_path, backend="jax", dtype=dtype)
                    del det
                    gc.collect()
                    precompile_done.append(f"detector({time.time() - t0:.1f}s)")
                elif kind == "restorer":
                    _, restorer_path = item
                    t0 = time.time()
                    vsr = JaxVideoRestorer(restorer_path, dtype=dtype)
                    vsr.warm()
                    del vsr
                    gc.collect()
                    precompile_done.append(f"basicvsrpp({time.time() - t0:.1f}s)")
                elif kind == "vae":
                    _, vae_path = item
                    from tpu.ltx_restorer import pad_len
                    from tpu.runtime import select_bucket

                    t0 = time.time()
                    vae = JaxLtxVae(vae_path, dtype=dtype)
                    norm_buckets = tuple(dict.fromkeys(select_bucket(pad_len(b), DEFAULT_LTX_FRAME_BUCKETS) for b in buckets))
                    for b in norm_buckets:
                        blank = np.zeros((1, b, 512, 512, 3), dtype=np.uint8)
                        z = vae.encode_bgr_u8(blank)
                        z.block_until_ready()
                        y, _ = vae.decode_bgr_u8(z)
                        del z, y
                    lead_blank = np.zeros((1, LEAD, 512, 512, 3), dtype=np.uint8)
                    zl = vae.encode_bgr_u8(lead_blank)
                    zl.block_until_ready()
                    del zl, vae
                    gc.collect()
                    precompile_done.append(f"vae({time.time() - t0:.1f}s)")
            except Exception as e:
                logging.getLogger(__name__).warning("TPU precompile (%s) skipped: %s", kind, e)
                precompile_errors.append(f"{kind}: {e}")
            finally:
                jobs.task_done()

    worker = threading.Thread(target=_compiler_worker, name="tpu-xla-precompile", daemon=True)
    worker.start()

    def _on_header(hdr: dict, meta: dict) -> None:
        jobs.put(("ltx", hdr, meta))

    def _on_file(key: str, path: Path) -> None:
        if key == "prompt.safetensors":
            try:
                phdr, _, _ = read_safetensors_header(path)
                if "video_encoding" in phdr:
                    prompt_shape_holder[0] = tuple(int(d) for d in phdr["video_encoding"]["shape"])
            except Exception:
                pass
        elif key == "detector-restore-b32-fp16.onnx" and not args.ltx_only and not detector_queued.is_set():
            detector_queued.set()
            jobs.put(("detector", path))
        elif key == "restorer.safetensors" and not args.ltx_only and not restorer_queued.is_set():
            restorer_queued.set()
            jobs.put(("restorer", path))
        elif key == "vae.safetensors" and not vae_queued.is_set():
            vae_queued.set()
            jobs.put(("vae", path))

    try:
        download_weights_fast(
            dest,
            version=ver,
            detector=det_name,
            repair=args.repair,
            ltx_only=args.ltx_only,
            on_file_ready=_on_file,
            on_transformer_header=_on_header,
        )
    finally:
        jobs.put(None)
        worker.join()

    if precompile_done:
        print("XLA precompile complete:", ", ".join(precompile_done))
    if precompile_errors:
        print("XLA precompile warnings:", "; ".join(precompile_errors), file=sys.stderr)
    return 0


def _cmd_benchmark_attention(args: argparse.Namespace) -> int:
    from tpu.benchmark_attention import benchmark_attention

    configure_xla_cache(args.xla_cache)
    report = benchmark_attention(
        frames=args.frames, height=args.height, width=args.width, heads=args.heads, runs=args.runs, backend=args.attention,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    configure_xla_cache(args.xla_cache)
    info = detect_tpu()
    dtype = preferred_compute_dtype(info)
    if min(args.frames, args.runs) <= 0:
        raise ValueError("frames and runs must be positive")
    wdir, ver = ensure_weights(Path(args.weights) if args.weights else None, args.model, ltx_only=True)

    import numpy as np

    print(f"Benchmarking kiyo-{ver} on {info.summary} (dtype={dtype}, quant={args.quant}, frames={args.frames})")
    if ver.startswith("ltx-"):
        from tpu.ltx_restorer import JaxLtxRestorer

        modes = ("w8a16", "w8a8") if args.quant == "both" else (args.quant,)
        clip = np.random.randint(0, 255, (args.frames, 512, 512, 3), dtype=np.uint8)
        vid_s = args.frames / 30.0
        reports = {}
        for mode in modes:
            t_load = time.time()
            ltx = JaxLtxRestorer(
                wdir, version=ver, quant_mode=mode, attention_backend=args.attention, dtype=dtype,
            )
            load_s = time.time() - t_load

            t_warm = time.time()
            _ = ltx.restore_canvas(clip)
            warm_s = time.time() - t_warm

            times = []
            for _ in range(args.runs):
                t1 = time.time()
                _ = ltx.restore_canvas(clip)
                times.append(time.time() - t1)
            avg_s = sum(times) / len(times)
            reports[mode] = {
                "device": info.summary,
                "model": f"kiyo-{ver}",
                "quant": mode,
                "attention": ltx.cfg.attention_backend,
                "frames": args.frames,
                "load_s": round(load_s, 2),
                "first_compile_s": round(warm_s, 2),
                "steady_clip_s": round(avg_s, 2),
                "sec_per_frame": round(avg_s / args.frames, 4),
                "clip_ratio_1_to_x": round(avg_s / vid_s, 2),
            }
            del ltx
            gc.collect()
        if len(modes) == 1:
            print(json.dumps(reports[modes[0]], indent=2))
        else:
            s16 = reports["w8a16"]["steady_clip_s"]
            s8 = reports["w8a8"]["steady_clip_s"]
            print(
                json.dumps(
                    {
                        "results": reports,
                        "w8a8_speedup": round(s16 / max(s8, 1e-6), 3),
                    },
                    indent=2,
                )
            )
    else:
        from tpu.basicvsrpp_jax import JaxVideoRestorer

        t_load = time.time()
        vsr = JaxVideoRestorer(wdir, dtype=dtype)
        load_s = time.time() - t_load
        clip = np.random.randint(0, 255, (args.frames, 256, 256, 3), dtype=np.uint8)

        t_warm = time.time()
        _ = vsr.restore_canvas(clip)
        warm_s = time.time() - t_warm

        times = []
        for _ in range(args.runs):
            t1 = time.time()
            _ = vsr.restore_canvas(clip)
            times.append(time.time() - t1)
        avg_s = sum(times) / len(times)
        vid_s = args.frames / 30.0
        print(
            json.dumps(
                {
                    "device": info.summary,
                    "model": f"kiyo-{ver}",
                    "frames": args.frames,
                    "load_s": round(load_s, 2),
                    "first_compile_s": round(warm_s, 2),
                    "steady_clip_s": round(avg_s, 2),
                    "sec_per_frame": round(avg_s / args.frames, 4),
                    "realtime_speedup": round(vid_s / avg_s, 2),
                },
                indent=2,
            )
        )
    return 0


def _cmd_restore(args: argparse.Namespace) -> int:
    det_name = select_detector(args.detector)
    src = Path(args.input)
    if not src.is_file():
        print(f"error: input file not found: {src}", file=sys.stderr)
        return 1
    dst = Path(args.output) if args.output else _default_output(src, args.model)

    cfg = TpuConfig(
        model=args.model,
        detector=det_name,
        quant_mode=args.quant,
        attention_backend=args.attention,
        detector_backend=args.detector_backend,
        ltx_min_size=args.ltx_min_size,
        ltx_strength=args.ltx_strength,
        full_frame=args.full_frame,
        sensitivity=args.sensitivity,
        threshold=args.threshold,
        max_pixels=(1920 * 1080) if args.max_1080p else None,
        max_fps=0.0 if args.keep_fps else None,
        codec=args.codec,
        qp=args.qp,
        encoder_preset=args.encoder_preset,
        bitrate_mbps=args.bitrate,
        xla_cache_dir=args.xla_cache,
        warm=not args.no_warm,
        start_s=args.start,
        duration_s=args.duration,
        ffmpeg=args.ffmpeg,
        vae_tile_frames=args.vae_tile_frames,
        smart_remux=args.smart_remux,
        scan_mode=args.scan_mode,
        scan_workers=args.scan_workers,
        scan_window_s=args.scan_window_s,
        lookahead_windows=args.lookahead_windows,
    )

    def _on_progress(ev: TpuProgressEvent) -> None:
        eta = f", ETA {ev.eta_s:.0f}s" if ev.eta_s is not None else ""
        print(f"[{ev.stage}] {ev.pct:5.1f}% ({ev.frames_done}/{ev.frames_total}{eta})", flush=True)

    res = restore_video(
        src,
        dst,
        weights_dir=args.weights,
        config=cfg,
        live_dir=args.live,
        patch=args.patch,
        progress=_on_progress,
    )
    print("\n=== TPU Restore Summary ===")
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tpu", description="kukkiri TPU/JAX video restoration CLI")
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = p.add_subparsers(dest="cmd", required=True)

    # check
    pc = sub.add_parser("check", help="Check TPU hardware, XLA cache, FFmpeg, and weights")
    pc.add_argument("--model", default="kiyo-ltx-v1.2", choices=MODELS)
    pc.add_argument(
        "--detector",
        default=None,
        choices=DETECTOR_NAMES,
        help=f"Restore detector version (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: original shipped detector)",
    )
    pc.add_argument("--weights", default=None)
    pc.add_argument("--xla-cache", default=None)
    pc.add_argument("--ffmpeg", default="ffmpeg")
    pc.set_defaults(func=_cmd_check)

    # download-weights
    pd = sub.add_parser("download-weights", help="Download and verify model weights from Hugging Face")
    pd.add_argument("folder", nargs="?", default=None)
    pd.add_argument("--model", default="kiyo-ltx-v1.2", choices=MODELS)
    pd.add_argument(
        "--detector",
        default=None,
        choices=DETECTOR_NAMES,
        help=f"Restore detector version (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: original shipped detector)",
    )
    pd.add_argument("--repair", action="store_true")
    pd.add_argument("--ltx-only", action="store_true", help="Download only LTX transformer/VAE/prompt/LoRA files")
    pd.add_argument("--xla-cache", default=None, help="Persistent XLA cache directory for overlapped precompilation")
    pd.add_argument(
        "--precompile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Overlap XLA precompilation with weight download (default: auto-enabled on TPU)",
    )
    pd.add_argument(
        "--precompile-buckets",
        default="97",
        help="Comma-separated frame buckets to precompile, or 'all' (recommended for videos with short tracks to avoid mid-run DiT compiles)",
    )
    pd.add_argument("--quant", default="w8a16", choices=("w8a16", "w8a8"), help="Quantization mode to precompile")
    pd.add_argument("--attention", default="auto", choices=("auto", "pallas", "flash", "jax"), help="Attention backend to precompile")
    pd.set_defaults(func=_cmd_download)

    # benchmark
    pa = sub.add_parser("benchmark-attention", help="Check and time LTX kernels without model weights")
    pa.add_argument("--attention", default="auto", choices=("auto", "pallas", "flash", "jax", "all"))
    pa.add_argument("--frames", type=int, default=97)
    pa.add_argument("--height", type=int, default=512)
    pa.add_argument("--width", type=int, default=512)
    pa.add_argument("--heads", type=int, default=32)
    pa.add_argument("--runs", type=int, default=3)
    pa.add_argument("--xla-cache", default=None)
    pa.set_defaults(func=_cmd_benchmark_attention)

    pb = sub.add_parser("benchmark", help="Benchmark compiled TPU steady-state throughput")
    pb.add_argument("--model", default="kiyo-ltx-v1.2", choices=MODELS)
    pb.add_argument("--weights", default=None)
    pb.add_argument("--quant", default="w8a16", choices=("w8a16", "w8a8", "both"))
    pb.add_argument("--attention", default="auto", choices=("auto", "pallas", "flash", "jax"), help="LTX attention backend")
    pb.add_argument("--frames", type=int, default=97)
    pb.add_argument("--runs", type=int, default=3)
    pb.add_argument("--xla-cache", default=None)
    pb.set_defaults(func=_cmd_benchmark)

    # restore
    pr = sub.add_parser("restore", help="Restore mosaic-censored video on Google TPU")
    pr.add_argument("input", help="Input video file")
    pr.add_argument("-o", "--output", default=None, help="Output video path (.mp4 or .mkv)")
    pr.add_argument("--model", default="kiyo-ltx-v1.2", choices=MODELS)
    pr.add_argument(
        "--detector",
        default=None,
        choices=DETECTOR_NAMES,
        help=f"Restore detector version (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: original shipped detector)",
    )
    pr.add_argument("--weights", default=None, help="Weights directory")
    pr.add_argument("--quant", default="w8a16", choices=("w8a16", "w8a8"), help="LTX INT8 linear mode on TPU")
    pr.add_argument("--attention", default="auto", choices=("auto", "pallas", "flash", "jax"), help="LTX attention backend")
    pr.add_argument("--detector-backend", default="auto", choices=("auto", "jax", "ort"))
    pr.add_argument("--sensitivity", default="normal", choices=("low", "normal", "high"))
    pr.add_argument("--threshold", type=float, default=None)
    pr.add_argument("--ltx-strength", type=float, default=1.0)
    pr.add_argument("--ltx-min-size", type=float, default=0.09, help="Min mosaic height ratio routed to LTX (0=all LTX)")
    pr.add_argument("--full-frame", action="store_true", help="Redraw entire frame with LTX")
    pr.add_argument("--max-1080p", action="store_true", help="Downscale videos larger than 1080p")
    pr.add_argument("--keep-fps", action="store_true", help="Do not decimate >30fps videos to 30fps for LTX")
    pr.add_argument("--start", type=_parse_seconds, default=None, help="Start time (seconds, mm:ss, or hh:mm:ss)")
    pr.add_argument("--duration", type=_parse_seconds, default=None, help="Duration to restore")
    pr.add_argument("--codec", default="h264", choices=("h264", "hevc"))
    pr.add_argument("--qp", type=int, default=14)
    pr.add_argument("--encoder-preset", default="veryfast", help="FFmpeg libx264/libx265 preset")
    pr.add_argument("--bitrate", type=float, default=None, help="Target max bitrate in Mbps")
    pr.add_argument("--live", default=None, help="Directory for live HLS streaming while restoring")
    pr.add_argument("--patch", default=None, help="Also write a .kpatch delta file")
    pr.add_argument("--vae-tile-frames", type=int, default=0, help="Enable temporal VAE tiling above N frames (0=off)")
    pr.add_argument("--xla-cache", default=None, help="Persistent XLA compilation cache directory")
    pr.add_argument("--no-warm", action="store_true", help="Skip upfront XLA warmup before decoding")
    pr.add_argument(
        "--smart-remux",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass-1 384x384 fast scan + lossless GOP stream-copy for clean segments (default: on)",
    )
    pr.add_argument(
        "--scan-mode",
        default="all-first",
        choices=("all-first", "windowed"),
        help="Smart Remux scan strategy: 'all-first' scans full video then unloads detector for zero-lock LTX (default); 'windowed' overlaps S1 scan with S3",
    )
    pr.add_argument(
        "--scan-workers",
        type=int,
        default=0,
        help="Parallel FFmpeg 384x384 decoders for fast scan (0=auto: 4-6 in all-first, 2-3 burst in windowed)",
    )
    pr.add_argument(
        "--scan-window-s",
        type=float,
        default=120.0,
        help="Lookahead scan window duration in seconds (windowed mode, default: 120s)",
    )
    pr.add_argument(
        "--lookahead-windows",
        type=int,
        default=2,
        help="Pause background S1 scan once this many windows are queued ahead (windowed mode, default: 2)",
    )
    pr.add_argument("--ffmpeg", default="ffmpeg")
    pr.set_defaults(func=_cmd_restore)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
