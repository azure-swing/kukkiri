from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

from kukkiri.device import Device, env_problem, half_broken, pick, rocm, use_discrete_amd_gpu
from kukkiri.errors import Explained, FFmpegError, NotEnoughDisk
from kukkiri.tools import tool
from kukkiri.weights import DEFAULT_DETECTOR, DETECTOR_NAMES, MODELS


VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".ts", ".m2ts", ".mpg", ".mpeg", ".m4v", ".webm", ".flv"}
LTX_MIN_SIZE_PCT = 9.0
SENSITIVITY = {"normal": 1.0, "high": 0.6, "low": 1.4}
RESTORE_SENSITIVITY = {**SENSITIVITY, "high": 0.8}
QUALITY = {"same": 1.0, "smaller": 0.7, "higher": 1.5}
ADD_MOSAIC_THRESHOLD = 0.25
LTX_MIN_VRAM_GB = 7.5
LTX_SMALL_MIN_VRAM_GB = 5.5
LTX_VR_MIN_VRAM_GB = 30
OUTPUT_TAG = ".kukkiri"


def collect_videos(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            found = (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
            out += sorted(f for f in found if OUTPUT_TAG not in f.stem and not any(
                q.name.endswith(".kukkiri-job") for q in f.parents))
        else:
            out.append(p)
    return out


def _seconds(text: str) -> float:
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def _percent(text: str) -> float:
    import argparse

    try:
        v = float(text)
    except ValueError:
        v = float("nan")
    if not 0 <= v <= 100:
        raise argparse.ArgumentTypeError(f"not a percentage from 0 to 100: {text}")
    return v


def _strength(text: str) -> float:
    import argparse

    try:
        v = float(text)
    except ValueError:
        v = float("nan")
    if not 0 <= v < float("inf"):
        raise argparse.ArgumentTypeError(f"not a number of 0 or more: {text}")
    return round(v, 2)


def _positive(text: str) -> float:
    import argparse

    try:
        v = float(text)
    except ValueError:
        v = 0.0
    if not 0 < v < 10_000:
        raise argparse.ArgumentTypeError(f"not a number between 0 and 10000: {text}")
    return v


def _windows_nvidia_adapters() -> list[tuple[str, float]] | None:
    import json
    import subprocess

    cmd = "Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion | ConvertTo-Json"
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=20)
        rows = json.loads(out.stdout)
    except Exception:
        return None
    found = []
    for r in [rows] if isinstance(rows, dict) else rows:
        if "nvidia" in (r.get("Name") or "").lower():
            digits = (r.get("DriverVersion") or "").replace(".", "")[-5:]
            found.append((r["Name"], int(digits) / 100 if digits.isdigit() else 0.0))
    return found


_NOT_SHOWN = {"input", "output", "model", "weights", "ffmpeg", "verbose", "cmd", "live"}


def _options(args) -> str:
    out = []
    for k, v in sorted(vars(args).items()):
        if k in _NOT_SHOWN or k.startswith("_"):
            continue
        name = k.replace("_", "-")
        if isinstance(v, bool):
            out.append(f"{name}={'on' if v else 'off'}")
        elif v is None:
            out.append(f"{name}=auto")
        elif not ("/" in str(v) or "\\" in str(v)):
            out.append(f"{name}={v:g}" if isinstance(v, float) else f"{name}={v}")
    return " ".join(out)


def _setup_line(model: str, args=None) -> str:
    import platform

    import torch

    from kukkiri import __version__

    parts = [f"kukkiri {__version__}", model, platform.platform(), f"Python {platform.python_version()}",
             "app install" if (Path(sys.prefix) / "kukkiri.cmd").exists() else
             "Docker" if Path("/.dockerenv").exists() else "own Python install",
             f"torch {torch.__version__}"]
    parts.append(_package_versions())
    if pick() is Device.CUDA:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            parts.append(f"GPU {i} {p.name} {p.total_memory / 2**30:.1f} GB (sm{p.major}{p.minor})")
        driver = None if rocm() else _nvidia_driver()
        if driver:
            parts.append(f"driver {driver}")
        if rocm():
            parts.append(f"ROCm {torch.version.hip}")
    ram = _ram_gb()
    if ram:
        parts.append(f"{ram:.0f} GB RAM")
    if pick() is Device.CUDA and half_broken():
        parts.append("kiyo in full precision (half precision gives black areas on this GPU)")
    knobs = [f"{k}=" + ("<path>" if "/" in v or "\\" in v else v)
             for k, v in sorted(os.environ.items()) if k.startswith("KUKKIRI_") and k != "KUKKIRI_COORDINATOR_PID"]
    alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")
    if alloc:
        knobs.append(f"PYTORCH_CUDA_ALLOC_CONF={alloc}")
    if knobs:
        parts.append("settings " + " ".join(knobs))
    options = _options(args) if args is not None else ""
    if options:
        parts.append("options " + options)
    return "setup: " + ", ".join(parts)


def _package_versions() -> str:
    import json
    from importlib import metadata

    out = []
    for name in ("tensorrt", "tensorrt-cu13", "tensorrt-cu12", "torch-tensorrt", "torchvision", "triton", "triton-windows",
                 "ltx-core", "ltx-pipelines", "transformers", "PyNvVideoCodec", "av", "numpy", "rfdetr"):
        try:
            v = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        try:
            url = json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}").get("url", "")
            commit = next((p for p in url.replace(".zip", "/").replace("#", "/").split("/") if len(p) == 40), "")
            v += f"@{commit[:8]}" if commit else ""
        except (OSError, ValueError):
            pass
        out.append(f"{name} {v}")
    return "packages " + " ".join(out)


APP_DEFAULT_MODEL = "kiyo-ltx-v1.2"


def default_model(vr: bool, gb: float, models: list[str] = MODELS) -> str:
    return APP_DEFAULT_MODEL if not vr and APP_DEFAULT_MODEL in models and gb >= LTX_MIN_VRAM_GB else models[0]


def _custom_model(args):
    from kukkiri import custom
    from kukkiri.device import nvidia

    if not Path(args.model).is_dir():
        raise ValueError(f"unknown model {args.model!r}: choose one of {', '.join(MODELS)}, or give the folder of a custom model")
    try:
        found = custom.find(args.model)
    except custom.Unfit as e:
        raise ValueError(f"{args.model}: {e}") from None
    if found.lora is not None:
        return found, custom.lora_model()
    import torch

    gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if nvidia() else 0.0
    return found, default_model(bool(getattr(args, "vr", None)), gb)


def _custom_check_command(args) -> int:
    import json

    from kukkiri import custom
    from kukkiri.weights import default_dir, version_of

    try:
        found, version = custom.find(args.folder), version_of(args.model)
        custom.check(found, Path(args.weights) if args.weights else default_dir(version), version)
    except custom.Unfit as e:
        print(json.dumps({"error": e.key, "args": e.fields}))
        return 1
    print(json.dumps({"detector": found.detector and found.detector.name, "lora": found.lora and found.lora.name}))
    return 0


def ltx_min_vram_gb() -> float:
    import torch

    return LTX_MIN_VRAM_GB if rocm() or torch.cuda.get_device_capability(0)[0] < 8 else LTX_SMALL_MIN_VRAM_GB


def _ltx_mode_line(src: Path, cfg) -> str:
    from kukkiri.remaster import _above_1080p, _ltx_map_blocks, _ltx_resident_blocks, _ltx_low_memory, _ltx_staged
    from kukkiri.video_io import probe

    try:
        big = _above_1080p(probe(src), cfg)
    except Exception:
        big = False
    if _ltx_staged(big):
        return ("kiyo-ltx in passes (detect, LTX, then kiyo)" + (", model blocks read from the model file" if _ltx_map_blocks() else "")
                + (", in smaller steps for a 6 GB GPU" if _ltx_low_memory() else ""))
    keep = _ltx_resident_blocks()
    return "kiyo-ltx in one pass, " + ("the whole model on the GPU" if keep is None else
                                       f"{keep} of 48 model blocks on the GPU, the rest streamed from RAM")


def _input_line(src: Path, dst: Path) -> str:
    import shutil

    from kukkiri.video_io import probe

    try:
        i = probe(src)
        parts = [f"{i['width']}x{i['height']}", f"{i['fps']:.3f} fps", f"{i['video_duration']:.0f} s",
                 f"{i['nb_frames']} frames", f"{i['bit_rate'] / 1e6:.1f} Mbps", f"{src.stat().st_size / 2**30:.2f} GB"]
        parts += [f"pixel shape {i['sar'][0]}:{i['sar'][1]}"] if i["sar"] else []
        parts += [f"rotated {i['rotation']:g}"] if i["rotation"] else []
    except Exception as e:
        parts = [f"not readable here: {str(e)[:150]}"]
    for name, where in (("temp", Path(tempfile.gettempdir())), ("output", dst.parent)):
        try:
            parts.append(f"{shutil.disk_usage(where).free / 2**30:.0f} GB free on the {name} drive")
        except OSError:
            pass
    return f"input: {src.suffix.lower() or 'no extension'} file, " + ", ".join(parts)


def _nvidia_driver() -> str | None:
    import ctypes

    try:
        nvml = ctypes.WinDLL("nvml.dll") if sys.platform == "win32" else ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            return None
        buf = ctypes.create_string_buffer(96)
        ok = nvml.nvmlSystemGetDriverVersion(buf, 96) == 0
        nvml.nvmlShutdown()
        return buf.value.decode() if ok else None
    except (OSError, AttributeError):
        return None


def _ram_gb() -> float | None:
    if sys.platform == "win32":
        from kukkiri.remaster import _windows_ram_gb

        return _windows_ram_gb()
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def _gpu_problem() -> str | None:
    import torch

    if pick() is not Device.CUDA:
        return None
    if rocm():
        return None if torch.cuda.is_available() else "no usable AMD GPU found (ROCm). Check that ROCm sees it: rocminfo"
    if not torch.cuda.is_available():
        need = "kukkiri needs an NVIDIA GTX 16-series / RTX 20-series or newer GPU and driver 580 or newer."
        found = _windows_nvidia_adapters() if sys.platform == "win32" else None
        if found == []:
            return f"no NVIDIA GPU found. {need}"
        if found:
            name, version = found[0]
            update = " Newer drivers: nvidia.com/drivers" if version < 580 else ""
            return f"found {name} with driver {version:.2f}, which kukkiri cannot use. {need}{update}"
        return "no usable NVIDIA GPU found. kukkiri needs an NVIDIA GPU and driver 580 or newer."
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (7, 5):
        return (f"{torch.cuda.get_device_name()} (compute capability {major}.{minor}) is not supported. "
                "kukkiri needs an NVIDIA GTX 16-series / RTX 20-series or newer GPU.")
    return None


MAC_LTX_MIN_GB = 36


def _restore(args) -> int:
    problem = _gpu_problem()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 1
    from kukkiri.weights import default_dir, download, missing, version_of

    found = None
    try:
        version = version_of(args.model)
    except ValueError:
        try:
            found, model = _custom_model(args)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        version = version_of(model)
    args.model = f"kiyo-{version}"
    from kukkiri.weights import is_ltx

    if pick() is not Device.CUDA and (is_ltx(version) and pick() is not Device.MPS or getattr(args, "vr", None)):
        print(f"error: {'VR' if getattr(args, 'vr', None) else args.model} needs an NVIDIA or AMD GPU for now; use {MODELS[0]} "
              "without --vr on this machine", file=sys.stderr)
        return 1
    if is_ltx(version) and pick() is Device.MPS:
        installed = _ram_gb()
        if installed is not None and 0 < installed < MAC_LTX_MIN_GB:
            print(f"error: {args.model} on a Mac needs {MAC_LTX_MIN_GB} GB of memory (this one has {installed:.0f} GB); "
                  f"use {MODELS[0]} instead", file=sys.stderr)
            return 1
        if args.full_frame:
            print("error: --full-frame does not work on a Mac yet", file=sys.stderr)
            return 1
        print(f"note: {args.model} on Apple Silicon is experimental and slow (about 1 restored frame a second)", file=sys.stderr)
    if is_ltx(version) and pick() is Device.CUDA:
        import torch

        gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gb < ltx_min_vram_gb():
            print(f"error: {args.model} needs a GPU with at least {ltx_min_vram_gb()} GB of memory ({torch.cuda.get_device_name()}"
                  f" has {gb:.0f} GB); use {MODELS[0]} instead", file=sys.stderr)
            return 1
        if getattr(args, "vr", None) and gb < LTX_VR_MIN_VRAM_GB:
            print(f"error: VR with {args.model} needs a GPU with at least {LTX_VR_MIN_VRAM_GB} GB of memory "
                  f"({torch.cuda.get_device_name()} has {gb:.0f} GB: two 4K eyes do not fit next to the model yet); "
                  f"restore VR with {MODELS[0]} instead", file=sys.stderr)
            return 1
    if args.full_frame and (not is_ltx(version) or getattr(args, "vr", None)):
        print("error: --full-frame needs a kiyo-ltx model, and does not work with --vr", file=sys.stderr)
        return 1
    if _live_problem(args):
        print(f"error: {_live_problem(args)}", file=sys.stderr)
        return 1
    if _patch_problem(args):
        print(f"error: {_patch_problem(args)}", file=sys.stderr)
        return 1
    if getattr(args, "low_ram", False):
        os.environ["KUKKIRI_LOW_RAM"] = "1"
    from kukkiri import limits

    for flag, env, low in (("gpu_memory", limits.GPU_MEMORY_ENV, limits.MIN_GPU_MEMORY_GB),
                           ("ram", limits.RAM_ENV, limits.MIN_RAM_GB), ("gpu_time", limits.GPU_TIME_ENV, limits.MIN_GPU_TIME)):
        value = getattr(args, flag, None)
        if value is not None:
            if value < low or (flag == "gpu_time" and value > 100):
                print(f"error: --{flag.replace('_', '-')} must be {low:g} or more" + (" and at most 100" if flag == "gpu_time" else ""),
                      file=sys.stderr)
                return 1
            os.environ[env] = f"{value:g}"
    limits.apply()
    print(_setup_line(args.model, args), file=sys.stderr)
    from kukkiri.remaster import sweep_stale_work

    sweep_stale_work()
    weights = Path(args.weights) if args.weights else default_dir(version)
    if found is not None:
        from kukkiri import custom

        try:
            custom.check(found, weights, version)
        except custom.Unfit as e:
            print(f"error: {found.folder}: {e}", file=sys.stderr)
            return 1
    if missing(weights, version):
        print(f"getting the {args.model} model weights ready in {weights}", file=sys.stderr)
        try:
            download(weights, log=lambda m: print(m, file=sys.stderr), version=version)
        except Exception as e:
            print(f"error: could not download the weights: {e}", file=sys.stderr)
            return 1
    args.weights = str(weights)
    if found is not None:
        from kukkiri.weights import file_id

        try:
            custom.check(found, weights, version)
        except custom.Unfit as e:
            print(f"error: {found.folder}: {e}", file=sys.stderr)
            return 1
        args.custom_lora, args.custom_detector = (p and str(p) for p in (found.lora, found.detector))
        if found.detector is not None and getattr(args, "vr", None):
            print("note: VR finds mosaics with its own detector; the custom detector is not used", file=sys.stderr)
            args.custom_detector = None
        files = [f"{'LoRA' if p == args.custom_lora else 'detector'} {Path(p).name} ({file_id(p) if p == args.custom_lora else custom.detector_digest(p)[:8]})" for p in (args.custom_lora, args.custom_detector) if p]
        print(f"custom model {found.folder.name}: restoring with {args.model}" + "".join(f", {f}" for f in files)
              + (" in place of its own" if files else ""), file=sys.stderr)
    strength = getattr(args, "ltx_strength", None)
    if strength not in (None, 1.0) and not is_ltx(version):
        print(f"note: --ltx-strength applies to kiyo-ltx only; ignored with {args.model}", file=sys.stderr)
        args.ltx_strength = strength = 1.0
    from kukkiri.weights import has_adapter

    if strength is not None and strength != 1.0 and is_ltx(version) and not has_adapter(version):
        from kukkiri.weights import LORAS, fetch_lora

        if version not in LORAS:
            print(f"error: --ltx-strength is not available for {args.model}", file=sys.stderr)
            return 1
        try:
            fetch_lora(weights, version, log=lambda m: print(m, file=sys.stderr))
        except Exception as e:
            print(f"error: could not download the kiyo-ltx adapter: {e}", file=sys.stderr)
            return 1
    if getattr(args, "vr", None):
        from kukkiri.weights import VR_VERSION, vr_dir, vr_missing

        if vr_missing(weights):
            print(f"getting the VR detector ready in {vr_dir(weights)}", file=sys.stderr)
            try:
                download(vr_dir(weights), log=lambda m: print(m, file=sys.stderr), version=VR_VERSION,
                         roots=(vr_dir(weights), weights))
            except Exception as e:
                print(f"error: could not download the VR detector: {e}", file=sys.stderr)
                return 1
    videos = collect_videos(args.input)
    if not videos:
        print("error: no videos found", file=sys.stderr)
        return 1
    from kukkiri import health

    health.hide_names(v.stem for v in videos)
    health.hide_names({str(v.parent.resolve()) for v in videos} | ({str(Path(args.output).resolve())} if args.output else set()),
                      "folder")
    if len(args.input) == 1 and len(videos) == 1 and not Path(args.input[0]).is_dir():
        src = videos[0]
        out = args.output
        if out and (Path(out).is_dir() or out.endswith(("/", "\\"))):
            Path(out).mkdir(parents=True, exist_ok=True)
            dst = Path(out) / f"{src.stem}{_tag(args)}.mp4"
        else:
            dst = Path(out) if out else src.with_name(f"{src.stem}{_tag(args)}.mp4")
        try:
            return (_add_mosaic_one if args.cmd == "add-mosaic" else _restore_one)(src, dst, args)
        except (FFmpegError, MemoryError, NotEnoughDisk, Explained) as e:
            from kukkiri.health import log_hint

            print(f"failed: {src}: {e or 'out of memory'}{log_hint()}", file=sys.stderr)
            return 1
    outdir = Path(args.output) if args.output else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
    results, used = {}, set()
    for i, src in enumerate(videos, 1):
        dst = (outdir or src.parent) / f"{src.stem}{_tag(args)}.mp4"
        n = 2
        while dst in used:
            dst = dst.with_name(f"{src.stem}{_tag(args)} ({n}).mp4")
            n += 1
        used.add(dst)
        print(f"[{i}/{len(videos)}] {src}", file=sys.stderr)
        try:
            one = _add_mosaic_one if args.cmd == "add-mosaic" else _restore_one
            results[src] = "restored" if one(src, dst, args) == 0 else "declined"
        except Exception as e:
            print(f"\nfailed: {src}: {e if isinstance(e, (MemoryError, NotEnoughDisk, Explained)) else repr(e)}", file=sys.stderr)
            results[src] = "failed"
    counts = {k: sum(v == k for v in results.values()) for k in ("restored", "declined", "failed")}
    if args.cmd == "add-mosaic":
        print(f"batch done: {counts['restored']} mosaicked, {counts['failed']} failed", file=sys.stderr)
    else:
        print(f"batch done: {counts['restored']} restored, {counts['declined']} declined, {counts['failed']} failed",
              file=sys.stderr)
    for src, r in results.items():
        if r != "restored":
            print(f"  {r}: {src}", file=sys.stderr)
    return 1 if counts["failed"] else 0


def _subtitle_source(src: Path, dst: Path, section: bool = False) -> Path | None:
    from kukkiri.video_io import subtitle_codecs, subtitle_options

    codecs = subtitle_codecs(src)
    if not codecs:
        return None
    if section:
        print("subtitles are not kept when only a section is restored", file=sys.stderr)
        return None
    left = subtitle_options(codecs, dst, 1)[1]
    if left:
        print(f"{left} of {len(codecs)} subtitle tracks not kept (image subtitles and other formats mp4 cannot hold): "
              "name the output .mkv (-o) to keep them", file=sys.stderr)
    return src if left < len(codecs) else None


def _live_problem(args) -> str | None:
    if not getattr(args, "live", None):
        return None
    if len(args.input) != 1 or Path(args.input[0]).is_dir():
        return "--live takes one video: its folder holds one live stream"
    if Path(args.live).is_file():
        return f"--live {args.live}: that is a file, not a folder"
    return None


def _patch_problem(args) -> str | None:
    if not getattr(args, "patch", False):
        return None
    no = [flag for flag, on in (("--start / --duration", args.start or args.duration), ("--vr", getattr(args, "vr", None)),
                                ("--full-frame", args.full_frame), ("--gpus", getattr(args, "gpus", None)),
                                ("--max-1080p", args.max_1080p)) if on]
    return f"--patch does not work with {', '.join(no)} yet" if no else None


def _made_with(meta: dict) -> str:
    from kukkiri.mux import settings_text

    return "made with " + settings_text(meta)


def _patch_info(file: Path) -> int:
    from kukkiri import patch

    if not file.is_file():
        print(f"error: {file} was not found", file=sys.stderr)
        return 1
    try:
        meta = patch.read_patch(file)[0]
    except (Explained, FFmpegError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    src = meta.get("source") or {}
    print(_made_with(meta) + f" (kukkiri {meta.get('kukkiri', '?')})")
    print(f"for the original: {src.get('width')}x{src.get('height')}, {src.get('fps')} fps, {src.get('frames')} frames, "
          f"{src.get('duration')} s, {(src.get('size') or 0) / 1e6:.0f} MB")
    return 0


def _apply(args) -> int:
    import time

    from kukkiri import patch

    if args.info:
        return _patch_info(Path(args.patch or args.original))
    if not args.patch:
        print("error: give the original video and the patch file (or --info and a patch file)", file=sys.stderr)
        return 1
    original, file = Path(args.original), Path(args.patch)
    dst = Path(args.output) if args.output else patch.applied_path(file)
    for path in (original, file):
        if not path.is_file():
            print(f"error: {path} was not found", file=sys.stderr)
            return 1
    if dst.exists() and (not args.output or dst.resolve() in (original.resolve(), file.resolve())):
        print(f"error: {dst} already exists: name the output with -o", file=sys.stderr)
        return 1
    t0 = time.time()
    try:
        print(_made_with(patch.read_patch(file)[0]), file=sys.stderr)
        n = patch.apply(original, file, dst, ffmpeg=args.ffmpeg, subtitles=_subtitle_source(original, dst),
                        progress=lambda k, n: k % 30 == 0 and print(f"\rapply: {100 * k / n:5.1f}%   ", end="",
                                                                    file=sys.stderr, flush=True))
    except (Explained, FFmpegError, OSError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    print(f"\ndone: {dst} ({n} frames, {time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


def _tag(args) -> str:
    if args.cmd == "add-mosaic":
        return f"{OUTPUT_TAG}-mosaic"
    tag = f"{OUTPUT_TAG}-{args.model}"
    if args.start or args.duration:
        tag += "." + "_".join(t.replace(":", "-") for t in (args.start or "0", args.duration) if t)
    return tag


def _add_mosaic_one(src: Path, dst: Path, args) -> int:
    import time

    from kukkiri.add_mosaic import add_mosaic

    if getattr(args, "_detector", None) is None:
        from kukkiri.detector import CensorDetector, RFDETRSize
        from kukkiri.weights import detector_checkpoint, detector_size, version_of

        threshold = args.threshold if args.threshold is not None else ADD_MOSAIC_THRESHOLD * SENSITIVITY[args.sensitivity]
        args._detector = CensorDetector(detector_checkpoint(Path(args.weights)), threshold=threshold, device=pick().value,
                                        size=RFDETRSize(detector_size(version_of(args.model))))
    _subtitle_source(src, dst)
    t0 = time.time()
    done, n = add_mosaic(src, dst, args._detector, block=args.block, ffmpeg=args.ffmpeg,
                     progress=lambda pct: print(f"\rmosaic: {pct:5.1f}%   ", end="", file=sys.stderr, flush=True))
    print(f"\ndone: {dst} ({done} of {n} frames mosaicked, {time.time() - t0:.0f} s)", file=sys.stderr)
    return 0


def _restore_one(src: Path, dst: Path, args) -> int:
    import time

    from kukkiri.errors import AlreadyRemasteredError, NotRemasterableError
    from kukkiri.gate import scan_keyframes
    from kukkiri.remaster import remaster
    from kukkiri.video_io import cut_section
    from kukkiri.weights import detector_checkpoint

    weights = Path(args.weights)
    if args.start or args.duration:
        with tempfile.TemporaryDirectory(prefix="kukkiri_cut_", ignore_cleanup_errors=True) as tmp:
            start, duration = _seconds(args.start or "0"), _seconds(args.duration) if args.duration else None
            until = f"+ {args.duration}" if args.duration else "to the end"
            print(f"cutting {args.start or '0'} {until}", file=sys.stderr)
            began = time.monotonic()

            def progress(done: float) -> None:
                left = (time.monotonic() - began) * (1 - done) / done / 60 if done else 0
                eta = f", {left:.1f} min left" if left >= 0.1 else ""
                print(f"\rcut: {done * 100:5.1f}%{eta}   ", end="", file=sys.stderr, flush=True)

            section, begins = cut_section(src, Path(tmp) / "section.mp4", start, duration, ffmpeg=args.ffmpeg,
                                          progress=progress)
            print(file=sys.stderr)
            if start - begins > 0.05:
                at = round(begins, 1)
                clock = f"{int(at // 3600)}:{int(at // 60 % 60):02d}" if at >= 3600 else f"{int(at // 60)}"
                print(f"the section starts at {clock}:{at % 60:04.1f}, the keyframe before {args.start}", file=sys.stderr)
                duration = round(duration + start - begins, 3) if duration else None
            return _run_remaster(remaster, section, dst, weights, args, original=src, section=(begins, duration))
    if not args.skip_check and not args.full_frame:
        from kukkiri.weights import detector_size, version_of

        scan = scan_keyframes(src, detector_checkpoint(weights), ffmpeg=args.ffmpeg, size=detector_size(version_of(args.model)))
        print(f"check: mosaic on {scan.mosaic_frac:.1%} of keyframes, uncensored on {scan.genital_frac:.1%}"
              f" ({scan.keyframes} keyframes, {scan.seconds:.0f} s)", file=sys.stderr)
        if not scan.restorable:
            err = scan.error(scan.reason)
            kind = "already uncensored or restored" if isinstance(err, AlreadyRemasteredError) else "nothing to restore"
            assert isinstance(err, (AlreadyRemasteredError, NotRemasterableError))
            print(f"skipped: {kind} ({scan.reason}). Use --skip-check to restore anyway.", file=sys.stderr)
            return 2
    return _run_remaster(remaster, src, dst, weights, args)


def _fit_codec(src: Path, cfg):
    from dataclasses import replace

    from kukkiri.remaster import ENCODE_MAX_SIDE, _output_size
    from kukkiri.video_io import probe

    if cfg.codec != "h264":
        return cfg
    info = probe(src)
    h, w = int(info.get("height") or 0), int(info.get("width") or 0)
    size = None if cfg.vr else _output_size(h, w, cfg.max_pixels)
    if max(size or (h, w)) <= ENCODE_MAX_SIDE:
        return cfg
    print(f"{w}x{h} is larger than H.264 allows (4096 a side): encoding as HEVC", file=sys.stderr)
    return replace(cfg, codec="hevc", codec_fitted=True)


def _run_remaster(remaster, src: Path, dst: Path, weights: Path, args, original: Path | None = None,
                  section: tuple | None = None) -> int:
    import time

    print(_input_line(Path(original or src), Path(dst)) + (f", section {section[0]:g} s + {section[1] or 'to the end'}"
                                                          if section else ""), file=sys.stderr)

    recent = {}
    first = []

    def progress(ev):
        from kukkiri.split import ETA_WINDOW_S

        eta = f", {ev.eta_s / 60:.1f} min left" if (ev.eta_s or 0) > 0 else ""
        now, seen = time.monotonic(), recent.setdefault(ev.stage, [])
        if seen and ev.frames_done < seen[-1][1]:
            seen.clear()
        seen.append((now, ev.frames_done))
        while now - seen[0][0] > ETA_WINDOW_S:
            seen.pop(0)
        dt = now - seen[0][0]
        fps = f", {(ev.frames_done - seen[0][1]) / dt:.0f} fps" if ev.stage == "remaster" and dt > 2 else ""
        if ev.stage != "preparing" and not first:
            first.append(now)
        print(f"\r{ev.stage}: {ev.pct:5.1f}%{eta}{fps}   ", end="", file=sys.stderr, flush=True)

    from kukkiri.remaster import RemasterConfig

    from kukkiri.weights import detector_size, is_ltx, version_of

    version = version_of(args.model)
    small = not args.max_1080p and _small_gpus(args)
    if small:
        print("videos above 1080p are restored at 1080p on GPUs under 8 GB", file=sys.stderr)
    cfg = RemasterConfig(detector_size=detector_size(version),
                         max_pixels=1920 * 1088 if args.max_1080p or small else None,
                         threshold_scale=(SENSITIVITY if getattr(args, "vr", None) else RESTORE_SENSITIVITY)[args.sensitivity],
                         sensitivity=args.sensitivity,
                         ltx=is_ltx(version), version=version, max_fps=0.0 if args.keep_fps else None, vr=getattr(args, "vr", None),
                         vr_lens=getattr(args, "vr_lens", "equirect"), full_frame=args.full_frame, codec=args.codec,
                         bitrate_factor=QUALITY[getattr(args, "quality", "same")], bitrate=getattr(args, "bitrate", None),
                         ltx_strength=1.0 if getattr(args, "ltx_strength", None) is None else args.ltx_strength,
                         custom_lora=getattr(args, "custom_lora", None), custom_detector=getattr(args, "custom_detector", None),
                         ltx_min_size=getattr(args, "ltx_min_size", LTX_MIN_SIZE_PCT) / 100)
    cfg = _fit_codec(Path(src), cfg)
    if cfg.ltx and not cfg.full_frame and pick() is Device.CUDA:
        print(_ltx_mode_line(Path(src), cfg), file=sys.stderr)
    existed = Path(dst).exists()
    gpus = _split_gpus(args, src, dst, cfg)
    if gpus:
        from functools import partial

        from kukkiri.remaster import _free_previous_models
        from kukkiri.split import remaster_split

        _free_previous_models()
        minutes = PASSES_PART_MIN if _ltx_in_passes(src, cfg) else SPLIT_PART_MIN
        minutes = float(os.environ.get("KUKKIRI_SPLIT_MINUTES", minutes))
        remaster = partial(remaster_split, gpus=gpus, part_minutes=minutes, original=original, section=section,
                           restart=getattr(args, "restart", False))
    from kukkiri.mux import partial_path

    subtitles = _subtitle_source(Path(original or src), Path(dst), section=bool(section))
    print(f"watch it while it restores: open {partial_path(dst)} in VLC once it appears", file=sys.stderr)
    _RAN[0] = True
    extra = {}
    if getattr(args, "live", None):
        extra["live_dir"] = Path(args.live)
        print(f"live stream: {extra['live_dir'] / 'index.m3u8'} (HLS), from the first seconds restored", file=sys.stderr)
    if getattr(args, "patch", False):
        from kukkiri.patch import patch_path

        extra["patch"] = patch_path(Path(dst))
        if extra["patch"].resolve() in (Path(original or src).resolve(), Path(dst).resolve()):
            raise Explained(f"the patch file would be written over {extra['patch'].name}, the video itself: give the output "
                            "another name (-o)")
    started = time.monotonic()
    try:
        r = remaster(src, dst, weights, config=cfg, threshold=args.threshold, ffmpeg=args.ffmpeg, progress=progress,
                     subtitles=subtitles, **extra)
    except BaseException as e:
        from kukkiri.split import JobBusy

        if isinstance(e, JobBusy):
            raise
        if not existed and not gpus:
            Path(dst).unlink(missing_ok=True)
        if _out_of_ram(e):
            print("\n" + "".join(traceback.format_exception(e))[-4000:], file=sys.stderr)
            raise MemoryError("kukkiri ran out of system memory (RAM and page file). Close other programs, enlarge the "
                              "page file, or use kiyo-v4") from e
        why = _explain(e)
        if why:
            print("\n" + "".join(traceback.format_exception(e))[-4000:], file=sys.stderr)
            raise Explained(why) from e
        raise
    if first and r.frames and not cfg.full_frame and not cfg.vr and len(gpus or []) < 2:
        from kukkiri import estimate
        from kukkiri.video_io import probe

        try:
            estimate.record(f"kiyo-{version}", estimate.staged(probe(src), cfg), estimate.gpu_name(), first[0] - started,
                            (time.monotonic() - first[0]) / r.frames)
        except Exception:
            pass
    from kukkiri.remaster import face_note

    note = face_note(getattr(r, "face_tracks", None), r.fps, section[0] if section else 0.0)
    if note:
        print(note, file=sys.stderr)
    print(f"\ndone: {r.output} ({r.frames_touched} of {r.frames} frames restored, {r.total_s:.0f} s)", file=sys.stderr)
    if getattr(r, "patch", ""):
        print(f"patch: {r.patch} ({Path(r.patch).stat().st_size / 1e6:.1f} MB): with the same original video, "
              "`kukkiri apply <original> <patch>` rebuilds the restored one without a GPU", file=sys.stderr)
    if not r.frames_touched:
        print("no mosaics found, so the video is unchanged. If it has one, try --sensitivity high, or --full-frame "
              "(kiyo-ltx only; redraws the whole picture, needs a high-VRAM GPU)", file=sys.stderr)
    if args.previews:
        from kukkiri.preview import make_previews

        make_previews(src, Path(r.output), r, ffmpeg=args.ffmpeg, log=lambda m: print(m, file=sys.stderr))
    return 0


SPLIT_PART_MIN = 10
SPLIT_FROM_MIN = 15
PASSES_PART_MIN = 30
PASSES_FROM_MIN = 45


def _ltx_in_passes(src: Path, cfg) -> bool:
    from kukkiri.remaster import _above_1080p, _ltx_staged
    from kukkiri.video_io import probe

    return cfg.ltx and _ltx_staged(_above_1080p(probe(src), cfg))


def _split_gpus(args, src: Path, dst: Path, cfg) -> list[int | None] | None:
    from kukkiri.split import job_dir

    spec = getattr(args, "gpus", None)
    if spec:
        return _parse_gpus(spec)
    if getattr(args, "patch", False):
        return None
    from kukkiri.device import nv_video

    if os.environ.get("KUKKIRI_SPLIT") == "0" or not nv_video():
        return None
    from kukkiri.video_io import probe

    info = probe(src)
    passes = _ltx_in_passes(src, cfg)
    if passes and cfg.full_frame:
        return None
    if job_dir(dst).exists() and not getattr(args, "restart", False):
        return [args.gpu]
    if passes and os.environ.get("KUKKIRI_SPLIT") != "1":
        return None
    return [args.gpu] if float(info.get("duration") or 0) >= (PASSES_FROM_MIN if passes else SPLIT_FROM_MIN) * 60 else None


def _parse_gpus(spec: str) -> list[int]:
    n = _gpu_count() or 1
    try:
        gpus = list(range(n)) if spec == "all" else [int(g) for g in spec.split(",")]
    except ValueError:
        raise SystemExit(f"error: --gpus {spec}: give GPU numbers like 0,1, or all") from None
    if not gpus or any(not 0 <= g < n for g in gpus):
        raise SystemExit(f"error: --gpus {spec}: this machine has " + ("GPU 0" if n == 1 else f"GPUs 0 to {n - 1}"))
    return gpus


WINDOWS_CRASH = 3221225477
_SEND_LOG = "If it keeps happening, please send the log (Save log in the app)."


def _explain(e: BaseException) -> str | None:
    import torch

    text = f"{type(e).__name__}: {e}"
    if isinstance(e, torch.OutOfMemoryError) or "OutOfMemoryError" in text or "CUDA out of memory" in text:
        from kukkiri import limits

        if limits.gpu_gb(1e9) < 1e9:
            return (f"the GPU ran out of memory within the {limits.gpu_gb(1e9):g} GB limit (Resource use: GPU memory). "
                    "Raise the limit, turn on 'Limit to 1080p' for 4K videos, or restore a shorter section. " + _SEND_LOG)
        return ("the GPU ran out of memory. Close other programs that use the GPU (games, video players, browsers "
                "playing video), turn on 'Limit to 1080p' for 4K videos, or restore a shorter section. " + _SEND_LOG)
    low_ram = ""
    if "StreamStalled" in text or "restore stalled" in text:
        stall = float(os.environ.get("KUKKIRI_STALL_S", "900"))
        when = f"{stall / 60:g} minutes" if stall >= 60 else f"{stall:g} seconds"
        return (f"the restore stopped making progress for {when}. This usually means the GPU or system memory is "
                "full and the computer is swapping. Close other programs and start it again." + low_ram + " " + _SEND_LOG)
    if f"exit {WINDOWS_CRASH}" in text:
        return ("the restore crashed (Windows error 0xC0000005), usually because system memory ran out. Close other "
                "programs and start it again." + low_ram + " " + _SEND_LOG)
    return None


def _out_of_ram(e: BaseException) -> bool:
    import torch

    if sys.platform != "win32":
        return False
    if "cuMemHostAlloc" in str(e):
        return True
    if not isinstance(e, torch.OutOfMemoryError):
        return False
    text = str(e)
    asked, free = _oom_bytes(text, r"Tried to allocate {}"), _oom_bytes(text, r"of which {} is free")
    if free is None:
        free = torch.cuda.mem_get_info()[0]
    allowed = _oom_bytes(text, r"{} allowed")
    from kukkiri import limits

    if allowed is None and limits.gpu_gb(1e9) < 1e9:
        return False
    if allowed is not None:
        held = [_oom_bytes(text, p) for p in (r"{} is allocated by PyTorch", r"{} is reserved by PyTorch but unallocated")]
        if asked is None or None in held or sum(held) + asked > allowed:
            return False
    return free > 2 * 2**30


_OOM_UNITS = {"bytes": 1, "KiB": 2**10, "MiB": 2**20, "GiB": 2**30}


def _oom_bytes(text: str, pattern: str) -> float | None:
    m = re.search(pattern.format(r"([\d.]+) (bytes|KiB|MiB|GiB)"), text)
    return float(m[1]) * _OOM_UNITS[m[2]] if m else None


def _gpu_prepared(weights: Path, version: str | None = None) -> bool:
    from kukkiri.weights import restore_detector_dir

    engines = any(weights.glob("export_*/*.engine")) or any(restore_detector_dir(weights, version).glob("export_*/*.engine"))
    return engines and (half_broken() or any(weights.glob("primary_steps/*.ep")))


def _check(args) -> int:
    import json
    import shutil
    import subprocess

    from kukkiri.weights import RELEASES, copied_bytes, default_dir, download_size, files, is_component, is_ltx, missing, pending_bytes, place, verify, version_of

    def emit(item, status, detail, item_args=None, **kw):
        print(json.dumps({"item": item, "item_args": item_args or {}, "status": status, "detail": detail, "args": kw},
                         ensure_ascii=False), flush=True)

    version = version_of(args.model)
    model = f"kiyo-{version}"
    weights = Path(args.weights) if args.weights else default_dir(version)
    problem = _gpu_problem()
    import torch

    nvidia = pick() is Device.CUDA
    if not nvidia:
        emit("Graphics card", "ok", "{name}", name={Device.MPS: "Apple GPU", Device.CPU: "CPU"}[pick()])
    elif problem:
        if rocm():
            emit("Graphics card", "fail", "{name}", name=problem)
        elif not torch.cuda.is_available():
            emit("Graphics card", "fail", "no NVIDIA GPU found")
        else:
            emit("Graphics card", "fail", "{name}: needs a GTX 16-series / RTX 20-series or newer",
                 name=torch.cuda.get_device_name())
    else:
        emit("Graphics card", "ok", "{name}", name=torch.cuda.get_device_name())
    driver = None
    try:
        import pynvml

        pynvml.nvmlInit()
        driver = pynvml.nvmlSystemGetDriverVersion()
    except Exception:
        found = _windows_nvidia_adapters() if sys.platform == "win32" else None
        driver = f"{found[0][1]:.2f}" if found else None
    if driver and not rocm():
        old = float(".".join(str(driver).split(".")[:2])) < 580
        emit("NVIDIA driver", "fail" if old else "ok",
             "{version}: update to 580 or newer (nvidia.com/drivers)" if old else "{version}", version=driver)
    if nvidia and not problem:
        free, total = (b / 1e9 for b in torch.cuda.mem_get_info())
        busy = free < 2.0
        emit("GPU memory", "warn" if busy else "ok",
             "{free} of {total} GB free: close other programs using the GPU" if busy else "{free} of {total} GB free",
             free=f"{free:.1f}", total=f"{total:.1f}")
    if is_ltx(version):
        gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if nvidia and not problem else 0.0
        if not nvidia:
            emit("{model} on this machine", "fail", "needs an NVIDIA or AMD GPU: pick {other}", {"model": "kiyo-ltx"}, other=MODELS[0])
        elif problem:
            pass
        elif gb < ltx_min_vram_gb():
            emit("{model} on this machine", "fail", "needs a GPU with {min} GB or more ({gb} GB here): pick {other}",
                 {"model": "kiyo-ltx"}, min=f"{ltx_min_vram_gb() + 0.5:.0f}", gb=f"{gb:.0f}", other=MODELS[0])
        elif gb < LTX_VR_MIN_VRAM_GB:
            emit("{model} on this machine", "info", "runs ({gb} GB GPU), slower than on 32 GB; for VR video pick {other}",
                 {"model": "kiyo-ltx"}, gb=f"{gb:.0f}", other=MODELS[0])
        else:
            emit("{model} on this machine", "ok", "runs at full speed, VR included", {"model": "kiyo-ltx"})
    where = weights
    while not where.exists() and where != where.parent:
        where = where.parent
    free = shutil.disk_usage(where).free / 1e9
    need = (pending_bytes(version, weights) + copied_bytes(version, weights)) / 1e9 if missing(weights, version) else 0.0
    if need and free < need + 5:
        emit("Free disk space", "warn", "{free} GB free on {path}: {model} needs about {size} of disk space",
             free=f"{free:.0f}", path=str(where), model="kiyo-ltx" if is_ltx(version) else model,
             size=f"{need:.0f} GB" if need >= 1 else f"{need * 1e3:.0f} MB")
    else:
        emit("Free disk space", "warn" if free < 5 else "ok",
             "{free} GB free on {path}: free some space before restoring" if free < 5 else "{free} GB free on {path}",
             free=f"{free:.0f}", path=str(where))
    shown = "kiyo-ltx" if is_ltx(version) else model
    if missing(weights, version) and pending_bytes(version, weights):
        emit("Model files ({model})", "info", "not downloaded yet: the first restore downloads them (about {size})",
             {"model": shown}, size=download_size(version, weights))
    elif missing(weights, version):
        emit("Model files ({model})", "info", "found (downloaded by hand): checked and set up when you start restoring", {"model": shown})
    elif bad := verify(weights, version):
        local = files(version)[bad[0]][0]
        emit("Model files ({model})", "fail", "damaged: delete {path} and restore again to download them anew",
             {"model": shown}, path=str(place(weights, version, local).parent if is_component(local) else weights))
    else:
        emit("Model files ({model})", "ok", "downloaded and verified", {"model": shown})
    ff = shutil.which(args.ffmpeg)
    if ff:
        out = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split()
        emit("ffmpeg", "ok", "{version}", version=out[2] if len(out) > 2 else ff)
    else:
        emit("ffmpeg", "fail", "not found")
    if nvidia and not rocm():
        prepared = _gpu_prepared(weights, version)
        emit("GPU preparation", "ok" if prepared else "info",
             "done" if prepared else "not yet: the first restore takes 10 to 20 minutes longer")
    return 0


def _gpu_count() -> int | None:
    import subprocess

    import torch

    if torch.version.hip is not None or os.environ.get("KUKKIRI_ROCM") == "1":
        return None
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return sum(line.startswith("GPU ") for line in out.stdout.splitlines()) if out.returncode == 0 else None


def _small_gpus(args) -> bool:
    from kukkiri.remaster import _small_card

    if not getattr(args, "gpus", None):
        return _small_card()
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
        mib = [float(x) for x in out.stdout.split()] if out.returncode == 0 else []
    except (OSError, ValueError, subprocess.TimeoutExpired):
        mib = []
    gpus = _parse_gpus(args.gpus)
    if not mib or any(g >= len(mib) for g in gpus):
        return _small_card()
    return any(mib[g] < 7.5 * 1024 for g in gpus)


def _estimate(args) -> int:
    import json

    from kukkiri import estimate
    from kukkiri.remaster import RemasterConfig, stream_rate
    from kukkiri.video_io import probe
    from kukkiri.weights import is_ltx, version_of

    try:
        version = version_of(args.model)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    src = Path(args.input)
    info = probe(src)
    cfg = RemasterConfig(ltx=is_ltx(version), version=version)
    fps, stride = stream_rate(info, cfg, src.name, src)
    n = int(info.get("nb_frames") or 0) or round(fps * float(info.get("video_duration") or 0))
    frames = -(-n // stride)
    print(json.dumps(estimate.estimate(f"kiyo-{version}", estimate.staged(info, cfg), estimate.gpu_name(), frames)))
    return 0


_RAN = [False]


def main(argv: list[str] | None = None) -> None:
    from kukkiri import portable

    portable.setup()
    from kukkiri import portable

    portable.setup()
    p = argparse.ArgumentParser(prog="kukkiri", description="Restore mosaic-censored video, or add mosaics.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("restore", help="restore videos")
    r.add_argument("input", nargs="+", help="video files and/or folders (searched recursively)")
    r.add_argument("-o", "--output", help="output video for one input file (.mp4, or .mkv), else an output folder "
                   "(default: <name>.kukkiri-<model>.mp4 next to each input)")
    r.add_argument("--model", help=f"model to restore with: {', '.join(MODELS)} (default: the latest, {MODELS[0]}); "
                   "restored files are named after it. Or the folder of a custom model: a detector (detector.pth) "
                   "and / or one kiyo-ltx LoRA (.safetensors) of your own")
    r.add_argument("--detector", metavar="|".join(DETECTOR_NAMES), help="restore detector every model finds mosaics "
                   f"with (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: the one each model shipped with)")
    r.add_argument("--previews", action="store_true",
                   help="also write up to 3 watermarked before/after clips of the most restored moments")
    r.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder); "
                   "missing weights are downloaded on first use")
    r.add_argument("--threshold", type=float, default=None, help="detector score threshold (default: by resolution)")
    r.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                   help="how readily mosaics are detected: high also finds faint or small ones, low makes fewer "
                   "false detections (ignored with --threshold)")
    r.add_argument("--ltx-strength", type=_strength, default=1.0, metavar="S", help="kiyo-ltx: how strongly its "
                   "restoration training applies (default 1.0; 0.7 to 1.2 recommended). Lower invents less detail "
                   "but restores less firmly; other values download a 1.3 GB file once")
    r.add_argument("--ltx-min-size", type=_percent, default=LTX_MIN_SIZE_PCT, metavar="PCT", help="kiyo-ltx: areas "
                   f"smaller than this percentage of the picture height are restored by kiyo, larger ones by kiyo-ltx "
                   f"(default {LTX_MIN_SIZE_PCT:g}). Lower it if small areas look smeared or change shape between "
                   "frames; restoring gets slower")
    r.add_argument("--start", help="restore only from this time (seconds, mm:ss or hh:mm:ss); an mp4 starts at the nearest "
                   "keyframe before it, usually a few seconds early")
    r.add_argument("--duration", help="restore only this long (seconds, mm:ss or hh:mm:ss)")
    r.add_argument("--skip-check", action="store_true", help="restore even if the input looks uncensored")
    r.add_argument("--max-1080p", action="store_true", help="serve sources above 1080p at 1080p (faster, smaller)")
    r.add_argument("--low-ram", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--gpu-memory", type=float, metavar="GB", help="the most GPU memory kukkiri aims to use (8 or more), to "
                   "leave room for other programs; less is slower")
    r.add_argument("--ram", type=float, metavar="GB", help="the most system memory kukkiri aims to use (16 or more); "
                   "less is slower")
    r.add_argument("--gpu-time", type=float, metavar="PERCENT", help="the share of the GPU's time kukkiri takes (10 "
                   "to 100, default 100): it rests in between so other programs stay smooth; slower")
    r.add_argument("--keep-fps", action="store_true", help="kiyo-ltx: keep sources above 30 fps at their full frame "
                   "rate (about twice as slow; by default they are restored at 30 fps)")
    r.add_argument("--full-frame", action="store_true", help="kiyo-ltx: redraw the whole picture instead of finding the "
                   "mosaics, for mosaics that are not found otherwise. Slow, needs a high-VRAM GPU, and "
                   "also redraws faces and areas without a mosaic; leave it off for ordinary censored video")
    r.add_argument("--vr", choices=["sbs"], help="VR180 video layout: sbs = side-by-side eyes; the VR detector is "
                   "downloaded on first use")
    r.add_argument("--vr-lens", choices=["equirect", "fisheye"], default="equirect",
                   help="with --vr, the image the studio pixelated: equirect (default), or fisheye for studios whose "
                   "mosaic was pixelated in the camera's fisheye image (its blocks bend into fans near the bottom of "
                   "each eye)")
    r.add_argument("--codec", choices=["h264", "hevc"], default="h264", help="output video: h264 (plays everywhere, "
                   "default) or hevc (about a third smaller at the same quality; needs a newer player)")
    r.add_argument("--quality", choices=list(QUALITY), default="same", help="output size and quality: same (about the "
                   "source's bitrate, default), smaller (about 0.7x, a little softer) or higher (about 1.5x)")
    r.add_argument("--bitrate", type=_positive, metavar="MBPS", help="output video's average bitrate in Mbps, e.g. 12 "
                   "(peaks may reach 1.25x); replaces --quality")
    r.add_argument("--live", metavar="FOLDER", help="also write a live HLS stream of the restore into FOLDER "
                   "(index.m3u8 and its segments), to watch it while it runs; for one video")
    r.add_argument("--patch", action="store_true", help="also write a patch file (<output name>.patch.mkv): only what "
                   "the restore changed, small. With the same original video, `kukkiri apply` rebuilds the restored one "
                   "from it on any computer, no GPU needed. The video is restored in one go")
    r.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    r.add_argument("--gpu", type=int, help="which GPU to use, numbered as in nvidia-smi (AMD: as PyTorch lists them; default: the first)")
    r.add_argument("--gpus", help="restore each video split across these NVIDIA GPUs at once, e.g. 0,1 or all; an "
                   "interrupted run resumes when run again")
    r.add_argument("--restart", action="store_true", help="with --gpus: start over instead of resuming an "
                   "unfinished split restore")
    r.add_argument("-v", "--verbose", action="store_true")
    m = sub.add_parser("add-mosaic", help="add mosaics: a block mosaic over the areas that are normally censored")
    m.add_argument("input", nargs="+", help="video files and/or folders (searched recursively)")
    m.add_argument("-o", "--output", help="output video for one input file (.mp4, or .mkv), else an output folder "
                   "(default: <name>.kukkiri-mosaic.mp4 next to each input)")
    m.add_argument("--block", type=int, default=None, help="mosaic block size in pixels (default: frame height / 36)")
    m.add_argument("--sensitivity", choices=list(SENSITIVITY), default="normal",
                   help="how readily the areas to mosaic are found: high misses fewer (and may mosaic a few things that are "
                   "not), low mosaics fewer false finds (ignored with --threshold)")
    m.add_argument("--threshold", type=float, default=None, help=f"detector score threshold (default: "
                   f"{ADD_MOSAIC_THRESHOLD}, scaled by --sensitivity)")
    m.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder); "
                   "missing weights are downloaded on first use")
    m.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    m.add_argument("--gpu", type=int, help="which GPU to use, numbered as in nvidia-smi (AMD: as PyTorch lists them; default: the first)")
    m.add_argument("-v", "--verbose", action="store_true")
    m.set_defaults(model=None, start=None, duration=None, vr=None, full_frame=False)
    w = sub.add_parser("_parts")
    w.add_argument("job")
    w.add_argument("parts")
    w.add_argument("--weights", required=True)
    w.add_argument("--ffmpeg", default=tool("ffmpeg"))
    a = sub.add_parser("apply", help="rebuild a restored video from the original and a patch file (restore --patch)")
    a.add_argument("original", help="the original video: the exact file the patch was made from")
    a.add_argument("patch", nargs="?", help="the patch file (.patch.mkv)")
    a.add_argument("--info", action="store_true", help="only show what the patch was made with and from: "
                   "kukkiri apply --info <patch>")
    a.add_argument("-o", "--output", help="output video (.mp4, or .mkv; default: the patch's name as .mp4, next to it)")
    a.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    d = sub.add_parser("download-weights", help="download and verify the model weights")
    d.add_argument("dest", nargs="?", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder)")
    d.add_argument("--model", help=f"which model: {', '.join(MODELS)} (default: the latest)")
    d.add_argument("--base-url", help="download location, if not the default")
    d.add_argument("--detector", metavar="|".join(DETECTOR_NAMES), help="restore detector every model finds mosaics "
                   f"with (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: the one each model shipped with)")
    c = sub.add_parser("check", help="check this machine: GPU, driver, memory, disk, model files, ffmpeg")
    c.add_argument("--weights", help="weights directory (default: KUKKIRI_WEIGHTS or a per-user folder)")
    c.add_argument("--model", help=f"which model: {', '.join(MODELS)} (default: the latest)")
    c.add_argument("--ffmpeg", default=tool("ffmpeg"), help="ffmpeg binary")
    c.add_argument("--detector", metavar="|".join(DETECTOR_NAMES), help="restore detector every model finds mosaics "
                   f"with (default: KUKKIRI_DETECTOR or {DEFAULT_DETECTOR}; v1: the one each model shipped with)")
    c.add_argument("--gpu", type=int, help="which GPU to use, numbered as in nvidia-smi (AMD: as PyTorch lists them; default: the first)")
    cu = sub.add_parser("_custom")
    cu.add_argument("folder")
    cu.add_argument("--weights")
    cu.add_argument("--model")
    est = sub.add_parser("estimate", help="estimate how long restoring a video will take, as one JSON line")
    est.add_argument("input", help="video file")
    est.add_argument("--model", help=f"which model: {', '.join(MODELS)} (default: the latest)")
    est.add_argument("--gpu", type=int, help="which GPU to use, numbered as in nvidia-smi (AMD: as PyTorch lists them; default: the first)")
    args = p.parse_args(argv)
    if args.cmd in ("restore", "_parts", "download-weights", "check", "estimate"):
        from kukkiri import weights

        try:
            name = weights.select_detector(getattr(args, "detector", None))
        except ValueError as e:
            print(f"error: {e}" + ("" if getattr(args, "detector", None) else " (KUKKIRI_DETECTOR)"), file=sys.stderr)
            sys.exit(1)
        if getattr(args, "detector", None):
            os.environ["KUKKIRI_DETECTOR"] = name
    if getattr(args, "gpus", None):
        args.gpu = _parse_gpus(args.gpus)[0]
    if getattr(args, "gpu", None) is not None:
        n = _gpu_count()
        if n is not None and not 0 <= args.gpu < n:
            print(f"error: --gpu {args.gpu}: this machine has " + ("GPU 0" if n == 1 else f"GPUs 0 to {n - 1}"),
                  file=sys.stderr)
            sys.exit(1)
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    problem = env_problem()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        sys.exit(1)
    amd_gpu = use_discrete_amd_gpu() if args.cmd in ("restore", "add-mosaic", "check", "estimate") else None
    if args.cmd == "check":
        sys.exit(_check(args))
    if args.cmd == "_custom":
        sys.exit(_custom_check_command(args))
    if args.cmd == "estimate":
        sys.exit(_estimate(args))
    import faulthandler

    if args.cmd in ("restore", "add-mosaic"):
        from kukkiri import health

        health.start_log_file(" ".join(sys.argv[1:])[:300])
        if amd_gpu:
            print(amd_gpu, file=sys.stderr, flush=True)
    try:
        faulthandler.enable()
    except (AttributeError, ValueError, OSError):
        pass
    if args.cmd == "_parts":
        from kukkiri import limits
        from kukkiri.split import run_parts

        limits.apply()

        logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
        logging.getLogger("kukkiri.ltx").setLevel(logging.INFO)
        try:
            run_parts(Path(args.job), [int(i) for i in args.parts.split(",")], Path(args.weights), ffmpeg=args.ffmpeg)
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
        except BaseException:
            traceback.print_exc()
            rc = 1
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(rc)
    if args.cmd == "apply":
        sys.exit(_apply(args))
    if args.cmd == "download-weights":
        from kukkiri.weights import default_dir, download, version_of

        try:
            version = version_of(args.model)
            dest = Path(args.dest) if args.dest else default_dir(version)
            download(dest, args.base_url, log=lambda m: print(m, file=sys.stderr), version=version, repair=True)
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(1)
        sys.exit(0)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(name)s: %(message)s")
    logging.getLogger("kukkiri.ltx").setLevel(logging.INFO)
    try:
        rc = _restore(args)
    except (SystemExit, Exception, KeyboardInterrupt) as e:
        if isinstance(e, SystemExit):
            raise
        if isinstance(e, PermissionError) and any(f.name == "_execute_child" for f in traceback.extract_tb(e.__traceback__)):
            print(f"error: Windows refused to start a program kukkiri needs ({e}). Your antivirus may be blocking ffmpeg "
                  "or ffprobe: check its quarantine, or add the kukkiri folder as an exception", file=sys.stderr)
            sys.exit(1)
        if isinstance(e, FileNotFoundError) and Path(str(e.filename)).name in ("ffmpeg", "ffprobe"):
            hint = " (brew install ffmpeg)" if sys.platform == "darwin" else ""
            print(f"error: {Path(e.filename).name} was not found: install ffmpeg{hint}", file=sys.stderr)
            sys.exit(1)
        from kukkiri.split import BUSY_EXIT, JobBusy

        if isinstance(e, JobBusy):
            print(f"error: {e}", file=sys.stderr, flush=True)
            from kukkiri.health import end_log

            end_log()
            os._exit(BUSY_EXIT)
        traceback.print_exc()
        from kukkiri.health import log_hint

        if log_hint():
            print(log_hint().strip(), file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(130 if isinstance(e, KeyboardInterrupt) else 1)
    if rc and _RAN[0]:
        sys.stdout.flush()
        sys.stderr.flush()
        from kukkiri.health import end_log

        end_log()
        os._exit(rc)
    sys.exit(rc)
