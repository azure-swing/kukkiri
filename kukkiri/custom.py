from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DETECTORS = ("detector.pth", "detector.safetensors")
CACHE_DIR = "custom"
FLOATS = ("BF16", "F16", "F32")
FREE_SHAPES = ("class_embed", "position_embeddings")


class Unfit(ValueError):

    def __init__(self, key: str, **fields) -> None:
        super().__init__(key.format(**fields))
        self.key, self.fields = key, fields


@dataclass(frozen=True)
class Custom:
    folder: Path
    detector: Path | None = None
    lora: Path | None = None


def find(folder: str | Path) -> Custom:
    folder = Path(folder)
    try:
        names = sorted(p.name for p in folder.iterdir() if p.is_file())
    except OSError:
        raise Unfit("{folder} is not a folder kukkiri can read", folder=str(folder)) from None
    detector = next((folder / n for n in DETECTORS if n in names), None)
    loras = [n for n in names if n.lower().endswith(".safetensors") and n not in DETECTORS]
    if len(loras) > 1:
        raise Unfit("more than one LoRA in this folder ({files}): keep one", files=", ".join(loras))
    if detector is None and not loras:
        raise Unfit("no detector or LoRA in this folder")
    return Custom(folder.resolve(), detector and detector.resolve(), (folder / loras[0]).resolve() if loras else None)


def lora_model() -> str:
    from kukkiri.weights import MODELS, takes_lora, version_of

    return next(m for m in MODELS if takes_lora(version_of(m)))


def _tensors(path: Path) -> dict[str, tuple[str, list[int]]]:
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= min(path.stat().st_size - 8, 100 << 20):
                raise ValueError(n)
            table = json.loads(f.read(n))
        table.pop("__metadata__", None)
        return {k: (v["dtype"], [int(s) for s in v["shape"]]) for k, v in table.items()}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise Unfit("{file} is damaged or not a {kind} file", file=path.name, kind="safetensors") from None


def _size(shape) -> str:
    return "x".join(str(s) for s in shape) or "1"


def check_lora(lora: Path, weights_dir: Path, version: str) -> None:
    from kukkiri.weights import ltx_paths

    table, model = _tensors(lora), f"kiyo-{version}"
    base = ltx_paths(Path(weights_dir), version)[0]
    layers = {k.removeprefix("model.diffusion_model."): v[1] for k, v in _tensors(base).items()} if base.is_file() else None
    pairs = [k for k in table if k.endswith(".lora_A.weight")]
    if not pairs:
        raise Unfit("{file} holds no LoRA layers (lora_A / lora_B pairs)", file=lora.name)
    for a_key in pairs:
        layer = a_key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
        (a_type, a), (b_type, b) = table[a_key], table.get(a_key.replace("lora_A", "lora_B"), ("", []))
        if len(a) != 2 or len(b) != 2 or a[0] != b[1] or a_type not in FLOATS or b_type != a_type:
            raise Unfit("{file} holds no LoRA layers (lora_A / lora_B pairs)", file=lora.name)
        if layers is None:
            continue
        want = layers.get(f"{layer}.weight")
        if want is None:
            raise Unfit("{file} does not fit {model}: the model has no layer {layer}", file=lora.name, model=model, layer=layer)
        if want != [b[0], a[1]]:
            raise Unfit("{file} does not fit {model}: layer {layer} is {got} in the file and {want} in the model",
                        file=lora.name, model=model, layer=layer, got=_size([b[0], a[1]]), want=_size(want))


MAX_CHECKPOINT = 2 << 30


def _read_checkpoint(path: Path) -> dict:
    import argparse
    import types

    import torch

    import zipfile

    try:
        with zipfile.ZipFile(path) as z:
            if any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()) or sum(i.file_size for i in z.infolist()) > MAX_CHECKPOINT:
                raise ValueError
        with torch.serialization.safe_globals([argparse.Namespace, types.SimpleNamespace]):
            ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if not isinstance(ckpt["model"], dict) or not all(isinstance(v, torch.Tensor) for v in ckpt["model"].values()):
            raise ValueError
        if not isinstance(ckpt.get("args"), (type(None), dict, argparse.Namespace, types.SimpleNamespace)):
            raise ValueError
    except Exception:
        raise Unfit("{file} is damaged or not a {kind} file", file=path.name, kind="detector checkpoint") from None
    return ckpt


def _detector_meta(detector: Path) -> dict:
    try:
        meta = json.loads(detector.with_suffix(".json").read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError
    except (OSError, ValueError, RecursionError):
        raise Unfit("{file} needs its detector.json (the settings it was trained with) next to it", file=detector.name) from None
    return meta


def check_detector(detector: Path, weights_dir: Path, version: str) -> None:
    from kukkiri.weights import detector_size

    want = "RFDETR" + "".join(p.title() for p in detector_size(version).split("_"))
    if detector.suffix == ".pth":
        ckpt = _read_checkpoint(detector)
        kind, shapes = ckpt.get("model_name"), {k: list(v.shape) for k, v in ckpt["model"].items()}
    else:
        shapes = {k: v[1] for k, v in _tensors(detector).items()}
        kind = _detector_meta(detector).get("model_name")
    args = (ckpt.get("args") if detector.suffix == ".pth" else _detector_meta(detector).get("args")) or {}
    res = (args if isinstance(args, dict) else vars(args)).get("resolution")
    if res is not None and not (isinstance(res, int) and 64 <= res <= 2048 and res % 8 == 0):
        raise Unfit("{file} is damaged or not a {kind} file", file=detector.name, kind="detector")
    if isinstance(kind, str) and kind != want:
        raise Unfit("{file} is a {kind} detector: kukkiri needs {want}", file=detector.name, kind=kind, want=want)
    ours = Path(weights_dir) / "detector.safetensors"
    ref = {k: v[1] for k, v in _tensors(ours).items()} if ours.is_file() else {"class_embed.bias": None}
    for layer in sorted(set(ref) ^ set(shapes) if ours.is_file() else set(ref) - set(shapes)):
        raise Unfit("{file} is not a {want} detector (layer {layer})", file=detector.name, want=want, layer=layer)
    for layer, shape in ref.items():
        if shape is not None and shapes[layer] != shape and not any(part in layer for part in FREE_SHAPES):
            raise Unfit("{file} does not fit {model}: layer {layer} is {got} in the file and {want} in the model",
                        file=detector.name, model=want, layer=layer, got=_size(shapes[layer]), want=_size(shape))


def check(custom: Custom, weights_dir: Path, version: str) -> None:
    from kukkiri.weights import takes_lora

    if custom.lora is not None:
        if not takes_lora(version):
            raise Unfit("kiyo-{version} does not take a LoRA", version=version)
        check_lora(custom.lora, weights_dir, version)
    if custom.detector is not None:
        check_detector(custom.detector, weights_dir, version)


def detector_digest(detector: str | Path) -> str:
    import hashlib

    from kukkiri.weights import file_digest

    detector = Path(detector)
    meta = detector.with_suffix(".json")
    if detector.suffix != ".safetensors" or not meta.is_file():
        return file_digest(detector)
    return hashlib.sha256(file_digest(detector).encode() + meta.read_bytes()).hexdigest()


def detector_dir(detector: str | Path, weights_dir: Path, version: str | None) -> Path:
    import os

    import torch

    detector, d = Path(detector), Path(weights_dir)
    root = (d.parent if d.name == version else d) / CACHE_DIR
    out = root / f"detector-{detector_digest(detector)[:16]}"
    ckpt = out / "detector.pth"
    if ckpt.is_file():
        return out
    if detector.suffix == ".pth":
        src = _read_checkpoint(detector)
        args = src.get("args") or {}
        save = {"model": src["model"], "args": args if isinstance(args, dict) else vars(args),
                **{k: src[k] for k in ("model_name", "rfdetr_version") if isinstance(src.get(k), str)}}
    else:
        from safetensors.torch import load_file

        save = {**_detector_meta(detector), "model": load_file(str(detector))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "source").write_text(str(detector), encoding="utf-8")
    tmp = out / f"detector.pth.{os.getpid()}.part"
    torch.save(save, tmp)
    tmp.replace(ckpt)
    return out
