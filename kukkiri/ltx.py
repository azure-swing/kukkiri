from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from kukkiri.device import rocm

logger = logging.getLogger(__name__)

PREFIX = "model.diffusion_model."
SIGMAS = (1.0, 0.725, 0.0)
FPS = 30.0
SEED = 42
LEAD_STRENGTH = 0.85


class Int8Linear(torch.nn.Module):

    ROWS = 16384

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), False) if bias else None
        self.register_buffer("lora_a", None)
        self.register_buffer("lora_b", None)
        self.lora_scale = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        if rows.shape[0] > self.ROWS:
            y = torch.cat([self.forward(part) for part in rows.split(self.ROWS)])
            return y.reshape(*x.shape[:-1], self.out_features)
        if rows.device.type == "mps":
            y = torch._weight_int8pack_mm(rows, self.weight, self.weight_scale.to(rows.dtype))
        elif rows.shape[0] <= 16:
            y = rows.float() @ (self.weight.float() * self.weight_scale[:, None]).t()
        else:
            s = rows.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / 127.0
            q = (rows.float() / s).round().clamp(-127, 127).to(torch.int8)
            y = torch._int_mm(q, self.weight.t()).float() * s * self.weight_scale
        if self.lora_a is not None:
            y = y + (rows.to(self.lora_a.dtype) @ self.lora_a.t() @ self.lora_b.t()).float() * self.lora_scale
        y = y.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*x.shape[:-1], self.out_features)


class NvFp4Linear(torch.nn.Module):

    MAX = 448.0 * 6.0

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("weight_block_scale", torch.empty(out_features, in_features // 16, dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.empty(1, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), False) if bias else None

    @classmethod
    def quantize(cls, full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import comfy_kitchen

        scale = full.abs().amax().float().clamp_min(1e-12) / cls.MAX
        q, blocks = comfy_kitchen.quantize_nvfp4(full, scale)
        return q, blocks, scale[None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen

        rows = x.reshape(-1, x.shape[-1])
        n = rows.shape[0]
        if n % 16:
            rows = torch.nn.functional.pad(rows, (0, 0, 0, -n % 16))
        q, blocks, scale = self.quantize(rows)
        y = comfy_kitchen.scaled_mm_nvfp4(q, self.weight, scale[0], self.weight_scale[0], blocks, self.weight_block_scale,
                                          bias=self.bias, out_dtype=x.dtype)
        return y[:n].reshape(*x.shape[:-1], self.out_features)


NVFP4_LAYERS = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2")


def _nvfp4(device: torch.device) -> bool:
    if os.environ.get("KUKKIRI_LTX_NVFP4") != "1" or device.type != "cuda" or rocm():
        return False
    if torch.cuda.get_device_capability(device)[0] not in (10, 12):
        return False
    try:
        import comfy_kitchen
    except ImportError:
        return False
    return all(callable(getattr(comfy_kitchen, f, None)) for f in ("quantize_nvfp4", "scaled_mm_nvfp4"))


def _to_nvfp4(state: dict, device: torch.device) -> None:
    from kukkiri import health

    park = _HostPark()
    for w in [k for k in state if k.startswith("transformer_blocks.") and k.endswith(".weight")]:
        name = w.removesuffix(".weight")
        if not name.endswith(NVFP4_LAYERS) or f"{name}.weight_scale" not in state:
            continue
        old = state[w]
        full = old.to(device, torch.float32) * state[f"{name}.weight_scale"].to(device)[:, None]
        q, blocks, scale = NvFp4Linear.quantize(full.to(torch.bfloat16))
        host = old.device.type == "cpu"
        if old.is_pinned():
            health.pinned["bytes"] -= old.nbytes
        del old, state[w], full
        if host:
            torch._C._host_emptyCache()
        for k, t in {w: q, f"{name}.weight_block_scale": blocks, f"{name}.weight_scale": scale}.items():
            state[k] = park(t.cpu()) if host else t
    park.release()
    if device.type == "cuda":
        torch.cuda.empty_cache()


_DTYPES = {"I8": torch.int8, "U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
           "I32": torch.int32, "I64": torch.int64, "BOOL": torch.bool}


def _header(f) -> tuple[dict, dict, int]:
    n = int.from_bytes(f.read(8), "little")
    header = json.loads(f.read(n))
    return header, header.pop("__metadata__", None) or {}, 8 + n


_PIN = []


def _pin_budget() -> int:
    if not _PIN:
        from kukkiri import health

        env = os.environ.get("KUKKIRI_PIN_GB")
        avail, total = health.ram_bytes()
        if env:
            _PIN.append(int(float(env) * 2**30))
        elif os.name == "nt" and rocm():
            _PIN.append(0)
        elif os.environ.get("KUKKIRI_LOW_RAM") != "1" or avail is None or total is None:
            _PIN.append(1 << 62)
        else:
            _PIN.append(max(0, min(avail - 8 * 2**30, total // 2)))
        from kukkiri import limits

        cap = limits.ram_pin_budget()
        if cap is not None and not env:
            _PIN[0] = min(_PIN[0], cap)
    return _PIN[0]


class _HostPark:

    RESERVE = 3 * 2**29

    def __init__(self) -> None:
        self.pin, self.bytes, self.reserve = True, 0, None

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        from kukkiri import health

        if not self.pin:
            return t
        if health.pinned["bytes"] + t.nbytes > _pin_budget():
            if os.environ.get("KUKKIRI_LOW_RAM") == "1":
                why = "Low RAM mode"
            elif os.environ.get("KUKKIRI_PIN_GB"):
                why = "KUKKIRI_PIN_GB"
            else:
                why = "RAM limit"
            health.pinned["refused"] = f"{why}: the rest in ordinary RAM"
            return t
        try:
            if self.reserve is None:
                self.reserve = torch.empty(self.RESERVE, dtype=torch.uint8).pin_memory()
            pinned = t.pin_memory()
            self.bytes += t.nbytes
            from kukkiri import health

            health.pinned["bytes"] += t.nbytes
            return pinned
        except RuntimeError as e:
            self.pin = False
            from kukkiri import health

            health.pinned["refused"] = "Windows refused more"
            self.release()
            try:
                torch.zeros(1, device="cuda").add_(1)
            except RuntimeError:
                pass
            logger.warning(f"kiyo-ltx: no more pinned memory after {self.bytes / 2**30:.1f} GB, the rest uses ordinary "
                           f"memory (slower): {str(e).splitlines()[0]}")
            return t

    def release(self) -> None:
        self.reserve = None
        torch._C._host_emptyCache()


def _read_to_device(path: Path, device: torch.device, on_host=lambda name: False,
                    mapped: bool = False) -> dict[str, torch.Tensor]:
    out, park = {}, _HostPark()
    with open(path, "rb") as f:
        header, _, base = _header(f)
        gpu = [b - a for n, i in header.items() for a, b in [i["data_offsets"]] if b > a and not on_host(n)]
        pinned = (device.type == "cuda" and bool(gpu) and not mapped and len(gpu) == sum(b > a for i in header.values()
                  for a, b in [i["data_offsets"]]) and 2 * max(gpu or [0]) <= _pin_budget())
        if pinned:
            try:
                bufs = [torch.empty(max(gpu), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            except RuntimeError:
                pinned = False
        if pinned:
            done: list = [None, None]
            copier, k = torch.cuda.Stream(device), 0
        view = None
        if mapped:
            import mmap
            import warnings

            view = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            if view is not None and on_host(name) and info["dtype"] == "I8" and b > a:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    t = torch.frombuffer(view, dtype=torch.int8, count=b - a, offset=base + a)
                out[name] = t.reshape(info["shape"])
                continue
            f.seek(base + a)
            if pinned and b > a and not on_host(name):
                i, k = k % 2, k + 1
                if done[i] is not None:
                    done[i].synchronize()
                mv, got = memoryview(bufs[i].numpy())[: b - a], 0
                while got < b - a:
                    n = f.readinto(mv[got:])
                    if not n:
                        raise ValueError(f"{path.name} is incomplete (it ends inside {name}): download it again")
                    got += n
                dst = torch.empty(info["shape"], dtype=_DTYPES[info["dtype"]], device=device)
                copier.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(copier):
                    dst.copy_(bufs[i][: b - a].view(dst.dtype).view(info["shape"]), non_blocking=True)
                    done[i] = torch.cuda.Event()
                    done[i].record(copier)
                dst.record_stream(copier)
                out[name] = dst
                continue
            buf = bytearray(view[base + a:base + b]) if view is not None else bytearray(f.read(b - a))
            t = torch.frombuffer(buf, dtype=_DTYPES[info["dtype"]]) if b > a else torch.empty(0, dtype=_DTYPES[info["dtype"]])
            t = t.reshape(info["shape"])
            if not on_host(name):
                out[name] = t.to(device)
            else:
                out[name] = t if view is not None else park(t)
            del buf, t
    if pinned:
        mv = None
        del bufs
        copier.synchronize()
        torch._C._host_emptyCache()
    park.release()
    return out


class _Prefetch:

    SLOTS = 2

    def __init__(self, parked: list, device: torch.device) -> None:
        self.parked, self.device = parked, device
        self.stream = torch.cuda.Stream(device)
        self.slots, self.host = None, None
        self.copied: list = [None] * self.SLOTS
        self.used: list = [None] * self.SLOTS
        self.staged: dict[int, int] = {}

    @staticmethod
    def fits(parked: list) -> bool:
        layout = [(cpu.shape, cpu.dtype) for _, cpu in parked[0]]
        return all([(cpu.shape, cpu.dtype) for _, cpu in p] == layout for p in parked)

    @classmethod
    def buffered(cls, parked: list, device: torch.device) -> _Prefetch | None:
        from kukkiri import health

        need = cls.SLOTS * sum(cpu.nbytes for _, cpu in parked[0])
        if health.pinned["refused"] or health.pinned["bytes"] + need > _pin_budget() or not cls.fits(parked):
            return None
        try:
            host = [[torch.empty(cpu.shape, dtype=cpu.dtype).pin_memory() for _, cpu in parked[0]] for _ in range(cls.SLOTS)]
        except RuntimeError:
            try:
                torch.zeros(1, device="cuda").add_(1)
            except RuntimeError:
                pass
            return None
        health.pinned["bytes"] += need
        ahead = cls(parked, device)
        ahead.host = host
        return ahead

    def _fetch(self, i: int) -> None:
        s = i % self.SLOTS
        if self.used[s] is not None:
            self.stream.wait_event(self.used[s])
        src = [cpu for _, cpu in self.parked[i]]
        if self.host is not None:
            if self.copied[s] is not None:
                self.copied[s].synchronize()
            for buf, cpu in zip(self.host[s], src):
                buf.copy_(cpu)
            src = self.host[s]
        with torch.cuda.stream(self.stream):
            for gpu, cpu in zip(self.slots[s], src):
                gpu.copy_(cpu, non_blocking=True)
        self.copied[s] = torch.cuda.Event()
        self.copied[s].record(self.stream)
        self.staged[i] = s

    def load(self, i: int) -> None:
        if i == 0 or self.slots is None:
            self.staged.clear()
            if self.slots is None:
                self.slots = [[torch.empty(cpu.shape, dtype=cpu.dtype, device=self.device) for _, cpu in self.parked[0]]
                              for _ in range(self.SLOTS)]
                for gpu in (g for slot in self.slots for g in slot):
                    gpu.record_stream(self.stream)
            start = torch.cuda.Event()
            start.record(torch.cuda.current_stream(self.device))
            self.used = [start] * self.SLOTS
        if i not in self.staged:
            self._fetch(i)
        s = self.staged.pop(i)
        torch.cuda.current_stream(self.device).wait_event(self.copied[s])
        for (t, _), gpu in zip(self.parked[i], self.slots[s]):
            t.data = gpu
        if i + 1 < len(self.parked):
            self._fetch(i + 1)

    def unload(self, i: int) -> None:
        s = i % self.SLOTS
        self.used[s] = torch.cuda.Event()
        self.used[s].record(torch.cuda.current_stream(self.device))
        for t, cpu in self.parked[i]:
            t.data = cpu
        if i + 1 == len(self.parked):
            self.slots = None
            self.staged.clear()


def _stream_blocks(blocks: torch.nn.ModuleList, keep: int, device: torch.device) -> None:
    park = _HostPark()
    streamed = []
    for block in list(blocks)[keep:]:
        tensors = list(block.parameters()) + list(block.buffers())
        parked = [(t, t.data if t.device.type == "cpu" else park(t.data.to("cpu"))) for t in tensors]
        for t, cpu in parked:
            t.data = cpu
        streamed.append((block, parked))
    ahead = None
    if os.environ.get("KUKKIRI_LTX_PREFETCH", "1") != "0" and device.type == "cuda" and streamed:
        if not all(cpu.is_pinned() for _, p in streamed for _, cpu in p):
            ahead = _Prefetch.buffered([p for _, p in streamed], device)
        elif _Prefetch.fits([p for _, p in streamed]):
            ahead = _Prefetch([p for _, p in streamed], device)
        else:
            logger.warning("kiyo-ltx: the streamed blocks differ in layout, copying them without prefetch")
    for i, (block, parked) in enumerate(streamed):
        if ahead is not None:
            block.register_forward_pre_hook(lambda _mod, _args, i=i: ahead.load(i))
            block.register_forward_hook(lambda _mod, _args, _out, i=i: ahead.unload(i))
            continue

        def load(_mod, _args, parked=parked):
            for t, cpu in parked:
                t.data = cpu.to(device, non_blocking=True)

        def unload(_mod, _args, _out, parked=parked):
            for t, cpu in parked:
                t.data = cpu

        block.register_forward_pre_hook(load)
        block.register_forward_hook(unload)
    park.release()
    torch.cuda.empty_cache()


def _merge_adapter(state: dict, adapter: Path, extra: float, device: torch.device, unmerged: dict | None = None) -> None:
    if not Path(adapter).is_file():
        raise RuntimeError(f"the kiyo-ltx adapter is missing ({adapter}); it downloads with the model or --ltx-strength")
    done = 0
    with open(adapter, "rb") as f:
        table, _, base = _header(f)

        def read(key: str, raw: bool = False) -> torch.Tensor:
            info = table.get(key)
            if info is None:
                raise RuntimeError(f"the kiyo-ltx adapter does not fit this model ({key} missing)")
            a, b = info["data_offsets"]
            f.seek(base + a)
            t = torch.frombuffer(bytearray(f.read(b - a)), dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])
            return t if raw else t.to(device, torch.float32)

        for a_key in [k for k in table if k.endswith(".lora_A.weight")]:
            name = a_key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
            if f"{name}.weight" not in state:
                raise RuntimeError(f"the kiyo-ltx adapter does not fit this model ({name})")
            if unmerged is not None and f"{name}.weight_scale" in state and state[f"{name}.weight"].device.type == "cpu":
                unmerged[name] = (read(a_key, raw=True), read(a_key.replace("lora_A", "lora_B"), raw=True))
                done += 1
                continue
            _merge_pair(state, name, read(a_key.replace("lora_A", "lora_B")) @ read(a_key) * extra, device)
            done += 1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if not done:
        raise RuntimeError("the kiyo-ltx adapter file holds no adapter pairs")


def _merge_pair(state: dict, name: str, delta: torch.Tensor, device: torch.device) -> None:
    w, sc = f"{name}.weight", f"{name}.weight_scale"
    if sc in state:
        full = state[w].to(device, torch.float32) * state[sc].to(device)[:, None] + delta
        scale = full.abs().amax(1).clamp_min(1e-12) / 127.0
        new_w, new_sc = (full / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale
    else:
        new_w, new_sc = (state[w].to(device, torch.float32) + delta).to(state[w].dtype), None
    for key, new in ((w, new_w), (sc, new_sc)):
        if new is None:
            continue
        if state[key].device == new.device:
            state[key] = new
        else:
            state[key].copy_(new)


def _dequantize(state: dict) -> None:
    for sc in [k for k in state if k.endswith(".weight_scale")]:
        w = sc.removesuffix("_scale")
        state[w] = (state[w].float() * state.pop(sc)[:, None]).to(torch.bfloat16)


def _load_transformer(path: Path, device: torch.device, keep: int | None = None,
                      adapter: tuple[Path, float] | None = None, mapped: bool = False) -> torch.nn.Module:
    from ltx_core.model.transformer import LTXVideoOnlyModelConfigurator
    from ltx_core.model.transformer.model import X0Model

    with open(path, "rb") as f:
        meta = _header(f)[1]
    with torch.device("meta"):
        model = LTXVideoOnlyModelConfigurator.from_metadata({"config": json.loads(meta["config"])})
    def on_host(name: str) -> bool:
        parts = name.removeprefix(PREFIX).split(".")
        return keep is not None and parts[0] == "transformer_blocks" and int(parts[1]) >= keep

    if keep is None and not mapped and device.type in ("cuda", "mps") and sys.platform != "win32":
        from safetensors.torch import load_file

        loaded = load_file(str(path), device=str(device))
    else:
        loaded = _read_to_device(path, device, on_host, mapped)
    state = {k.removeprefix(PREFIX): v for k, v in loaded.items()}
    del loaded
    unmerged: dict = {}
    if adapter is not None:
        _merge_adapter(state, adapter[0], adapter[1], device, unmerged if mapped else None)
    if not mapped and _nvfp4(device):
        _to_nvfp4(state, device)
        logger.info("kiyo-ltx: 4-bit weights (NVFP4)")
    if device.type == "mps" and not hasattr(torch, "_weight_int8pack_mm"):
        _dequantize(state)
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and f"{name}.weight_scale" in state:
            parent, _, child = name.rpartition(".")
            with torch.device("meta"):
                layer = NvFp4Linear if f"{name}.weight_block_scale" in state else Int8Linear
                q = layer(mod.in_features, mod.out_features, mod.bias is not None)
            setattr(model.get_submodule(parent), child, q)
    model.load_state_dict(state, strict=True, assign=True)
    for name, (a, b) in unmerged.items():
        layer = model.get_submodule(name)
        layer.register_buffer("lora_a", a)
        layer.register_buffer("lora_b", b)
        layer.lora_scale = adapter[1]
    for t in list(model.parameters()) + list(model.buffers()):
        if t.is_meta:
            raise RuntimeError("transformer tensor missing from the weights file")
    return X0Model(model).eval()


FP16_ENCODER_FP32_FROM = 5


def _fp32_norms(module: torch.nn.Module) -> None:
    for m in module.modules():
        if "norm" in type(m).__name__.lower():
            m.float()
            m.forward = (lambda f: lambda x, *a, **k: f(x.float(), *a, **k).to(x.dtype))(m.forward)


def _fp16_vae(encoder: torch.nn.Module, decoder: torch.nn.Module) -> None:
    _fp32_norms(encoder)
    _fp32_norms(decoder)
    for i, b in enumerate(encoder.down_blocks):
        if i >= FP16_ENCODER_FP32_FROM:
            b.float()
            if i == FP16_ENCODER_FP32_FROM:
                b.register_forward_pre_hook(lambda m, a: tuple(t.float() if torch.is_tensor(t) else t for t in a))
    for name in ("per_channel_statistics", "conv_norm_out", "conv_act", "conv_out"):
        getattr(encoder, name).float()


@torch.library.custom_op("kukkiri::materialize_", mutates_args=("x",))
def _materialize(x: torch.Tensor) -> None:
    return None


@_materialize.register_fake
def _materialize_fake(x):
    return None


def _materialize_res_blocks(*modules: torch.nn.Module) -> None:
    from ltx_core.model.video_vae.resnet import ResnetBlock3D

    def wrap(forward):
        def call(*args, **kwargs):
            y = forward(*args, **kwargs)
            _materialize(y)
            return y

        return call

    for module in modules:
        for m in module.modules():
            if isinstance(m, ResnetBlock3D):
                m.forward = wrap(m.forward)


def _fp16_attention(module: torch.nn.Module) -> None:

    def half(fn):
        def call(q, k, v, heads, *mask):
            m = tuple(x.half() if torch.is_tensor(x) and x.is_floating_point() else x for x in mask)
            return fn(q.half(), k.half(), v.half(), heads, *m).to(q.dtype)

        return call

    for m in module.modules():
        for name in ("attention_function", "masked_attention_function"):
            if callable(getattr(m, name, None)):
                setattr(m, name, half(getattr(m, name)))


ATTENTION_SLICE = 512


def _needs_sliced_attention(device: torch.device, dtype: torch.dtype) -> bool:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    x = torch.zeros(1, 1, 8, 64, device=device, dtype=dtype)
    try:
        with warnings.catch_warnings(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            warnings.simplefilter("ignore")
            torch.nn.functional.scaled_dot_product_attention(x, x, x)
    except RuntimeError as e:
        return "No available kernel" in str(e)
    return False


def _sliced_attention(module: torch.nn.Module) -> None:

    def sliced(fn):
        def call(q, k, v, heads):
            if q.shape[1] <= ATTENTION_SLICE:
                return fn(q, k, v, heads)
            return torch.cat([fn(part, k, v, heads) for part in q.split(ATTENTION_SLICE, dim=1)], dim=1)

        return call

    for m in module.modules():
        if callable(getattr(m, "attention_function", None)):
            m.attention_function = sliced(m.attention_function)


class _Parked:

    def __init__(self, module: torch.nn.Module, device: torch.device) -> None:
        park = _HostPark()
        self.device = device
        self.tensors = [(t, park(t.data.to("cpu"))) for t in list(module.parameters()) + list(module.buffers())]
        park.release()
        self.__exit__()

    def __enter__(self) -> None:
        for t, cpu in self.tensors:
            t.data = cpu.to(self.device, non_blocking=True)

    def __exit__(self, *exc) -> None:
        for t, cpu in self.tensors:
            t.data = cpu


def _kitchen_attention(module: torch.nn.Module) -> bool:
    try:
        import comfy_kitchen
    except ImportError:
        return False
    check = getattr(comfy_kitchen, "int8_attention_is_available", None)
    if not (callable(check) and callable(getattr(comfy_kitchen, "int8_attention", None)) and check()):
        return False

    def call(q, k, v, heads):
        b, _, d = q.shape
        q, k, v = (t.view(b, -1, heads, d // heads).transpose(1, 2) for t in (q, k, v))
        return comfy_kitchen.int8_attention(q, k, v).transpose(1, 2).reshape(b, -1, d)

    for name, m in module.named_modules():
        if name.endswith(".attn1") and callable(getattr(m, "attention_function", None)):
            m.attention_function = call
    return True


VAE_TILE_FRAMES, VAE_TILE_OVERLAP = 40, 16
VAE_TILE_FRAMES_WHOLE = 32


def _vae_tiles(low_memory: bool = False, frames: int = VAE_TILE_FRAMES):
    env = os.environ.get("KUKKIRI_LTX_VAE_TILES")
    if not (env == "1" if env else rocm() or low_memory):
        return None
    from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig

    return TileSizeConfig(frames=DimensionSizeConfig(tile_size=frames, overlap=VAE_TILE_OVERLAP))


def _any_length(compiled, plain):

    def call(sample, *args, **kwargs):
        if sample.shape[2] == 1:
            return plain(sample, *args, **kwargs)
        torch._dynamo.maybe_mark_dynamic(sample, 2)
        return compiled(sample, *args, **kwargs)

    return call


CONVERT_FRAMES = 8


def pad_len(n: int) -> int:
    return 8 * -(-(n - 1) // 8) + 1


class LtxRestorer:
    canvas = 512

    def __init__(self, weights_dir: str | Path, device: str = "cuda", compile: bool = True,
                 resident_blocks: int | None = None, strength: float = 1.0, adapter: Path | None = None,
                 map_blocks: bool = False, version: str | None = None, low_memory: bool = False) -> None:
        from ltx_core.model.video_vae.memory_efficient_decode import disable_memory_efficient_decode
        from ltx_pipelines.utils.blocks import ImageConditioner, VideoDecoder

        from kukkiri.weights import adapter_extra, lora_path, ltx_paths

        tr, vae, prompt = ltx_paths(Path(weights_dir), version)
        extra = adapter_extra(version, strength)
        from kukkiri import health

        health.pinned.update(bytes=0, refused="")
        self.weights_dir, self.compiled, self.resident_blocks = weights_dir, compile, resident_blocks
        self.any_length = False
        self.strength, self.adapter, self.map_blocks, self.version = strength, adapter, map_blocks, version
        self.low_memory = low_memory
        self.device, self.dtype = torch.device(device), torch.bfloat16
        older = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] < 8
        self.vae_dtype = torch.float16 if older else self.dtype
        self.context = load_file(str(prompt))["video_encoding"].to(self.device, self.dtype)
        try:
            self.model = _load_transformer(tr, self.device, resident_blocks, (adapter or lora_path(weights_dir, version), extra) if extra else None,
                                           map_blocks)
        except MemoryError as e:
            raise MemoryError("kiyo-ltx ran out of system memory: on this GPU it keeps part of the model in RAM (up to about "
                              "12 GB). Close other programs, or use kiyo-v4") from e
        self.encoder = ImageConditioner(str(vae), self.vae_dtype, self.device)._encoder_builder.build(
            device=self.device, dtype=self.vae_dtype
        ).eval()
        dec = VideoDecoder(str(vae), self.vae_dtype, self.device)._prepared_builder().build(
            device=self.device, dtype=self.vae_dtype
        )
        self.decoder = disable_memory_efficient_decode(dec.eval())
        if not older and os.environ.get("KUKKIRI_LTX_KITCHEN", "1") != "0":
            from kukkiri import vae_conv

            if vae_conv.replace(self.encoder, self.decoder):
                logger.info("kiyo-ltx: the VAE's 3x3x3 convolutions on comfy-kitchen's fp16 kernel")
        if older:
            _fp16_attention(self.model)
            _fp16_vae(self.encoder, self.decoder)
        elif self.device.type == "cuda" and _needs_sliced_attention(self.device, self.dtype):
            _sliced_attention(self.model)
            logger.info("kiyo-ltx: no memory-efficient attention on this GPU, computing it in slices (slower)")
        if not older and os.environ.get("KUKKIRI_LTX_KITCHEN", "1") != "0" and _kitchen_attention(self.model):
            logger.info("kiyo-ltx: self-attention on comfy-kitchen's int8 kernel")
        if compile:
            from ltx_core.model.transformer.compiling import CompilationConfig, compile_transformer

            compile_transformer(self.model.velocity_model, CompilationConfig())
            if os.environ.get("KUKKIRI_LTX_MATERIALIZE", "1") != "0":
                _materialize_res_blocks(self.encoder, self.decoder)
            self.encoder = torch.compile(self.encoder)
            decode = self.decoder.forward
            self.decoder.forward = torch.compile(decode)
            self.any_length = self.device.type == "cuda" and not rocm()
            if self.any_length:
                self.decoder.forward = _any_length(self.decoder.forward, decode)
        self.encode = _any_length(self.encoder, self.encoder._orig_mod) if self.any_length else self.encoder
        if resident_blocks is not None and resident_blocks < len(self.model.velocity_model.transformer_blocks):
            _stream_blocks(self.model.velocity_model.transformer_blocks, resident_blocks, self.device)
        self.encoder_on_gpu = self.decoder_on_gpu = contextlib.nullcontext()
        if low_memory:
            self.encoder_on_gpu, self.decoder_on_gpu = _Parked(self.encoder, self.device), _Parked(self.decoder, self.device)
            torch.cuda.empty_cache()

    def warm(self, n_frames: int) -> None:
        if self.device.type == "mps":
            return
        self._warming = True
        try:
            self._warm_clips(n_frames)
            failed = None
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            if not self.compiled or "OUT_OF_MEMORY" in str(e) or "out of memory" in str(e):
                raise
            failed = str(e).strip().splitlines()[-1][:300]
        if failed is not None:
            import logging

            logging.getLogger(__name__).warning(f"kiyo-ltx: compiling failed, continuing uncompiled (slower): {failed}")
            torch._dynamo.reset()
            for k in ("model", "encoder", "encode", "decoder", "context", "encoder_on_gpu", "decoder_on_gpu"):
                setattr(self, k, None)
            gc.collect()
            torch.cuda.empty_cache()
            torch._C._host_emptyCache()
            self.__init__(self.weights_dir, str(self.device), compile=False, resident_blocks=self.resident_blocks,
                          strength=self.strength, adapter=self.adapter, map_blocks=self.map_blocks, version=self.version,
                          low_memory=self.low_memory)
            self._warming = True
            self._warm_clips(n_frames)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._warming = False

    def _warm_clips(self, n_frames: int) -> None:
        from kukkiri.geometry import LEAD

        blank = np.zeros((n_frames, self.canvas, self.canvas, 3), np.uint8)
        if not self.any_length:
            self.restore_canvas(blank)
        self.restore_canvas(blank, blank[:LEAD])

    def restore_clip(self, tr, sp, cc, lead=None) -> np.ndarray:
        return self.restore_canvas(cc.crops, lead)

    @torch.inference_mode()
    def restore_canvas(self, crops, lead=None) -> np.ndarray:
        from kukkiri import limits
        from kukkiri.device import gpu_lock

        token = None if getattr(self, "_warming", False) else limits.begin()
        try:
            try:
                with gpu_lock():
                    return self._restore_canvas(crops, lead)
            except torch.OutOfMemoryError:
                pass
            gc.collect()
            torch.cuda.empty_cache()
            logger.warning("kiyo-ltx: a clip ran out of GPU memory; cache cleared, trying it once more")
            with gpu_lock():
                return self._restore_canvas(crops, lead)
        finally:
            limits.end(token)

    def _drain(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _restore_canvas(self, crops, lead=None) -> np.ndarray:
        from ltx_core.components.diffusion_steps import EulerDiffusionStep
        from ltx_core.components.noisers import GaussianNoiser
        from ltx_core.components.patchifiers import VideoLatentPatchifier
        from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
        from ltx_core.conditioning.types.reference_video_cond import VideoConditionByReferenceLatent
        from ltx_core.tools import VideoLatentTools
        from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape, VideoPixelShape
        from ltx_pipelines.utils.blocks.diffusion_stage import _build_state
        from ltx_pipelines.utils.denoisers import SimpleDenoiser
        from ltx_pipelines.utils.helpers import create_initial_video_latent
        from ltx_pipelines.utils.samplers import _step_state
        from ltx_pipelines.utils.types import ModalitySpec

        import time

        from kukkiri import health

        t0 = time.time()
        x = crops if isinstance(crops, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(crops))
        x = x.to(self.device).flip(-1)
        n, h, w = x.shape[:3]
        m = pad_len(n)
        if m > n:
            x = torch.cat([x, x[-1:].expand(m - n, -1, -1, -1)])
        video = torch.cat([(part.float() / 127.5 - 1.0).to(self.vae_dtype) for part in x.split(CONVERT_FRAMES)])
        del x
        video = video.permute(3, 0, 1, 2)[None]
        per_tile = VAE_TILE_FRAMES_WHOLE if self.low_memory and h * w > self.canvas**2 else VAE_TILE_FRAMES
        tiles = _vae_tiles(self.low_memory, per_tile) if m > per_tile + 1 else None
        with self.encoder_on_gpu:
            ref = (self.encode(video) if tiles is None else self.encoder.tiled_encode(video, tiles)).to(self.dtype)
            conds = [VideoConditionByReferenceLatent(ref)]
            if lead is not None:
                y = lead if isinstance(lead, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(lead))
                y = (y.to(self.device).flip(-1).permute(3, 0, 1, 2)[None].float() / 127.5 - 1.0).to(self.vae_dtype)
                conds.insert(0, VideoConditionByLatentIndex(self.encode(y).to(self.dtype), LEAD_STRENGTH, 0))
        if self.resident_blocks is not None:
            del video
            self._drain()
            torch.cuda.empty_cache()
        sf = SpatioTemporalScaleFactors.default()
        latent = create_initial_video_latent(
            pixel_shape=VideoPixelShape(batch=1, frames=m, height=h, width=w, fps=FPS),
            device=self.device,
            dtype=self.dtype,
            scale_factors=sf,
        )
        spec = ModalitySpec(
            latent=latent, conditioning_fps=FPS, context=self.context, conditionings=conds
        )
        tools = VideoLatentTools(
            VideoLatentPatchifier(patch_size=1), VideoLatentShape.from_torch_shape(latent.shape), FPS, scale_factors=sf
        )
        g = torch.Generator(device=self.device).manual_seed(SEED)
        state = _build_state(spec, tools, GaussianNoiser(generator=g), self.dtype, self.device)
        sigmas = torch.tensor(SIGMAS)
        for i in range(len(SIGMAS) - 1):
            res, _ = SimpleDenoiser()(self.model, state, None, sigmas.to(self.device), i, self.context, None)
            state = _step_state(state, res.denoised, EulerDiffusionStep(), sigmas, i)
        out = tools.unpatchify(tools.clear_conditioning(state)).latent
        if not torch.isfinite(out).all():
            raise RuntimeError("kiyo-ltx produced invalid values (NaN): please report this with the log")
        if self.resident_blocks is not None:
            del state, res, spec
            self._drain()
            torch.cuda.empty_cache()
        parts = []
        with self.decoder_on_gpu:
            for frames in self.decoder.decode_video(out.to(self.vae_dtype), tiles, g):
                frames = frames[: n - sum(map(len, parts))]
                if not torch.isfinite(frames).all():
                    raise RuntimeError("kiyo-ltx produced invalid values (NaN): please report this with the log")
                parts += [(part.float().clamp(0, 1) * 255 + 0.5).to(torch.uint8) for part in frames.split(CONVERT_FRAMES)]
        out = torch.cat(parts).flip(-1)
        self._drain()
        out = out.cpu().numpy()
        if self.resident_blocks is not None:
            del frames, parts
            torch.cuda.empty_cache()
        if not getattr(self, "_warming", False):
            health.ltx_seconds.append(time.time() - t0)
        return out
