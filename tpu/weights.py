"""Zero-PyTorch safetensors loader, LoRA merger, and weight download wrapper for TPU/JAX.

Reuses ``kukkiri.weights`` for Hugging Face downloads, SHA-256 verification, and
shared-file layout, while reading safetensors directly into NumPy/JAX arrays with
native BF16 support (via uint16 bitcast) and zero PyTorch dependency.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from kukkiri import weights as kweights

logger = logging.getLogger(__name__)

_ST_DTYPE_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "F64": np.float64,
    "I8": np.int8,
    "U8": np.uint8,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "BOOL": np.bool_,
    "BF16": np.uint16,  # bitcast to jnp.bfloat16 when converting to JAX
}


def read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int]:
    """Read only the JSON header and metadata of a safetensors file without loading data."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    meta = header.pop("__metadata__", None) or {}
    return header, meta, 8 + n


def read_safetensors_numpy(
    path: Path,
    *,
    prefix: str = "",
    keep_fn=None,
    mmap: bool = False,
) -> tuple[dict[str, tuple[np.ndarray, str]], dict[str, Any]]:
    """Read tensors from safetensors into raw NumPy arrays (BF16 kept as uint16 views).

    With mmap=True tensors are read-only views of one file mapping, paged in on demand.
    Returns ``(tensors, metadata)`` where ``tensors[stripped_key] = (np_array, st_dtype_str)``.
    """
    header, meta, base = read_safetensors_header(path)
    out: dict[str, tuple[np.ndarray, str]] = {}
    with open(path, "rb") as f:
        mapping = np.memmap(f, mode="r", dtype=np.uint8) if mmap else None
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if prefix and not name.startswith(prefix):
                continue
            stripped = name.removeprefix(prefix) if prefix else name
            if keep_fn is not None and not keep_fn(stripped):
                continue
            a, b = info["data_offsets"]
            dtype_str = info["dtype"]
            np_dtype = _ST_DTYPE_TO_NP[dtype_str]
            if mapping is not None:
                if a < 0 or b < a or base + b > mapping.size:
                    raise ValueError(f"Invalid safetensors offsets for {name}")
                raw = mapping[base + a : base + b]
                arr = np.frombuffer(raw, dtype=np_dtype)
            else:
                f.seek(base + a)
                arr = np.fromfile(f, dtype=np_dtype, count=(b - a) // np.dtype(np_dtype).itemsize)
            arr = arr.reshape(info["shape"])
            out[stripped] = (arr, dtype_str)
    return out, meta


def raw_to_jax(arr: np.ndarray, dtype_str: str, target_dtype: jnp.dtype | None = None) -> jax.Array:
    """Convert a raw NumPy array + safetensors dtype tag into a JAX array."""
    if dtype_str == "BF16":
        x = jnp.asarray(arr.view(jnp.bfloat16))
    else:
        x = jnp.asarray(arr)
    if target_dtype is not None and x.dtype != target_dtype:
        x = x.astype(target_dtype)
    return x


def raw_to_f32_np(arr: np.ndarray, dtype_str: str) -> np.ndarray:
    """Convert raw NumPy array (including uint16-encoded BF16) to FP32 NumPy array on CPU."""
    if dtype_str == "BF16":
        u32 = arr.astype(np.uint32) << 16
        return u32.view(np.float32)
    return arr.astype(np.float32, copy=False)


@partial(jax.jit, donate_argnums=(0, 1))
def merge_stacked_lora(weights, scales, a, b, strength):
    """Merge into final [layers, in, out] INT8 buffers, one layer at a time.

    The second adapter dimension is the number of projections (1, KV or QKV).
    Donating the stacked weights lets XLA update each layer in place. Only a
    single layer's delta is live, and no merged matrix returns to the host.
    """
    def update(i, state):
        w, sc = state
        delta = jnp.matmul(b[i].astype(jnp.float32), a[i].astype(jnp.float32))
        delta = delta.reshape(-1, w.shape[1]).T
        full = w[i].astype(jnp.float32) * sc[i][None, :] + delta * strength
        scale = jnp.maximum(jnp.max(jnp.abs(full), axis=0), 1e-12) / 127.0
        quant = jnp.clip(jnp.round(full / scale[None, :]), -127, 127).astype(jnp.int8)
        return (
            jax.lax.dynamic_update_index_in_dim(w, quant, i, axis=0),
            jax.lax.dynamic_update_index_in_dim(sc, scale, i, axis=0),
        )

    return jax.lax.fori_loop(0, weights.shape[0], update, (weights, scales))


def merge_lora_into_state_numpy(
    state: dict[str, tuple[np.ndarray, str]],
    adapter_path: Path,
    extra: float,
) -> int:
    """Merge a kiyo-ltx LoRA adapter into INT8/BF16 weights in-place on host RAM.

    Matches ``kukkiri.ltx._merge_adapter`` and ``_merge_pair``:
    - Computes ``delta = (lora_B @ lora_A) * extra`` in FP32.
    - If target weight is INT8 with ``weight_scale``, dequantizes -> adds delta ->
      requantizes per-output-channel to INT8 with updated FP32 ``weight_scale``.
    - Uses JAX on TPU/accelerator for the matmul when available for high speed.
    """
    if extra == 0.0:
        return 0
    if not Path(adapter_path).is_file():
        raise RuntimeError(
            f"the kiyo-ltx adapter is missing ({adapter_path}); download it with the model weights"
        )
    lora_tensors, _ = read_safetensors_numpy(adapter_path, mmap=True)
    done = 0

    @jax.jit
    def _merge_int8_batch_jit(w_i8, w_sc, lora_a, lora_b, scale_f):
        def _one(wi, ws, la, lb):
            delta = jnp.matmul(lb.astype(jnp.float32), la.astype(jnp.float32)) * scale_f
            full = wi.astype(jnp.float32) * ws.astype(jnp.float32)[:, None] + delta
            max_abs = jnp.maximum(jnp.max(jnp.abs(full), axis=1), 1e-12)
            inv_scale = 127.0 / max_abs
            new_scale = max_abs * (1.0 / 127.0)
            new_w = jnp.clip(jnp.round(full * inv_scale[:, None]), -127.0, 127.0).astype(jnp.int8)
            return new_w, new_scale.astype(jnp.float32)

        return jax.vmap(_one)(w_i8, w_sc, lora_a, lora_b)

    @jax.jit
    def _merge_fp_batch_jit(w_fp, lora_a, lora_b, scale_f):
        def _one(wf, la, lb):
            delta = jnp.matmul(lb.astype(jnp.float32), la.astype(jnp.float32)) * scale_f
            return wf.astype(jnp.float32) + delta

        return jax.vmap(_one)(w_fp, lora_a, lora_b)

    # Group LoRA pairs by (quant_mode, w_shape, a_shape, b_shape, a_dt, b_dt) so identical shapes
    # across the 48 transformer layers merge in batched jax.vmap chunks instead of per-pair syncs.
    groups: dict[tuple, list[tuple[str, str, str, str | None]]] = {}
    for a_key in [k for k in lora_tensors if k.endswith(".lora_A.weight")]:
        name = a_key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
        w_key = f"{name}.weight"
        sc_key = f"{name}.weight_scale"
        if w_key not in state:
            raise RuntimeError(f"the kiyo-ltx adapter does not fit this model ({name} missing)")
        b_key = a_key.replace("lora_A", "lora_B")
        w_arr, w_dt = state[w_key]
        a_arr, a_dt = lora_tensors[a_key]
        b_arr, b_dt = lora_tensors[b_key]
        is_int8 = sc_key in state
        sig = ("I8" if is_int8 else w_dt, w_arr.shape, a_arr.shape, b_arr.shape, a_dt, b_dt)
        groups.setdefault(sig, []).append((a_key, b_key, w_key, sc_key if is_int8 else None))

    scale_f = jnp.float32(extra)
    # Cap temporary FP32 working set per batch at ~1 GiB (delta + full = ~8 bytes/elem)
    max_batch_bytes = 1 << 30
    for sig, items in groups.items():
        mode_tag, w_shape, _, _, a_dt, b_dt = sig
        elem_bytes = max(int(w_shape[0]) * int(w_shape[1]) * 8, 1)
        chunk_size = max(1, min(16, max_batch_bytes // elem_bytes))

        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            a_stack = np.stack([lora_tensors.pop(a_k)[0] for a_k, _, _, _ in chunk], axis=0)
            b_stack = np.stack([lora_tensors.pop(b_k)[0] for _, b_k, _, _ in chunk], axis=0)
            a_jax = raw_to_jax(a_stack, a_dt)
            b_jax = raw_to_jax(b_stack, b_dt)
            del a_stack, b_stack

            if mode_tag == "I8":
                w_stack = np.stack([state[w_k][0] for _, _, w_k, _ in chunk], axis=0)
                sc_stack = np.stack([raw_to_f32_np(*state[sc_k]) for _, _, _, sc_k in chunk], axis=0)
                new_w, new_sc = _merge_int8_batch_jit(
                    jnp.asarray(w_stack, dtype=jnp.int8),
                    jnp.asarray(sc_stack, dtype=jnp.float32),
                    a_jax,
                    b_jax,
                    scale_f,
                )
                new_w_np = np.asarray(new_w, dtype=np.int8)
                new_sc_np = np.asarray(new_sc, dtype=np.float32)
                for j, (_, _, w_key, sc_key) in enumerate(chunk):
                    state[w_key] = (np.ascontiguousarray(new_w_np[j]), "I8")
                    state[sc_key] = (np.ascontiguousarray(new_sc_np[j]), "F32")
            else:
                w_dt = mode_tag
                w_stack = np.stack([state[w_k][0] for _, _, w_k, _ in chunk], axis=0)
                merged = _merge_fp_batch_jit(raw_to_jax(w_stack, w_dt), a_jax, b_jax, scale_f)
                if w_dt == "BF16":
                    u16 = np.asarray(
                        jax.lax.bitcast_convert_type(merged.astype(jnp.bfloat16), jnp.uint16),
                        dtype=np.uint16,
                    )
                    for j, (_, _, w_key, _) in enumerate(chunk):
                        state[w_key] = (np.ascontiguousarray(u16[j]), "BF16")
                else:
                    merged_np = np.asarray(merged, dtype=_ST_DTYPE_TO_NP[w_dt])
                    for j, (_, _, w_key, _) in enumerate(chunk):
                        state[w_key] = (np.ascontiguousarray(merged_np[j]), w_dt)
            done += len(chunk)

    if not done:
        raise RuntimeError("the kiyo-ltx adapter file holds no adapter pairs")
    logger.info("TPU weights: merged %d LoRA pairs in %d shape groups (extra=%.3f)", done, len(groups), extra)
    return done


_PARALLEL_MIN_BYTES = 64 * 1024 * 1024
_DOWNLOAD_RETRIES = 8
_READ_TIMEOUT_S = 60


def _hf_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build HTTP headers for Hugging Face downloads, adding optional HF_TOKEN if set."""
    headers: dict[str, str] = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    if extra:
        headers.update(extra)
    return headers


def fetch_remote_safetensors_header(
    url: str,
    *,
    timeout: float = 30.0,
    initial_bytes: int = 262_144,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fetch only the JSON header (~100-200 KB) of a remote safetensors file via HTTP Range."""
    end = max(initial_bytes - 1, 7)
    req = urllib.request.Request(url, headers=_hf_headers({"Range": f"bytes=0-{end}"}))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        buf = r.read(initial_bytes)
    if len(buf) < 8:
        raise RuntimeError(f"Short safetensors header read ({len(buf)} bytes) from {url}")
    header_len = int.from_bytes(buf[:8], "little")
    need = 8 + header_len
    if len(buf) < need:
        req2 = urllib.request.Request(url, headers=_hf_headers({"Range": f"bytes={len(buf)}-{need - 1}"}))
        with urllib.request.urlopen(req2, timeout=timeout) as r2:
            buf += r2.read(need - len(buf))
    if len(buf) < need:
        raise RuntimeError(f"Truncated safetensors header ({len(buf)} < {need} bytes) from {url}")
    header = json.loads(buf[8:need].decode("utf-8"))
    meta = header.pop("__metadata__", None) or {}
    return header, meta


def _supports_http_range(url: str, timeout: float = 20.0) -> bool:
    req = urllib.request.Request(url, headers=_hf_headers({"Range": "bytes=0-0"}))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 206
    except OSError:
        return False


def _download_single_stream(
    url: str,
    part: Path,
    size: int,
    *,
    retries: int = _DOWNLOAD_RETRIES,
    wait_s: float = 3.0,
    log=print,
) -> tuple[str, int]:
    h, got = hashlib.sha256(), 0
    if part.exists() and part.stat().st_size <= size:
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
                got += len(block)
    else:
        part.unlink(missing_ok=True)
    failures = 0
    while got < size:
        extra = {"Range": f"bytes={got}-"} if got else None
        req = urllib.request.Request(url, headers=_hf_headers(extra))
        try:
            with urllib.request.urlopen(req, timeout=_READ_TIMEOUT_S) as r:
                if got and r.status != 206:
                    h, got = hashlib.sha256(), 0
                with open(part, "ab" if got else "wb") as f:
                    for block in iter(lambda: r.read(1 << 20), b""):
                        f.write(block)
                        h.update(block)
                        got += len(block)
                        failures = 0
            if got < size:
                raise ConnectionError("the connection closed early")
        except (OSError, urllib.error.URLError, ConnectionError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
                raise RuntimeError(f"download refused for {url.rsplit('/', 1)[-1]} (HTTP {e.code})") from e
            failures += 1
            if failures > retries:
                raise RuntimeError(f"download stopped at {got / 1e9:.2f}/{size / 1e9:.2f} GB ({e})") from e
            log(f"retrying {part.name} at {got / 1e6:.0f}/{size / 1e6:.0f} MB ({e})...")
            time.sleep(wait_s)
    return h.hexdigest(), got


def _download_range_parallel(
    url: str,
    part: Path,
    size: int,
    *,
    chunks: int = 8,
    retries: int = _DOWNLOAD_RETRIES,
    wait_s: float = 3.0,
    log=print,
    progress_cb: Callable[[int], None] | None = None,
) -> tuple[str, int]:
    """Download a large file via concurrent HTTP Range streams, then verify SHA-256."""
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, "wb") as f:
        f.truncate(size)

    chunk_size = (size + chunks - 1) // chunks
    ranges = [
        (i * chunk_size, min(size, (i + 1) * chunk_size) - 1)
        for i in range(chunks)
        if i * chunk_size < size
    ]

    def _fetch_chunk(start: int, end: int) -> int:
        pos = start
        failures = 0
        expected = end - start + 1
        with open(part, "r+b") as f:
            while pos <= end:
                req = urllib.request.Request(url, headers=_hf_headers({"Range": f"bytes={pos}-{end}"}))
                try:
                    with urllib.request.urlopen(req, timeout=_READ_TIMEOUT_S) as r:
                        if r.status != 206:
                            raise ConnectionError(f"expected HTTP 206 for Range request, got {r.status}")
                        f.seek(pos)
                        for block in iter(lambda: r.read(1 << 20), b""):
                            remain = end - pos + 1
                            if len(block) > remain:
                                block = block[:remain]
                            f.write(block)
                            pos += len(block)
                            if progress_cb is not None:
                                progress_cb(len(block))
                            failures = 0
                            if pos > end:
                                break
                    if pos <= end:
                        raise ConnectionError("chunk connection closed early")
                except (OSError, urllib.error.URLError, ConnectionError, http.client.HTTPException) as e:
                    if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
                        raise RuntimeError(f"download refused for {url.rsplit('/', 1)[-1]} (HTTP {e.code})") from e
                    failures += 1
                    if failures > retries:
                        raise RuntimeError(f"chunk {start}-{end} failed after {retries} retries: {e}") from e
                    time.sleep(wait_s)
        return expected

    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        futs = [pool.submit(_fetch_chunk, s, e) for s, e in ranges]
        total = sum(f.result() for f in futs)

    h = hashlib.sha256()
    with open(part, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest(), total


def download_weights_fast(
    dest: Path,
    version: str = kweights.VERSION,
    *,
    detector: str | None = None,
    base_url: str | None = None,
    repair: bool = False,
    ltx_only: bool = False,
    log=print,
    max_file_workers: int = 4,
    range_chunks: int = 8,
    on_file_ready: Callable[[str, Path], None] | None = None,
    on_transformer_header: Callable[[dict[str, dict[str, Any]], dict[str, Any]], None] | None = None,
) -> Path:
    """Parallel Hugging Face weight downloader matching ``kukkiri.weights`` layout and SHA-256 checks.

    - Supports optional ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` (not required for public repos).
    - Downloads small metadata/ONNX/prompt files concurrently alongside multi-stream HTTP Range
      transfers for large safetensors files (>= 64 MB).
    - Invokes ``on_transformer_header(header, meta)`` as soon as the ~150 KB safetensors header
      is fetched and ``on_file_ready(key, path)`` as each file lands on disk, allowing XLA
      precompilation to overlap with the network download.
    """
    if detector is not None:
        kweights.select_detector(detector)
    version = kweights.version_of(version)
    base = (base_url or f"{kweights._base()}/{version}").rstrip("/")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    kweights.adopt(dest, version, log)
    kweights._stamp_release_onnx(dest, version)

    table = kweights.files(version)
    root = base[: -len(version) - 1] if base.endswith(f"/{version}") else None
    remote = {Path(p).name: p for p in kweights.PUBLISHED.get(version, {}).values()} if root else {}
    keys = dict(zip(table, kweights.RELEASES[version][1]))

    def _file_url(name: str) -> str:
        return f"{root}/{remote[name]}" if name in remote else f"{base}/{name}"

    if ltx_only and kweights.is_ltx(version):
        allowed_keys = {"transformer.safetensors", "vae.safetensors", "prompt.safetensors", "lora.safetensors"}
    else:
        allowed_keys = set(kweights.RELEASES[version][1].keys())

    if repair:
        bad = set(kweights.verify(dest, version))
        todo = [n for n in table if n in bad and keys[n] in allowed_keys]
    else:
        todo = [
            n
            for n, (local, _, _) in table.items()
            if keys[n] in allowed_keys
            and kweights._needed(dest, version, keys[n])
            and not kweights.place(dest, version, local).is_file()
            and (kweights.NEEDS_ONNX or not local.endswith(".onnx"))
        ]

    # Notify caller immediately for any files already on disk (useful for overlapped XLA precompile)
    if on_file_ready is not None:
        for name, (local, _, _) in table.items():
            if keys[name] not in allowed_keys or name in todo:
                continue
            existing = kweights.place(dest, version, local)
            if existing.is_file():
                on_file_ready(keys[name], existing)

    if on_transformer_header is not None and "transformer.safetensors" in allowed_keys:
        tr_name = next((n for n in table if keys[n] == "transformer.safetensors"), None)
        if tr_name is not None:
            tr_target = kweights.place(dest, version, table[tr_name][0])
            try:
                if tr_target.is_file():
                    hdr, meta, _ = read_safetensors_header(tr_target)
                else:
                    hdr, meta = fetch_remote_safetensors_header(_file_url(tr_name))
                on_transformer_header(hdr, meta)
            except Exception as e:
                logger.warning("TPU precompile: could not fetch transformer header early: %s", e)

    if not todo:
        log(f"weights kiyo-{version} ready in {dest}")
        return dest

    total_bytes = sum(table[n][1] for n in todo)
    log(
        f"downloading {len(todo)} file(s) ({total_bytes / 1e9:.2f} GB) into {dest} "
        f"(parallel={max_file_workers}, range_chunks={range_chunks})"
    )

    progress_lock = threading.Lock()
    done_bytes = 0
    last_report = [0.0]
    t_start = time.time()

    def _add_progress(n_bytes: int) -> None:
        nonlocal done_bytes
        with progress_lock:
            done_bytes += n_bytes
            now = time.time()
            if now - last_report[0] >= 2.0 or done_bytes >= total_bytes:
                last_report[0] = now
                elapsed = max(now - t_start, 1e-3)
                mbps = done_bytes / elapsed / 1e6
                pct = 100.0 * min(done_bytes, total_bytes) / max(total_bytes, 1)
                print(
                    f"\rdownload: {pct:5.1f}% ({done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB, {mbps:.1f} MB/s)",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )

    def _download_one(name: str) -> None:
        local, size, sha = table[name]
        target = kweights.place(dest, version, local)
        part = target.with_name(f"{target.name}.part")
        part.parent.mkdir(parents=True, exist_ok=True)
        url = _file_url(name)
        use_parallel = size >= _PARALLEL_MIN_BYTES and range_chunks > 1 and _supports_http_range(url)
        if use_parallel:
            digest, got = _download_range_parallel(
                url, part, size, chunks=range_chunks, log=log, progress_cb=_add_progress,
            )
        else:
            digest, got = _download_single_stream(url, part, size, log=log)
            _add_progress(got)
        if got != size or digest != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: download mismatch (size {got}/{size}, sha256 {digest})")
        part.replace(target)
        if on_file_ready is not None:
            on_file_ready(keys[name], target)

    # Launch small/medium files first (prompt, ONNX, VAE) alongside the huge transformer so
    # precompilation gets ONNX + VAE within seconds while transformer saturates bandwidth.
    ordered = sorted(todo, key=lambda n: table[n][1])
    big = [n for n in ordered if table[n][1] >= 1024 * 1024 * 1024]
    small = [n for n in ordered if n not in big]
    # Submit the biggest file immediately alongside small files so the 13+ GB transfer starts at t=0.
    schedule = ([big[-1]] if big else []) + small + big[:-1]

    with ThreadPoolExecutor(max_workers=max(1, min(max_file_workers, len(schedule)))) as pool:
        futs = {pool.submit(_download_one, name): name for name in schedule}
        for fut in as_completed(futs):
            fut.result()

    print(file=sys.stderr)
    elapsed = time.time() - t_start
    log(f"weights kiyo-{version} ready in {dest} ({total_bytes / 1e9:.2f} GB in {elapsed:.1f}s)")
    return dest


_ORIG_KWEIGHTS_DOWNLOAD = kweights.download


def ensure_weights(
    weights_dir: Path | None,
    model: str = "kiyo-ltx-v1.2",
    *,
    detector: str | None = None,
    download_missing: bool = True,
    ltx_only: bool = False,
    strength: float = 1.0,
    log=print,
) -> tuple[Path, str]:
    """Ensure model weights exist on disk (using fast parallel download when not monkeypatched)."""
    if detector is not None:
        kweights.select_detector(detector)
    version = kweights.version_of(model)
    dest = Path(weights_dir) if weights_dir else kweights.default_dir(version)
    if download_missing:
        extra = kweights.adapter_extra(version, strength) if kweights.is_ltx(version) else 0.0
        if ltx_only and kweights.is_ltx(version):
            # Full-frame and model-only benchmarks can run from a standalone
            # LTX directory, without downloading unrelated detector files.
            required = list(kweights.ltx_paths(dest, version))
            if extra and kweights.has_adapter(version):
                required.append(kweights.lora_path(dest, version))
            missing = any(not path.is_file() for path in required)
        else:
            missing = bool(kweights.missing(dest, version))
        if missing:
            if kweights.download is _ORIG_KWEIGHTS_DOWNLOAD:
                download_weights_fast(dest, version=version, detector=detector, ltx_only=ltx_only, log=log)
            else:
                kweights.download(dest, version=version, log=log)
        if extra and version in kweights.LORAS:
            kweights.fetch_lora(dest, version, log=log)
    return dest, version


def detector_onnx_path(weights_dir: Path, version: str) -> Path:
    """Locate the official exported RF-DETR FP16 ONNX model for restoration."""
    d = Path(weights_dir)
    rel = kweights.onnx_name(version)
    own = kweights.own_restore_detector(d, version)
    if own is not None:
        cand_own = own / rel
        if cand_own.is_file():
            return cand_own
    row = kweights.RELEASES.get(version, ("", {}))[1].get("detector-restore-b32-fp16.onnx")
    if row is not None:
        cand_rel = kweights.place(d, version, row[0])
        if cand_rel.is_file():
            return cand_rel
    rdir = kweights.restore_detector_dir(d, version)
    cand = rdir / rel
    if cand.is_file():
        return cand
    cand2 = d / rel
    if cand2.is_file():
        return cand2
    # Fallback search for any .onnx inside restore_detector_dir or weights_dir
    for base in (rdir, d):
        if base.is_dir():
            found = sorted(base.rglob("*.onnx"))
            if found:
                return found[0]
    raise FileNotFoundError(
        f"No RF-DETR ONNX model found under {weights_dir}. Run `python -m tpu download-weights --model kiyo-{version}`."
    )
