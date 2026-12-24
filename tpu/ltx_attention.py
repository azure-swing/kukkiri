"""Forward-only, noncausal attention for kiyo-ltx on TPU v6e.

LTX concatenates [target, reference] before self-attention. Both halves
have the same valid prefix, and queries attend across both halves. Text
cross-attention instead has one contiguous sequence of keys. No quadratic
mask, bias or attention matrix is passed between kernels.

The TPU kernel streams KV through VMEM for a single query tile and head.
The portable implementation uses the same FP32 online softmax recurrence
with lax.scan, including on machines without a Pallas TPU compiler.
"""

from __future__ import annotations

import math
import os
from typing import Literal

import jax
import jax.numpy as jnp
from jax import lax

AttentionBackend = Literal["auto", "pallas", "flash", "jax"]


def _active(keys, valid, split: int):
    if not split:
        return keys < valid
    return (keys < valid) | ((keys >= split) & (keys < split + valid))


def _intersects(start, size: int, valid, split: int):
    if not split:
        return start < valid
    return (start < valid) | ((start + size > split) & (start < split + valid))


def _mask_scores(scores, start, valid, split: int):
    """Most video tiles are entirely valid. Build a mask only on boundaries."""
    end = start + scores.shape[1]
    full = end <= valid
    if split:
        full |= ((start >= split) | (valid == split)) & (end <= split + valid)

    def boundary(values):
        cols = lax.broadcasted_iota(jnp.int32, values.shape, 1) + start
        return jnp.where(_active(cols, valid, split), values, -jnp.inf)

    return lax.cond(full, lambda x: x, boundary, scores)


def _update(q, k, v, state, *, scale, start, valid, split):
    """Update an unnormalized weighted sum. Divide just once after all KV tiles."""
    peak, mass, acc = state
    scores = lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    # Subtract in dot-product units before scaling. This keeps tied maxima
    # exactly at zero even when XLA fuses the multiply and subtraction.
    if valid is not None:
        scores = _mask_scores(scores, start, valid, split)
    new_peak = jnp.maximum(peak, jnp.max(scores, axis=1, keepdims=True))
    rescale = jnp.exp((peak - new_peak) * scale)
    # Pallas stores one replicated row statistic per 128-lane vector. The
    # portable variant keeps singleton columns and relies on broadcasting.
    center = new_peak if peak.shape[1] == 1 else jnp.tile(new_peak, (1, k.shape[0] // 128))
    numer = jnp.exp((scores - center) * scale)
    weighted = lax.dot_general(numer.astype(v.dtype), v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return new_peak, mass * rescale + jnp.sum(numer, axis=1, keepdims=True), acc * rescale + weighted


def _finish(state, dtype):
    _, mass, acc = state
    # Empty query tiles may be skipped. All real queries have at least one key.
    return (acc / jnp.maximum(mass, 1.0)).astype(dtype)


def _pad_heads(x, block):
    x = jnp.swapaxes(x, 1, 2)
    extra = -x.shape[2] % block
    return jnp.pad(x, ((0, 0), (0, 0), (0, extra), (0, 0))) if extra else x


def _jax_attention(q, k, v, valid, split, scale, bq, bk, *, mask_tail):
    """Serialize query tiles and KV tiles, with bounded score storage even on fallback."""
    b, h, tq, dim = q.shape
    tk = k.shape[2]
    kv_index = jnp.arange(tk // bk, dtype=jnp.int32)
    q_tiles = q.reshape(-1, bq, dim)
    k_tiles = k.reshape(b * h, -1, bk, dim)
    v_tiles = v.reshape(b * h, -1, bk, dim)

    def query(i):
        head = i // (tq // bq)
        q_block = q_tiles[i]

        def step(state, j):
            start = j * bk

            def include(carry):
                return _update(
                    q_block,
                    k_tiles[head, j],
                    v_tiles[head, j],
                    carry,
                    scale=scale,
                    start=start,
                    valid=valid if mask_tail else None,
                    split=split,
                )

            if not split:
                return include(state), None
            return lax.cond(_intersects(start, bk, valid, split), include, lambda s: s, state), None

        initial = (
            jnp.full((bq, 1), jnp.finfo(jnp.float32).min, jnp.float32),
            jnp.zeros((bq, 1), jnp.float32),
            jnp.zeros((bq, dim), jnp.float32),
        )

        def run(_):
            final, _ = lax.scan(step, initial, kv_index)
            return _finish(final, q.dtype)

        if not split:
            return run(None)
        live = _intersects((i % (tq // bq)) * bq, bq, valid, split)
        return lax.cond(live, run, lambda _: jnp.zeros_like(q_block), None)

    y = lax.map(query, jnp.arange(q_tiles.shape[0], dtype=jnp.int32))
    return y.reshape(b, h, tq, dim)


def _pallas_attention(q, k, v, valid, split, scale, bq, bk, *, interpret=False, mask_tail=True):
    """One (batch, head, query) program accumulates all KV blocks in sequence."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, h, tq, dim = q.shape
    nk = k.shape[2] // bk
    # Q and output share the same index along the innermost sequential grid
    # dimension. The running maximum, denominator and result stay in VMEM.
    q_spec = pl.BlockSpec((None, None, bq, dim), lambda n, head, i, j, _: (n, head, i, 0))
    kv_spec = pl.BlockSpec((None, None, bk, dim), lambda n, head, i, j, _: (n, head, j, 0))
    scratch = (bq, 128)

    def kernel(count_ref, q_ref, k_ref, v_ref, out_ref, peak_ref, mass_ref, acc_ref):
        i, j = pl.program_id(2), pl.program_id(3)
        count = count_ref[0]

        @pl.when(j == 0)
        def reset():
            peak_ref[...] = jnp.full(scratch, jnp.finfo(jnp.float32).min, jnp.float32)
            mass_ref[...] = jnp.zeros(scratch, jnp.float32)
            acc_ref[...] = jnp.zeros(scratch, jnp.float32)

        def accumulate():
            state = (peak_ref[...], mass_ref[...], acc_ref[...])
            peak, mass, acc = _update(
                q_ref[...],
                k_ref[...],
                v_ref[...],
                state,
                scale=scale,
                start=j * bk,
                valid=count if mask_tail else None,
                split=split,
            )
            peak_ref[...], mass_ref[...], acc_ref[...] = peak, mass, acc

        if split:
            both = _intersects(i * bq, bq, count, split) & _intersects(j * bk, bk, count, split)
            pl.when(both)(accumulate)
        else:
            accumulate()

        @pl.when(j == nk - 1)
        def write():
            out_ref[...] = _finish((peak_ref[...], mass_ref[...], acc_ref[...]), q_ref.dtype)

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b, h, tq // bq, nk),
        in_specs=(q_spec, kv_spec, kv_spec),
        out_specs=q_spec,
        scratch_shapes=tuple(pltpu.VMEM(scratch, jnp.float32) for _ in range(3)),
    )
    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid_spec=grid,
        compiler_params=params_type(dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret,
        name="ltx_video_attention" if split else "ltx_text_attention",
    )
    return call(valid.reshape(1), q, k, v)


def _flash_segment_ids(b: int, tq_pad: int, tk_pad: int, tk: int, valid, split: int):
    """Build SegmentIds arrays (q_seg, kv_seg) for TPU flash_attention, or None if unmasked.

    For video self-attention (split > 0), active target and reference tokens both
    share segment 0 so they attend bidirectionally across both halves while
    ignoring padded tails in segment 1 (including any extra tile padding past ``tk``).
    For text cross-attention (split == 0), keep all Q rows in segment 0 so discarded
    tail queries never attend to an empty set.
    """
    if split:
        active = _active(jnp.arange(tk_pad, dtype=jnp.int32), valid, split)
        seg = jnp.broadcast_to(jnp.where(active, jnp.int32(0), jnp.int32(1))[None, :], (b, tk_pad))
        return seg, seg
    if tk_pad == tk:
        return None
    q_seg = jnp.zeros((b, tq_pad), dtype=jnp.int32)
    kv_seg = jnp.broadcast_to(
        jnp.where(jnp.arange(tk_pad, dtype=jnp.int32) < tk, jnp.int32(0), jnp.int32(1))[None, :],
        (b, tk_pad),
    )
    return q_seg, kv_seg


def _use_large_flash_tiles() -> bool:
    """Use 1024x1024 flash_attention tiles on high-VMEM TPUs (v6e/Trillium: 128 MB VMEM)."""
    try:
        kind = str(getattr(jax.devices()[0], "device_kind", "")).lower()
    except Exception:
        return False
    return "v6" in kind or "trillium" in kind


def _flash_block_sizes(tq_pad: int, tk_pad: int, split: int):
    from jax.experimental.pallas.ops.tpu.flash_attention import BlockSizes

    if _use_large_flash_tiles():
        if not split and tq_pad % 512 == 0 and tq_pad % 1024 != 0 and tk_pad >= 1024 and tk_pad % 1024 == 0:
            # Cross-attention on LTX buckets (tq = f_lat * 512, e.g. 6656 x 1024):
            # (512, 1024, 512) avoids Q padding/slicing completely and runs faster than padded 7168x1024.
            return BlockSizes(block_q=512, block_k_major=1024, block_k=512, block_b=1)
        bq = next((blk for blk in (1024, 512, 256, 128) if tq_pad >= blk and tq_pad % blk == 0), 128)
        bk = next((blk for blk in (1024, 512, 256, 128) if tk_pad >= blk and tk_pad % blk == 0), 128)
    else:
        bq = next((blk for blk in (256, 128) if tq_pad % blk == 0), 128)
        bk = next((blk for blk in (512, 256, 128) if tk_pad % blk == 0), 128)
    return BlockSizes(block_q=bq, block_k_major=bk, block_k=bk, block_b=1)


def _flash_attention(q, k, v, valid, split, scale, tk):
    """Dispatch to JAX's official Pallas TPU flash_attention with SegmentIds masking."""
    from jax.experimental.pallas.ops.tpu.flash_attention import SegmentIds, flash_attention

    b, _, tq_pad, _ = q.shape
    tk_pad = k.shape[2]
    seg = _flash_segment_ids(b, tq_pad, tk_pad, tk, valid, split)
    segment_ids = SegmentIds(q=seg[0], kv=seg[1]) if seg is not None else None
    block_sizes = _flash_block_sizes(tq_pad, tk_pad, split)
    out = flash_attention(
        q,
        k,
        v,
        segment_ids=segment_ids,
        causal=False,
        sm_scale=scale,
        block_sizes=block_sizes,
    ).astype(q.dtype)
    if split:
        active = _active(jnp.arange(tq_pad, dtype=jnp.int32), valid, split)
        out = jnp.where(active[None, None, :, None], out, jnp.zeros((), dtype=out.dtype))
    return out


def _flash_tile_blocks(tq: int, tk: int, split: int) -> tuple[int, int]:
    if _use_large_flash_tiles():
        # Pad self-attention to 1024-token multiples on v6e (e.g. 6656 -> 7168) to unlock
        # 1024x1024 tiles (~2.16x faster). For cross-attention where tq is already a 512-multiple
        # (every LTX bucket: 1536, 2560, 3584, 4608, 5632, 6656) and tk is a 1024-multiple,
        # keep zero-pad 512x1024 tiles to skip Q padding/slicing across all 96 layers.
        if split:
            tile = 1024 if tq >= 1024 else 512 if tq >= 512 else 256 if tq >= 256 else 128
            return tile, tile
        if tq >= 512 and tq % 512 == 0 and tq % 1024 != 0 and tk >= 1024 and tk % 1024 == 0:
            return 512, 1024
        qb = 1024 if tq >= 1024 else 512 if tq >= 512 else 256 if tq >= 256 else 128
        kb = 1024 if tk >= 1024 else 512 if tk >= 512 else 256 if tk >= 256 else 128
        return qb, kb
    return 128, 128


_RESKV_MAX_TK = 8192
_RESKV_MASK_BIAS = -1e9
_LOG2E = math.log2(math.e)


def _use_reskv_attention(tq: int, tk: int, head_dim: int) -> bool:
    """Use VMEM-resident KV Pallas attention on TPU v6e when full per-head KV fits in VMEM."""
    return (
        jax.default_backend() == "tpu"
        and _use_large_flash_tiles()
        and head_dim == 128
        and tq >= 128
        and tk >= 128
        and tq % 128 == 0
        and tk % 128 == 0
        and tk <= _RESKV_MAX_TK
        and os.environ.get("KUKKIRI_PALLAS_RESKV") != "0"
    )


def _reskv_tile_sizes(tq: int, tk: int) -> tuple[int, int]:
    """Select ``(bq, bk)`` for VMEM-resident KV Pallas attention on TPU v6e (128 MB VMEM).

    - Short KV (e.g. text cross-attention ``tk <= 1024``): process all KV in one step
      (``bk = tk``) and maximize ``bq`` (exact 128-multiple divisor of ``tq`` with
      ``bq * tk <= 2_097_152``, i.e. <= 8 MB FP32 scores).
    - Long KV (video self-attention ``1024 < tk <= 8192``): use ``bq = 512`` (exact
      divisor of all 6 LTX buckets: 1536..6656) and ``bk = min(2048, tk)``; the
      unrolled inner loop handles trailing 128-multiple remainders (e.g. 6656 = 3*2048 + 512).
    """
    if tk <= 1024:
        max_bq = min(tq, 2_097_152 // max(tk, 128))
        bq = 128
        for cand in range((max_bq // 128) * 128, 127, -128):
            if tq % cand == 0:
                bq = cand
                break
        return bq, tk
    bq = next((blk for blk in (512, 256, 128) if tq % blk == 0), 128)
    bk = min(2048, tk)
    return bq, bk


def _reskv_bias(b: int, tk: int, valid, split: int) -> jax.Array:
    """Build 1D additive KV bias ``(B, 8, tk)`` (0.0 for active keys, ``-1e9`` for masked keys)."""
    active = _active(jnp.arange(tk, dtype=jnp.int32), valid, split)
    row = jnp.where(active, jnp.float32(0.0), jnp.float32(_RESKV_MASK_BIAS))
    return jnp.broadcast_to(row[None, None, :], (b, 8, tk))


def pallas_reskv_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    kv_bias: jax.Array | None = None,
    scale: float | None = None,
    bq: int | None = None,
    bk: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-resident KV Pallas attention for TPU v6e on ``(B, H, T, D)`` tensors.

    Keeps an entire head's ``K`` and ``V`` (<= 4.2 MB at ``tk <= 8192``) resident in v6e
    VMEM across all ``tq // bq`` query tiles via ``dimension_semantics=("parallel",
    "parallel", "arbitrary")`` (1x HBM read per head instead of ``tq // bq`` reads).
    Pre-scales ``Q`` by ``scale * log2(e)`` once per query tile, uses native VPU ``exp2``
    and register-carried unrolled online softmax with a single final divide, and avoids
    ``SegmentIds`` materialization.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, h, tq, d = q.shape
    tk = k.shape[2]
    if bq is None or bk is None:
        auto_bq, auto_bk = _reskv_tile_sizes(tq, tk)
        bq = auto_bq if bq is None else bq
        bk = auto_bk if bk is None else bk
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scale_log2e = sm_scale * _LOG2E

    def _body(q_ref, k_ref, v_ref, bias_ref, o_ref):
        q_tile = (q_ref[...].astype(jnp.float32) * scale_log2e).astype(q_ref.dtype)
        if bk >= tk:
            s = lax.dot_general(
                q_tile, k_ref[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            if bias_ref is not None:
                s = s + bias_ref[:1, :]
            m = jnp.max(s, axis=1, keepdims=True)
            p = jnp.exp2(s - m)
            l = jnp.sum(p, axis=1, keepdims=True)
            acc = lax.dot_general(
                p.astype(v_ref.dtype), v_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            o_ref[...] = (acc / jnp.maximum(l, 1e-30)).astype(o_ref.dtype)
            return

        m_prev = None
        l_prev = None
        acc = None
        for start_k in range(0, tk, bk):
            step = min(bk, tk - start_k)
            k_tile = k_ref[pl.dslice(start_k, step), :]
            v_tile = v_ref[pl.dslice(start_k, step), :]
            s = lax.dot_general(q_tile, k_tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            if bias_ref is not None:
                s = s + bias_ref[:1, pl.dslice(start_k, step)]
            if start_k == 0:
                m_prev = jnp.max(s, axis=1, keepdims=True)
                p = jnp.exp2(s - m_prev)
                l_prev = jnp.sum(p, axis=1, keepdims=True)
                acc = lax.dot_general(
                    p.astype(v_tile.dtype), v_tile, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            else:
                m_curr = jnp.max(s, axis=1, keepdims=True)
                m_next = jnp.maximum(m_prev, m_curr)
                p = jnp.exp2(s - m_next)
                alpha = jnp.exp2(m_prev - m_next)
                l_prev = l_prev * alpha + jnp.sum(p, axis=1, keepdims=True)
                o_curr = lax.dot_general(
                    p.astype(v_tile.dtype), v_tile, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                acc = acc * alpha + o_curr
                m_prev = m_next
        o_ref[...] = (acc / jnp.maximum(l_prev, 1e-30)).astype(o_ref.dtype)

    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    base_in_specs = (
        pl.BlockSpec((None, None, bq, d), lambda bi, hi, qi: (bi, hi, qi, 0)),
        pl.BlockSpec((None, None, tk, d), lambda bi, hi, qi: (bi, hi, 0, 0)),
        pl.BlockSpec((None, None, tk, d), lambda bi, hi, qi: (bi, hi, 0, 0)),
    )
    out_spec = pl.BlockSpec((None, None, bq, d), lambda bi, hi, qi: (bi, hi, qi, 0))
    out_sds = jax.ShapeDtypeStruct(q.shape, q.dtype)
    cparams = params_type(dimension_semantics=("parallel", "parallel", "arbitrary"))
    if kv_bias is not None:
        return pl.pallas_call(
            lambda qr, kr, vr, br, or_: _body(qr, kr, vr, br, or_),
            out_shape=out_sds,
            grid=(b, h, tq // bq),
            in_specs=base_in_specs + (pl.BlockSpec((None, 8, tk), lambda bi, hi, qi: (bi, 0, 0)),),
            out_specs=out_spec,
            compiler_params=cparams,
            interpret=interpret,
            name="pallas_reskv_attention_masked",
        )(q, k, v, kv_bias)
    return pl.pallas_call(
        lambda qr, kr, vr, or_: _body(qr, kr, vr, None, or_),
        out_shape=out_sds,
        grid=(b, h, tq // bq),
        in_specs=base_in_specs,
        out_specs=out_spec,
        compiler_params=cparams,
        interpret=interpret,
        name="pallas_reskv_attention",
    )(q, k, v)


def prepare_flash_state(
    batch: int,
    tq: int,
    tk: int,
    *,
    valid_tokens: jax.Array | None = None,
    head_dim: int = 128,
    backend: AttentionBackend = "auto",
):
    """Precompute attention metadata (VMEM-resident KV config or ``SegmentIds``) outside a transformer scan."""
    use_flash = backend == "flash" or (backend == "auto" and jax.default_backend() == "tpu" and head_dim == 128)
    if not use_flash or head_dim != 128:
        return None

    split = tk // 2 if valid_tokens is not None else 0
    scale = 1.0 / math.sqrt(head_dim)
    valid = jnp.asarray(tk if valid_tokens is None else valid_tokens, dtype=jnp.int32)
    active_mask = _active(jnp.arange(tq, dtype=jnp.int32), valid, split)[None, None, :, None] if split else None

    if _use_reskv_attention(tq, tk, head_dim):
        bq, bk = _reskv_tile_sizes(tq, tk)
        if split:
            is_full = valid == split
            kv_bias = _reskv_bias(batch, tk, valid, split)
        else:
            is_full = None
            kv_bias = None
        return (0, 0, None, None, active_mask, scale, (bq, bk, is_full, kv_bias))

    from jax.experimental.pallas.ops.tpu.flash_attention import SegmentIds

    qb, kb = _flash_tile_blocks(tq, tk, split)
    q_extra = -tq % qb
    k_extra = -tk % kb
    tq_pad = tq + q_extra
    tk_pad = tk + k_extra
    seg = _flash_segment_ids(batch, tq_pad, tk_pad, tk, valid, split)
    seg_ids = SegmentIds(q=seg[0], kv=seg[1]) if seg is not None else None
    block_sizes = _flash_block_sizes(tq_pad, tk_pad, split)
    return (q_extra, k_extra, seg_ids, block_sizes, active_mask, scale, None)


def flash_attention_raw(q: jax.Array, k: jax.Array, v: jax.Array, state) -> jax.Array:
    """Run TPU attention on pre-padded ``(B, H, T_pad, D)`` tensors without post-slicing or output masking."""
    reskv = state[6] if len(state) > 6 else None
    if reskv is not None:
        bq, bk, is_full, kv_bias = reskv
        scale = state[5]
        if kv_bias is None:
            return pallas_reskv_attention(q, k, v, scale=scale, bq=bq, bk=bk)
        if is_full is None:
            return pallas_reskv_attention(q, k, v, kv_bias=kv_bias, scale=scale, bq=bq, bk=bk)
        return lax.cond(
            is_full,
            lambda qkv: pallas_reskv_attention(qkv[0], qkv[1], qkv[2], scale=scale, bq=bq, bk=bk),
            lambda qkv: pallas_reskv_attention(qkv[0], qkv[1], qkv[2], kv_bias=kv_bias, scale=scale, bq=bq, bk=bk),
            (q, k, v),
        )
    from jax.experimental.pallas.ops.tpu.flash_attention import flash_attention

    _, _, seg_ids, block_sizes, _, scale = state[:6]
    return flash_attention(
        q,
        k,
        v,
        segment_ids=seg_ids,
        causal=False,
        sm_scale=scale,
        block_sizes=block_sizes,
    ).astype(q.dtype)


def flash_attention_prepadded(q: jax.Array, k: jax.Array, v: jax.Array, tq: int, state) -> jax.Array:
    """Fast path for pre-padded ``(B, H, T_pad, D)`` tensors from Pallas fused QKV prep."""
    q_extra = state[0]
    active_mask = state[4]
    out = flash_attention_raw(q, k, v, state)
    if q_extra:
        out = out[:, :, :tq]
    if active_mask is not None:
        out = jnp.where(active_mask, out, jnp.zeros((), dtype=out.dtype))
    return out


def flash_attention_bhtd(q: jax.Array, k: jax.Array, v: jax.Array, tq: int, state) -> jax.Array:
    """Fast path for ``(B, H, T, D)`` tensors reusing hoisted ``prepare_flash_state`` metadata."""
    q_extra, k_extra = state[0], state[1]
    if q_extra:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, q_extra), (0, 0)))
    if k_extra:
        k = jnp.pad(k, ((0, 0), (0, 0), (0, k_extra), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, 0), (0, k_extra), (0, 0)))
    return flash_attention_prepadded(q, k, v, tq, state)


def ensure_tpu_pallas_imported() -> None:
    """Eagerly import JAX TPU Pallas/FlashAttention modules before any ``jax.jit`` trace.

    Importing ``jax.experimental.pallas.tpu`` lazily inside a JIT-traced function registers
    additional JAX config flags mid-run, mutating the global tracing context length and
    causing previously-traced functions (VAE encode and the first denoise trace) to miss
    JAX's in-memory JIT cache on clip #2.
    """
    if jax.default_backend() != "tpu":
        return
    try:
        from jax.experimental import pallas as _pl  # noqa: F401
        from jax.experimental.pallas import tpu as _pltpu  # noqa: F401
        from jax.experimental.pallas.ops.tpu import flash_attention as _fa  # noqa: F401
    except Exception:
        pass


def pallas_qkv_norm_rope_pad(
    qkv: jax.Array,
    q_norm_w: jax.Array,
    k_norm_w: jax.Array,
    cs_bthd: jax.Array,
    t_pad: int,
    *,
    heads: int,
    norm_eps: float,
    fp32_rope: bool = True,
    has_gate: bool = False,
    bt: int = 128,
    interpret: bool = False,
):
    """Single-pass TPU Pallas kernel fusing ``split(qkv[+gate]) + q_norm + k_norm + BTHD->BHTD + RoPE + zero-pad``.

    Accepts ``qkv`` directly in its matmul output layout ``(B, T, 3*H*D)`` (or
    ``(B, T, 3*H*D + gate_pad)`` when ``has_gate=True``) so TPU ``(8, 128)`` tiling
    is preserved with zero HBM layout copies. Supports half-length mirrored ``cs_bthd``
    (wrapping via ``% n_cs``) to halve RoPE HBM reads across all 48 layers.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, t, total_cols = qkv.shape
    inner_dim = int(q_norm_w.shape[0])
    d = inner_dim // heads
    half = d // 2
    gate_pad = total_cols - 3 * inner_dim if has_gate else 0
    if has_gate and gate_pad < heads:
        raise ValueError(f"Expected fused QKV+gate width >= {3 * inner_dim + heads}, got {total_cols}")
    n_real = t // bt
    n_pad = t_pad // bt
    n_cs = cs_bthd.shape[1] // bt
    eps = float(norm_eps)

    qn_hd = q_norm_w.reshape(1, heads, d).astype(qkv.dtype)
    kn_hd = k_norm_w.reshape(1, heads, d).astype(qkv.dtype)

    def _run_qkv(qkv_ref, qnw_ref, knw_ref, cs_ref, qo_ref, ko_ref, vo_ref, go_ref=None):
        def do_real():
            raw = qkv_ref[...]
            q = raw[:, :inner_dim].reshape(bt, heads, d)
            k = raw[:, inner_dim : 2 * inner_dim].reshape(bt, heads, d)
            v = raw[:, 2 * inner_dim : 3 * inner_dim].reshape(bt, heads, d)
            qn, kn = qnw_ref[0], knw_ref[0]

            qf = q.astype(jnp.float32)
            q_normed = (qf * lax.rsqrt(jnp.mean(qf * qf, axis=(1, 2), keepdims=True) + eps)).astype(q.dtype) * qn[None]
            kf = k.astype(jnp.float32)
            k_normed = (kf * lax.rsqrt(jnp.mean(kf * kf, axis=(1, 2), keepdims=True) + eps)).astype(k.dtype) * kn[None]

            # Apply RoPE directly in (bt, heads, d) before swapaxes to avoid transposing cs_ref.
            cs = cs_ref[...]
            c, s = cs[..., :half], cs[..., half:]
            if fp32_rope:
                cf, sf = c.astype(jnp.float32), s.astype(jnp.float32)
                q1, q2 = q_normed[..., :half].astype(jnp.float32), q_normed[..., half:].astype(jnp.float32)
                k1, k2 = k_normed[..., :half].astype(jnp.float32), k_normed[..., half:].astype(jnp.float32)
                qr = jnp.concatenate([q1 * cf - q2 * sf, q2 * cf + q1 * sf], axis=-1).astype(q.dtype)
                kr = jnp.concatenate([k1 * cf - k2 * sf, k2 * cf + k1 * sf], axis=-1).astype(k.dtype)
            else:
                q1, q2 = q_normed[..., :half], q_normed[..., half:]
                k1, k2 = k_normed[..., :half], k_normed[..., half:]
                qr = jnp.concatenate([q1 * c - q2 * s, q2 * c + q1 * s], axis=-1)
                kr = jnp.concatenate([k1 * c - k2 * s, k2 * c + k1 * s], axis=-1)
            qo_ref[...] = jnp.swapaxes(qr, 0, 1)
            ko_ref[...] = jnp.swapaxes(kr, 0, 1)
            vo_ref[...] = jnp.swapaxes(v, 0, 1)
            if go_ref is not None:
                g_raw = raw[:, 3 * inner_dim :]
                go_ref[...] = (2.0 * jax.nn.sigmoid(g_raw.astype(jnp.float32))).astype(qkv_ref.dtype)

        if n_pad == n_real:
            do_real()
            return

        ti = pl.program_id(1)
        pl.when(ti < n_real)(do_real)

        @pl.when(ti >= n_real)
        def do_pad():
            z = jnp.zeros((heads, bt, d), dtype=qkv_ref.dtype)
            qo_ref[...] = z
            ko_ref[...] = z
            vo_ref[...] = z
            if go_ref is not None:
                go_ref[...] = jnp.zeros((bt, gate_pad), dtype=qkv_ref.dtype)

    out_sds = jax.ShapeDtypeStruct((b, heads, t_pad, d), qkv.dtype)
    qkv_idx = (lambda bi, ti: (bi, ti, 0)) if n_pad == n_real else (lambda bi, ti: (bi, jnp.minimum(ti, n_real - 1), 0))
    cs_idx = (
        (lambda bi, ti: (bi, ti % n_cs, 0, 0))
        if n_pad == n_real
        else (lambda bi, ti: (bi, jnp.minimum(ti, n_real - 1) % n_cs, 0, 0))
    )
    in_specs = (
        pl.BlockSpec((None, bt, total_cols), qkv_idx),
        pl.BlockSpec((1, heads, d), lambda bi, ti: (0, 0, 0)),
        pl.BlockSpec((1, heads, d), lambda bi, ti: (0, 0, 0)),
        pl.BlockSpec((None, bt, heads, d), cs_idx),
    )
    base_out_specs = (
        pl.BlockSpec((None, heads, bt, d), lambda bi, ti: (bi, 0, ti, 0)),
        pl.BlockSpec((None, heads, bt, d), lambda bi, ti: (bi, 0, ti, 0)),
        pl.BlockSpec((None, heads, bt, d), lambda bi, ti: (bi, 0, ti, 0)),
    )
    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    if has_gate:
        gate_sds = jax.ShapeDtypeStruct((b, t_pad, gate_pad), qkv.dtype)
        qh, kh, vh, gates_pad = pl.pallas_call(
            lambda qkv_ref, qnw_ref, knw_ref, cs_ref, qo_ref, ko_ref, vo_ref, go_ref: _run_qkv(
                qkv_ref, qnw_ref, knw_ref, cs_ref, qo_ref, ko_ref, vo_ref, go_ref
            ),
            out_shape=(out_sds, out_sds, out_sds, gate_sds),
            grid=(b, n_pad),
            in_specs=in_specs,
            out_specs=base_out_specs + (pl.BlockSpec((None, bt, gate_pad), lambda bi, ti: (bi, ti, 0)),),
            compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
            interpret=interpret,
            name="pallas_qkv_gate_norm_rope_pad",
        )(qkv, qn_hd, kn_hd, cs_bthd)
        return qh, kh, vh, gates_pad[:, :t, :]

    return pl.pallas_call(
        lambda qkv_ref, qnw_ref, knw_ref, cs_ref, qo_ref, ko_ref, vo_ref: _run_qkv(
            qkv_ref, qnw_ref, knw_ref, cs_ref, qo_ref, ko_ref, vo_ref, None
        ),
        out_shape=(out_sds, out_sds, out_sds),
        grid=(b, n_pad),
        in_specs=in_specs,
        out_specs=base_out_specs,
        compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        name="pallas_qkv_norm_rope_pad",
    )(qkv, qn_hd, kn_hd, cs_bthd)


def pallas_q_norm_bhtd(
    q: jax.Array,
    q_norm_w: jax.Array,
    *,
    heads: int,
    norm_eps: float,
    has_gate: bool = False,
    bt: int | None = None,
    interpret: bool = False,
):
    """Single-pass TPU Pallas kernel fusing ``q_norm + BTHD->BHTD`` (and optional gate) for cross-attention Q.

    Accepts ``q`` directly in its matmul output layout ``(B, T, H*D)`` (or
    ``(B, T, H*D + gate_pad)`` when ``has_gate=True``) to avoid HBM re-tiling copies.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, t, total_cols = q.shape
    if bt is None:
        bt = next((blk for blk in (512, 256, 128) if t >= blk and t % blk == 0), 128)
    inner_dim = int(q_norm_w.shape[0])
    d = inner_dim // heads
    gate_pad = total_cols - inner_dim if has_gate else 0
    if has_gate and gate_pad < heads:
        raise ValueError(f"Expected fused Q+gate width >= {inner_dim + heads}, got {total_cols}")
    eps = float(norm_eps)
    qn_hd = q_norm_w.reshape(1, heads, d).astype(q.dtype)

    def _run_q(q_ref, qnw_ref, qo_ref, go_ref=None):
        raw = q_ref[...]
        qv = (raw[:, :inner_dim] if has_gate else raw).reshape(bt, heads, d)
        qf = qv.astype(jnp.float32)
        q_normed = (qf * lax.rsqrt(jnp.mean(qf * qf, axis=(1, 2), keepdims=True) + eps)).astype(qv.dtype) * qnw_ref[0][None]
        qo_ref[...] = jnp.swapaxes(q_normed, 0, 1)
        if go_ref is not None:
            g_raw = raw[:, inner_dim:]
            go_ref[...] = (2.0 * jax.nn.sigmoid(g_raw.astype(jnp.float32))).astype(q_ref.dtype)

    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    in_specs = (
        pl.BlockSpec((None, bt, total_cols), lambda bi, ti: (bi, ti, 0)),
        pl.BlockSpec((1, heads, d), lambda bi, ti: (0, 0, 0)),
    )
    q_out_spec = pl.BlockSpec((None, heads, bt, d), lambda bi, ti: (bi, 0, ti, 0))
    if has_gate:
        return pl.pallas_call(
            lambda q_ref, qnw_ref, qo_ref, go_ref: _run_q(q_ref, qnw_ref, qo_ref, go_ref),
            out_shape=(
                jax.ShapeDtypeStruct((b, heads, t, d), q.dtype),
                jax.ShapeDtypeStruct((b, t, gate_pad), q.dtype),
            ),
            grid=(b, t // bt),
            in_specs=in_specs,
            out_specs=(q_out_spec, pl.BlockSpec((None, bt, gate_pad), lambda bi, ti: (bi, ti, 0))),
            compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
            interpret=interpret,
            name="pallas_q_gate_norm_bhtd",
        )(q, qn_hd)

    return pl.pallas_call(
        lambda q_ref, qnw_ref, qo_ref: _run_q(q_ref, qnw_ref, qo_ref, None),
        out_shape=jax.ShapeDtypeStruct((b, heads, t, d), q.dtype),
        grid=(b, t // bt),
        in_specs=in_specs,
        out_specs=q_out_spec,
        compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        name="pallas_q_norm_bhtd",
    )(q, qn_hd)


def pallas_gate_quant_bhtd_to_btd(
    out_bhtd: jax.Array,
    gate_logits: jax.Array,
    t_real: int,
    *,
    active_mask_bt: jax.Array | None = None,
    gates_precomputed: bool = False,
    bt: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass TPU Pallas kernel fusing ``slice(:t_real) + mask + gate + INT8 quant + BHTD->BTD``.

    Outputs ``(B, T, H*D)`` INT8 directly in TPU matmul tile layout (no post-kernel
    re-tiling copy before ``to_out``). When ``gates_precomputed=True``, ``gate_logits``
    already contains ``2 * sigmoid(...)`` padded to a multiple of 128 from the fused QKV/Q kernel.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, h, _, d = out_bhtd.shape
    if bt is None:
        bt = next((blk for blk in (512, 256, 128) if t_real >= blk and t_real % blk == 0), 128)
    hd = h * d
    if gates_precomputed:
        gates_128 = gate_logits
        if active_mask_bt is not None:
            gates_128 = jnp.where(active_mask_bt[..., None], gates_128, jnp.zeros((), dtype=gates_128.dtype))
    else:
        gates = (2.0 * jax.nn.sigmoid(gate_logits.astype(jnp.float32))).astype(out_bhtd.dtype)
        if active_mask_bt is not None:
            gates = jnp.where(active_mask_bt[..., None], gates, jnp.zeros((), dtype=gates.dtype))
        gates_128 = jnp.pad(gates, ((0, 0), (0, 0), (0, 128 - h))) if h < 128 else gates
    g_cols = gates_128.shape[-1]

    def kernel(out_ref, g_ref, q_ref, sc_ref):
        ov = jnp.swapaxes(out_ref[...], 0, 1)  # (bt, H, D)
        gv = g_ref[...][:, :h]  # (bt, H)
        y = ov.astype(jnp.float32) * gv.astype(jnp.float32)[:, :, None]
        ma = jnp.maximum(jnp.max(jnp.abs(y), axis=(1, 2), keepdims=True), 1e-8)
        q_i8 = jnp.clip(jnp.round(y * (127.0 / ma)), -127.0, 127.0).astype(jnp.int8)
        q_ref[...] = q_i8.reshape(bt, hd)
        sc_ref[...] = jnp.broadcast_to(ma[:, 0, :] * (1.0 / 127.0), (bt, 128))

    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    q_btd, sc_128 = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((b, t_real, hd), jnp.int8),
            jax.ShapeDtypeStruct((b, t_real, 128), jnp.float32),
        ),
        grid=(b, t_real // bt),
        in_specs=(
            pl.BlockSpec((None, h, bt, d), lambda bi, ti: (bi, 0, ti, 0)),
            pl.BlockSpec((None, bt, g_cols), lambda bi, ti: (bi, ti, 0)),
        ),
        out_specs=(
            pl.BlockSpec((None, bt, hd), lambda bi, ti: (bi, ti, 0)),
            pl.BlockSpec((None, bt, 128), lambda bi, ti: (bi, ti, 0)),
        ),
        compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        name="pallas_gate_quant_bhtd",
    )(out_bhtd, gates_128)
    return q_btd, sc_128[:, :, :1]


def pallas_gelu_quant_btd(
    h: jax.Array,
    *,
    bt: int | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-pass TPU Pallas VMEM kernel fusing ``gelu_tanh + per-token INT8 quant``.

    Eliminates the second full-tensor HBM read of the 4x expanded FFN activation
    (218 MB per layer at 6656x16384 BF16) by keeping each ``(bt, D_ff)`` tile (~4 MB
    at ``bt=128``) resident in v6e VMEM across ``gelu_tanh``, ``max(abs)``, and INT8
    quantization.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    is_2d = h.ndim == 2
    h3 = h[None] if is_2d else h
    b, t, d_ff = h3.shape
    if bt is None:
        bt = 128 if (t >= 128 and t % 128 == 0) else 64

    def kernel(h_ref, q_ref, sc_ref):
        y = jax.nn.gelu(h_ref[...], approximate=True).astype(jnp.float32)
        ma = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), 1e-8)
        q_ref[...] = jnp.clip(jnp.round(y * (127.0 / ma)), -127.0, 127.0).astype(jnp.int8)
        sc_ref[...] = jnp.broadcast_to(ma * (1.0 / 127.0), (bt, 128))

    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    q_i8, sc_128 = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((b, t, d_ff), jnp.int8),
            jax.ShapeDtypeStruct((b, t, 128), jnp.float32),
        ),
        grid=(b, t // bt),
        in_specs=(pl.BlockSpec((None, bt, d_ff), lambda bi, ti: (bi, ti, 0)),),
        out_specs=(
            pl.BlockSpec((None, bt, d_ff), lambda bi, ti: (bi, ti, 0)),
            pl.BlockSpec((None, bt, 128), lambda bi, ti: (bi, ti, 0)),
        ),
        compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        name="pallas_gelu_quant_btd",
    )(h3)
    sc = sc_128[:, :, :1]
    if is_2d:
        return q_i8[0], sc[0]
    return q_i8, sc


def pallas_adaln_rmsnorm_quant_btd(
    x: jax.Array,
    sst_3: jax.Array | None,
    *,
    n_lead: int,
    n_tgt: int,
    delta: jax.Array | None = None,
    has_gate: bool = False,
    has_adaln: bool = True,
    norm_eps: float = 1e-6,
    bt: int | None = None,
    interpret: bool = False,
):
    """Single-pass TPU Pallas VMEM kernel fusing ``[residual + gate] + rms_norm + 3-segment AdaLN + INT8 quant``.

    When ``n_lead`` and ``n_tgt`` are aligned to ``bt`` (true for all 512x512 LTX buckets at
    ``bt=256``), selects the single active segment directly in ``BlockSpec``'s ``index_map``
    with zero mask broadcasts or row blends. Otherwise computes per-row segment blends inside
    each ``(bt, D)`` VMEM tile via ``ti * bt + arange(bt)``.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, t, d = x.shape
    eps = float(norm_eps)
    has_delta = delta is not None
    if bt is None:
        if t >= 256 and t % 256 == 0 and n_lead % 256 == 0 and n_tgt % 256 == 0:
            bt = 256
        else:
            bt = 128
    aligned_segments = (n_lead % bt == 0) and (n_tgt % bt == 0)

    params_type = getattr(pltpu, "CompilerParams", None) or pltpu.TPUCompilerParams
    q_sds = jax.ShapeDtypeStruct((b, t, d), jnp.int8)
    sc_sds = jax.ShapeDtypeStruct((b, t, 128), jnp.float32)
    x_spec = pl.BlockSpec((None, bt, d), lambda bi, ti: (bi, ti, 0))
    sc_spec = pl.BlockSpec((None, bt, 128), lambda bi, ti: (bi, ti, 0))

    if aligned_segments and sst_3 is not None:
        # Fast path: each tile belongs to exactly one segment (lead / target / ref).
        # Select the active segment in BlockSpec index_map -> zero mask broadcast/blend!
        k_mod = sst_3.shape[2]
        pad_k = (-k_mod) % 8
        sst_pad = jnp.pad(sst_3.astype(x.dtype), ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else sst_3.astype(x.dtype)
        k_pad = sst_pad.shape[2]
        n_lead_tiles = n_lead // bt
        n_tgt_tiles = n_tgt // bt

        def _sst_seg_idx(bi, ti):
            seg = jnp.where(
                ti >= n_tgt_tiles,
                jnp.int32(2),
                jnp.where(ti < n_lead_tiles, jnp.int32(0), jnp.int32(1)),
            )
            return (bi, seg, 0, 0)

        sst_spec = pl.BlockSpec((None, None, k_pad, d), _sst_seg_idx)

        def _body_aligned(x_v, delta_v, sv):
            slot = 0
            if has_delta:
                if has_gate:
                    gate_prev = sv[slot : slot + 1].astype(jnp.float32)
                    slot += 1
                    x_new_f32 = x_v.astype(jnp.float32) + delta_v.astype(jnp.float32) * gate_prev
                else:
                    x_new_f32 = x_v.astype(jnp.float32) + delta_v.astype(jnp.float32)
                x_new = x_new_f32.astype(x_v.dtype)
            else:
                x_new = x_v

            xf = x_new.astype(jnp.float32)
            xn_f32 = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
            if has_adaln:
                shift = sv[slot : slot + 1].astype(jnp.float32)
                scale = sv[slot + 1 : slot + 2].astype(jnp.float32)
                y = xn_f32 * (1.0 + scale) + shift
            else:
                y = xn_f32

            ma = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), 1e-8)
            q_i8 = jnp.clip(jnp.round(y * (127.0 / ma)), -127.0, 127.0).astype(jnp.int8)
            sc = jnp.broadcast_to(ma * (1.0 / 127.0), (bt, 128))
            return x_new, q_i8, sc

        if has_delta:
            x_sds = jax.ShapeDtypeStruct((b, t, d), x.dtype)

            def kernel_res_a(x_ref, d_ref, sst_ref, xo_ref, qo_ref, sc_ref):
                x_new, q_i8, sc = _body_aligned(x_ref[...], d_ref[...], sst_ref[...])
                xo_ref[...] = x_new
                qo_ref[...] = q_i8
                sc_ref[...] = sc

            x_out, q_i8, sc_128 = pl.pallas_call(
                kernel_res_a,
                out_shape=(x_sds, q_sds, sc_sds),
                grid=(b, t // bt),
                in_specs=(x_spec, x_spec, sst_spec),
                out_specs=(x_spec, x_spec, sc_spec),
                compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
                interpret=interpret,
                name="pallas_residual_adaln_rmsnorm_quant",
            )(x, delta, sst_pad)
            return x_out, q_i8, sc_128[:, :, :1]

        def kernel_no_res_a(x_ref, sst_ref, qo_ref, sc_ref):
            _, q_i8, sc = _body_aligned(x_ref[...], None, sst_ref[...])
            qo_ref[...] = q_i8
            sc_ref[...] = sc

        q_i8, sc_128 = pl.pallas_call(
            kernel_no_res_a,
            out_shape=(q_sds, sc_sds),
            grid=(b, t // bt),
            in_specs=(x_spec, sst_spec),
            out_specs=(x_spec, sc_spec),
            compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
            interpret=interpret,
            name="pallas_adaln_rmsnorm_quant",
        )(x, sst_pad)
        return q_i8, sc_128[:, :, :1]

    if sst_3 is not None:
        # sst_3: (B, 3, K, D) -> transpose to (B, K, 3, D) -> reshape (B, 3*K, D) -> pad rows to multiple of 8
        k_mod = sst_3.shape[2]
        sst_flat = jnp.swapaxes(sst_3, 1, 2).reshape(b, 3 * k_mod, d).astype(x.dtype)
        pad_rows = (-sst_flat.shape[1]) % 8
        if pad_rows:
            sst_flat = jnp.pad(sst_flat, ((0, 0), (0, pad_rows), (0, 0)))
        sst_rows = sst_flat.shape[1]
    else:
        sst_flat = None
        sst_rows = 0

    def _select_row(sst_v, slot: int, is_lead_t: jax.Array, is_ref_t: jax.Array) -> jax.Array:
        base = slot * 3
        s0 = sst_v[base : base + 1].astype(jnp.float32)
        s1 = sst_v[base + 1 : base + 2].astype(jnp.float32)
        s2 = sst_v[base + 2 : base + 3].astype(jnp.float32)
        return s2 * is_ref_t + (s0 * is_lead_t + s1 * (1.0 - is_lead_t)) * (1.0 - is_ref_t)

    def _body(x_v, delta_v, sst_v, ti):
        row_idx = ti * bt + jnp.arange(bt, dtype=jnp.int32)
        is_lead_t = lax.broadcast_in_dim((row_idx < n_lead).astype(jnp.float32), (bt, d), (0,))
        is_ref_t = lax.broadcast_in_dim((row_idx >= n_tgt).astype(jnp.float32), (bt, d), (0,))
        slot = 0
        if has_delta:
            if has_gate:
                gate_prev = _select_row(sst_v, slot, is_lead_t, is_ref_t)
                slot += 1
                x_new_f32 = x_v.astype(jnp.float32) + delta_v.astype(jnp.float32) * gate_prev
            else:
                x_new_f32 = x_v.astype(jnp.float32) + delta_v.astype(jnp.float32)
            x_new = x_new_f32.astype(x_v.dtype)
        else:
            x_new = x_v

        xf = x_new.astype(jnp.float32)
        xn_f32 = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
        if has_adaln:
            shift = _select_row(sst_v, slot, is_lead_t, is_ref_t)
            scale = _select_row(sst_v, slot + 1, is_lead_t, is_ref_t)
            y = xn_f32 * (1.0 + scale) + shift
        else:
            y = xn_f32

        ma = jnp.maximum(jnp.max(jnp.abs(y), axis=-1, keepdims=True), 1e-8)
        q_i8 = jnp.clip(jnp.round(y * (127.0 / ma)), -127.0, 127.0).astype(jnp.int8)
        sc = jnp.broadcast_to(ma * (1.0 / 127.0), (bt, 128))
        return x_new, q_i8, sc

    sst_spec = pl.BlockSpec((None, sst_rows, d), lambda bi, ti: (bi, 0, 0))

    if has_delta:
        x_sds = jax.ShapeDtypeStruct((b, t, d), x.dtype)

        def kernel_res(x_ref, d_ref, sst_ref, xo_ref, qo_ref, sc_ref):
            x_new, q_i8, sc = _body(x_ref[...], d_ref[...], sst_ref[...], pl.program_id(1))
            xo_ref[...] = x_new
            qo_ref[...] = q_i8
            sc_ref[...] = sc

        x_out, q_i8, sc_128 = pl.pallas_call(
            kernel_res,
            out_shape=(x_sds, q_sds, sc_sds),
            grid=(b, t // bt),
            in_specs=(x_spec, x_spec, sst_spec),
            out_specs=(x_spec, x_spec, sc_spec),
            compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
            interpret=interpret,
            name="pallas_residual_adaln_rmsnorm_quant",
        )(x, delta, sst_flat)
        return x_out, q_i8, sc_128[:, :, :1]

    def kernel_no_res(x_ref, sst_ref, qo_ref, sc_ref):
        _, q_i8, sc = _body(x_ref[...], None, sst_ref[...], pl.program_id(1))
        qo_ref[...] = q_i8
        sc_ref[...] = sc

    q_i8, sc_128 = pl.pallas_call(
        kernel_no_res,
        out_shape=(q_sds, sc_sds),
        grid=(b, t // bt),
        in_specs=(x_spec, sst_spec),
        out_specs=(x_spec, sc_spec),
        compiler_params=params_type(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
        name="pallas_adaln_rmsnorm_quant",
    )(x, sst_flat)
    return q_i8, sc_128[:, :, :1]


def ltx_attention(q, k, v, *, valid_tokens=None, backend: AttentionBackend = "auto", interpret=False):
    """Attend over [B,T,H,D]. valid_tokens counts real keys in *each* video half."""
    _, tq, heads, dim = q.shape
    tk = k.shape[1]
    if k.shape != v.shape or k.shape[0] != q.shape[0] or k.shape[2:] != (heads, dim) or not min(tq, tk):
        raise ValueError(f"Incompatible LTX attention shapes {q.shape}, {k.shape}, {v.shape}")
    if valid_tokens is not None and (tq != tk or tk % 2):
        raise ValueError("Video conditioning requires equal target/reference halves")
    if backend not in ("auto", "jax", "pallas", "flash"):
        raise ValueError(f"Unknown LTX attention backend {backend!r}")
    split = tk // 2 if valid_tokens is not None else 0
    valid = jnp.asarray(tk if valid_tokens is None else valid_tokens, dtype=jnp.int32)
    scale = 1.0 / math.sqrt(dim)
    use_flash = backend == "flash" or (backend == "auto" and jax.default_backend() == "tpu" and dim == 128)
    if use_flash:
        if dim != 128:
            raise ValueError("LTX TPU flash_attention requires head_dim=128")
        if _use_reskv_attention(tq, tk, dim):
            state = prepare_flash_state(
                q.shape[0], tq, tk, valid_tokens=valid_tokens, head_dim=dim, backend="flash"
            )
            y = flash_attention_prepadded(
                jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2), tq, state
            )
            return jnp.swapaxes(y, 1, 2)
        q_block, k_block = _flash_tile_blocks(tq, tk, split)
        y = _flash_attention(_pad_heads(q, q_block), _pad_heads(k, k_block), _pad_heads(v, k_block), valid, split, scale, tk)
        return jnp.swapaxes(y[:, :, :tq], 1, 2)
    use_pallas = backend == "pallas"
    if use_pallas and dim != 128:
        raise ValueError("LTX TPU kernel requires head_dim=128")
    # v6e MXUs are 256x256. A 512-wide KV tile also divides both the
    # 512x512 video sequence and the 1024-token text prompt exactly.
    bq, bk = 256, 512
    if not use_pallas:
        bq, bk = min(bq, tq), min(bk, tk)
    args = (_pad_heads(q, bq), _pad_heads(k, bk), _pad_heads(v, bk), valid, split, scale, bq, bk)
    if use_pallas:
        y = _pallas_attention(*args, interpret=interpret, mask_tail=bool(split or tk % bk))
    else:
        y = _jax_attention(*args, mask_tail=bool(split or tk % bk))
    return jnp.swapaxes(y[:, :, :tq], 1, 2)
