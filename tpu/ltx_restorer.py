"""Pure JAX IC-LoRA diffusion restorer (kiyo-ltx-v1.2 / kiyo-ltx-v1.1 / kiyo-ltx-v1) for Google TPU v6e.

Implements the inference pipeline from ``kukkiri.ltx.LtxRestorer`` without PyTorch:
- BGR uint8 -> RGB [-1, 1] -> Causal 3D VAE encode (NDHWC)
- IC-LoRA Reference-Video Conditioning (concatenated clean reference tokens)
- Optional seam lead-frame conditioning (``VideoConditionByLatentIndex``, strength=0.85)
- 2-step distilled Euler sampler (``SIGMAS = (1.0, 0.725, 0.0)``)
- Static temporal bucketing (17, 33, 49, 65, 81, 97 frames) for DiT executable reuse
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kukkiri.geometry import CLIP, LEAD
from kukkiri.weights import adapter_extra, lora_path, ltx_paths
from tpu.ltx_attention import AttentionBackend, ensure_tpu_pallas_imported
from tpu.ltx_transformer import (
    LtxTransformerConfig,
    build_abstract_ltx_params,
    cache_prompt_kv,
    load_ltx_transformer_params,
    precompute_rope_freqs,
    x0_predict,
)
from tpu.ltx_vae import JaxLtxVae
from tpu.ops import QuantMode
from tpu.runtime import DEFAULT_LTX_FRAME_BUCKETS, preferred_compute_dtype, select_bucket
from tpu.weights import raw_to_jax, read_safetensors_numpy

logger = logging.getLogger(__name__)

SIGMAS: tuple[float, ...] = (1.0, 0.725, 0.0)
FPS: float = 30.0
SEED: int = 42
LEAD_STRENGTH: float = 0.85
SCALE_T: int = 8
SCALE_HW: int = 32


def pad_len(n: int) -> int:
    return 8 * -(-(n - 1) // 8) + 1


def _video_positions_jax(
    batch: int,
    f_lat: int,
    h_lat: int,
    w_lat: int,
    fps: float = FPS,
    causal_fix: bool = True,
) -> jax.Array:
    """Exact match to ``VideoLatentPatchifier.get_patch_grid_bounds`` + ``get_pixel_coords``."""
    ff = jnp.arange(f_lat, dtype=jnp.float32)
    hh = jnp.arange(h_lat, dtype=jnp.float32)
    ww = jnp.arange(w_lat, dtype=jnp.float32)
    gf, gh, gw = jnp.meshgrid(ff, hh, ww, indexing="ij")

    starts = jnp.stack([gf, gh, gw], axis=0)  # (3, F, H, W)
    ends = starts + 1.0
    coords = jnp.stack([starts, ends], axis=-1)  # (3, F, H, W, 2)
    coords = coords.reshape(3, f_lat * h_lat * w_lat, 2)

    t_coords = coords[0] * float(SCALE_T)
    if causal_fix:
        t_coords = jnp.maximum(t_coords + 1.0 - float(SCALE_T), 0.0)
    t_coords = t_coords / float(fps)

    h_coords = coords[1] * float(SCALE_HW)
    w_coords = coords[2] * float(SCALE_HW)
    pos = jnp.stack([t_coords, h_coords, w_coords], axis=0)[None]  # (1, 3, T, 2)
    return jnp.broadcast_to(pos, (batch, 3, f_lat * h_lat * w_lat, 2))


def _patchify_latent_ndhwc(z_ndhwc: jax.Array) -> jax.Array:
    """Patch size 1 video latent patchifier: ``(B, F, H, W, C) -> (B, F*H*W, C)``."""
    b, f, h, w, c = z_ndhwc.shape
    return z_ndhwc.reshape(b, f * h * w, c)


def _unpatchify_latent_ndhwc(tokens: jax.Array, f: int, h: int, w: int) -> jax.Array:
    """Inverse of ``_patchify_latent_ndhwc``: ``(B, F*H*W, C) -> (B, F, H, W, C)``."""
    b, _, c = tokens.shape
    return tokens.reshape(b, f, h, w, c)


def _denoise_core(
    ref_latent_ndhwc: jax.Array,
    lead_latent_ndhwc: jax.Array,
    lead_strength: jax.Array,
    rng_key: jax.Array,
    context: jax.Array,
    params: dict,
    cfg: LtxTransformerConfig,
    quant_mode: QuantMode,
    *,
    valid_tokens: jax.Array | None = None,
) -> jax.Array:
    """Unified JIT-compiled IC-LoRA Euler denoising loop on TPU.

    Uses a single static graph for both no-lead (``lead_strength=0.0``) and with-lead
    (``lead_strength=0.85``) clips, scans the Euler steps via ``jax.lax.scan`` (4x fewer
    compiled 48-block scan bodies per bucket), precomputes FP32 3D RoPE once on the
    half-length target grid and reuses it for reference tokens, generates initial noise
    inside XLA, and passes compact 3-segment AdaLN timesteps (~220 KB instead of 490 MB).
    """
    b, f_lat, h_lat, w_lat, c = ref_latent_ndhwc.shape
    dtype = ref_latent_ndhwc.dtype
    n_tgt = f_lat * h_lat * w_lat
    tokens_per_frame = h_lat * w_lat

    ref_tokens = _patchify_latent_ndhwc(ref_latent_ndhwc)  # (B, n_tgt, C)
    lead_tokens = _patchify_latent_ndhwc(lead_latent_ndhwc)  # (B, n_lead, C)
    n_lead = lead_tokens.shape[1]
    pos_single = _video_positions_jax(b, f_lat, h_lat, w_lat, fps=FPS, causal_fix=True)

    pe = precompute_rope_freqs(pos_single, cfg, jnp.float32)

    # Target initial clean latent & denoise mask
    lead_str_f32 = lead_strength.astype(jnp.float32)
    tgt_clean = jnp.zeros((b, n_tgt, c), dtype=dtype).at[:, :n_lead].set(lead_tokens.astype(dtype))
    tgt_mask = jnp.ones((b, n_tgt, 1), dtype=jnp.float32).at[:, :n_lead].set(1.0 - lead_str_f32)

    # Only the first target frame receives a keyframe embedding.
    tok_idx = jnp.arange(2 * n_tgt, dtype=jnp.int32)
    keyframes_mask = (tok_idx < tokens_per_frame)[None, :, None]

    # Boolean masks for compact 3-segment AdaLN modulation (lead / target / ref)
    is_lead = jnp.broadcast_to((tok_idx < n_lead)[None, :, None], (b, 2 * n_tgt, 1))
    is_ref = jnp.broadcast_to((tok_idx >= n_tgt)[None, :, None], (b, 2 * n_tgt, 1))

    # Reference tokens stay clean across Euler steps. Generate and carry only
    # the target half, and reuse the reference directly on each model call.
    noise_tokens = jax.random.normal(rng_key, (b, n_tgt, c), dtype=jnp.float32)
    latent = (tgt_clean.astype(jnp.float32) * (1.0 - tgt_mask) + noise_tokens * tgt_mask).astype(dtype)

    # Scan distilled Euler steps via jax.lax.scan: SIGMAS = (1.0, 0.725, 0.0)
    sigmas_cur = jnp.asarray(SIGMAS[:-1], dtype=jnp.float32)
    sigmas_next = jnp.asarray(SIGMAS[1:], dtype=jnp.float32)

    def _euler_step(carry_latent, step_sigmas):
        sigma_val, sigma_next, prompt_kv = step_sigmas
        sigma_vec = jnp.full((b,), sigma_val, dtype=jnp.float32)
        ts_values_3 = jnp.stack(
            [
                (1.0 - lead_str_f32) * sigma_vec,  # segment 0: lead tokens
                sigma_vec,                         # segment 1: unconditioned target tokens
                jnp.zeros_like(sigma_vec),         # segment 2: clean reference tokens
            ],
            axis=1,
        )
        denoised = x0_predict(
            jnp.concatenate([carry_latent, ref_tokens], axis=1),
            pos_single,
            tgt_mask,
            sigma_vec,
            context,
            keyframes_mask,
            params,
            cfg,
            quant_mode=quant_mode,
            ts_segments=(ts_values_3, is_lead, is_ref, n_lead, n_tgt),
            pe=pe,
            valid_tokens=valid_tokens,
            output_length=n_tgt,
            prompt_kv=prompt_kv,
        )
        # post_process_latent: clamp conditioned positions back to clean_latent
        denoised = (
            denoised.astype(jnp.float32) * tgt_mask
            + tgt_clean.astype(jnp.float32) * (1.0 - tgt_mask)
        ).astype(dtype)

        # EulerDiffusionStep
        dt = sigma_next - sigma_val
        velocity = (carry_latent.astype(jnp.float32) - denoised.astype(jnp.float32)) / sigma_val
        next_latent = (carry_latent.astype(jnp.float32) + velocity * dt).astype(dtype)
        return next_latent, None

    latent, _ = jax.lax.scan(_euler_step, latent, (sigmas_cur, sigmas_next, params.get("prompt_kv")))

    return _unpatchify_latent_ndhwc(latent, f_lat, h_lat, w_lat)


@dataclass
class _EncodedCanvas:
    ref_latent: jax.Array
    n: int
    valid_f: int
    f_lat: int
    lead_f_lat: int
    h_lat: int
    w_lat: int
    c: int
    m: int
    w: int
    h: int
    t0: float


class JaxLtxRestorer:
    """Drop-in TPU/JAX replacement for ``kukkiri.ltx.LtxRestorer``.

    Keeps full transformer + 3D VAE resident in TPU HBM (~15 GB total with INT8 weights),
    compiles a single unified graph per static frame bucket, and exposes ``restore_canvas`` /
    ``restore_clip`` / ``warm`` compatible with kukkiri's streaming pipeline.
    """

    canvas: int = 512

    def __init__(
        self,
        weights_dir: str | Path,
        *,
        version: str | None = "ltx-v1.2",
        strength: float = 1.0,
        adapter: Path | None = None,
        quant_mode: QuantMode = "w8a16",
        attention_backend: AttentionBackend = "auto",
        buckets: tuple[int, ...] = DEFAULT_LTX_FRAME_BUCKETS,
        dtype: jnp.dtype | None = None,
        vae_tile_frames: int = 0,
    ) -> None:
        if attention_backend not in ("auto", "jax", "pallas", "flash"):
            raise ValueError(f"Unknown LTX attention backend {attention_backend!r}")
        if attention_backend in ("pallas", "flash") and jax.default_backend() != "tpu":
            raise ValueError(f"--attention {attention_backend} requires a TPU")
        ensure_tpu_pallas_imported()
        self.weights_dir = Path(weights_dir)
        self.version = version
        self.strength = strength
        self.quant_mode = quant_mode
        self.buckets = buckets
        self.dtype = dtype if dtype is not None else preferred_compute_dtype()
        self.vae_tile_frames = vae_tile_frames

        tr_path, vae_path, prompt_path = ltx_paths(self.weights_dir, version)
        extra = adapter_extra(version, strength)
        adapter_arg = (adapter or lora_path(self.weights_dir, version), extra) if extra else None

        prompt_raw, _ = read_safetensors_numpy(prompt_path)
        self.context = raw_to_jax(*prompt_raw["video_encoding"], self.dtype)

        self.cfg, self.tr_params = load_ltx_transformer_params(
            tr_path,
            adapter=adapter_arg,
            dtype=self.dtype,
        )
        self.tr_params = cache_prompt_kv(self.tr_params, self.context, SIGMAS[:-1], self.cfg, self.quant_mode)
        vae_quant: QuantMode = self.quant_mode if jax.default_backend() == "tpu" else "w8a16"
        self.vae = JaxLtxVae(vae_path, dtype=self.dtype, quant_mode=vae_quant)

        self._auto_attention = attention_backend == "auto"
        if self._auto_attention:
            attention_backend = "flash" if jax.default_backend() == "tpu" and self.cfg.attention_head_dim == 128 else "jax"
        self._set_attention_backend(attention_backend)
        self._rng_key = jax.random.PRNGKey(SEED)
        self._lead_strength_zero = jnp.float32(0.0)
        self._lead_strength_active = jnp.float32(LEAD_STRENGTH)
        self._zero_lead_cache: dict[tuple[int, int, int, int, int], jax.Array] = {}

    def _set_attention_backend(self, backend: AttentionBackend) -> None:
        self.cfg = replace(self.cfg, attention_backend=backend)
        self._denoise_jit = jax.jit(partial(_denoise_core, cfg=self.cfg, quant_mode=self.quant_mode))
        logger.info("TPU LTX attention backend: %s", backend)

    def _denoise(self, ref, lead, strength, valid_tokens):
        args = (ref, lead, strength, self._rng_key, self.context, self.tr_params)
        while True:
            try:
                return self._denoise_jit(*args, valid_tokens=valid_tokens)
            except Exception as error:
                # Pallas/FlashAttention can fail at lowering, after tracing the attention function.
                # Retry on the next fallback backend only for compiler/availability errors.
                cur = self.cfg.attention_backend
                if not self._auto_attention or cur not in ("pallas", "flash"):
                    raise
                detail = f"{type(error).__module__} {error}".lower()
                if any(tag in detail for tag in ("resource_exhausted", "out of memory", "hbm allocation")):
                    raise
                if not any(
                    tag in detail
                    for tag in (
                        "pallas",
                        "mosaic",
                        "prefetchscalargridspec",
                        "compilerparams",
                        "flash_attention",
                        "no module named",
                    )
                ):
                    raise
                nxt: AttentionBackend = (
                    "pallas" if (cur == "flash" and jax.default_backend() == "tpu") else "jax"
                )
                logger.warning("TPU %s attention unavailable, switching to %s: %s", cur, nxt, error)
                self._set_attention_backend(nxt)

    def warm(self, n_frames: int = CLIP) -> None:
        """Pre-compile the primary clip bucket (unified graph + lead VAE encoder)."""
        t0 = time.time()
        bucket = select_bucket(pad_len(n_frames), self.buckets)
        logger.info("TPU LTX: warming XLA graph for %dx%d bucket=%d frames...", self.canvas, self.canvas, bucket)
        blank = np.zeros((bucket, self.canvas, self.canvas, 3), dtype=np.uint8)
        # Warming with lead compiles both the unified denoise graph and the LEAD-frame VAE encoder once
        self.restore_canvas(blank, blank[:LEAD])
        logger.info("TPU LTX: warmup complete in %.1f s", time.time() - t0)

    def restore_clip(self, tr, sp, cc, lead=None) -> np.ndarray:
        return self.restore_canvas(cc.crops, lead)

    def encode_canvas_async(self, crops: np.ndarray) -> _EncodedCanvas:
        """Enqueue H2D transfer + causal VAE encode of raw ``crops`` on TPU without waiting for lead or host sync.

        Because ``ref_latent`` depends only on the raw input clip (never on the previous
        clip's restored seam lead), callers can invoke this immediately after launching the
        previous clip's decode so H2D, D2H, and CPU ``lead_canvas_np`` overlap behind TPU VAE encode.
        """
        t0 = time.time()
        x_bgr = np.ascontiguousarray(crops, dtype=np.uint8)
        if x_bgr.ndim != 4 or x_bgr.shape[-1] != 3 or not x_bgr.size:
            raise ValueError("LTX expects a nonempty (N, H, W, 3) BGR clip")
        n, h, w = x_bgr.shape[:3]
        if h % SCALE_HW != 0 or w % SCALE_HW != 0:
            raise ValueError(f"LTX canvas spatial size must be divisible by {SCALE_HW}, got {h}x{w}")

        # The decoder is noncausal. Feeding it inactive bucket frames would
        # change real frames even if the transformer's keys were masked.
        min_m = pad_len(n)
        m = select_bucket(min_m, self.buckets)
        enc_m = m if (self.vae_tile_frames <= 0 and m > min_m) else min_m
        if enc_m > n:
            padded = np.empty((enc_m, h, w, 3), dtype=np.uint8)
            padded[:n] = x_bgr
            padded[n:] = x_bgr[-1]
            x_bgr = padded

        valid_f = (min_m - 1) // SCALE_T + 1
        f_lat = (m - 1) // SCALE_T + 1
        enc_latent = self.vae.encode_bgr_u8(x_bgr[None], temporal_tile_frames=self.vae_tile_frames)
        _, _, h_lat, w_lat, c = enc_latent.shape
        ref_latent = enc_latent[:, :valid_f] if enc_latent.shape[1] > valid_f else enc_latent
        if f_lat > valid_f:
            ref_latent = jnp.pad(ref_latent, ((0, 0), (0, f_lat - valid_f), (0, 0), (0, 0), (0, 0)))
        lead_f_lat = min((LEAD - 1) // SCALE_T + 1, f_lat)
        return _EncodedCanvas(
            ref_latent=ref_latent,
            n=n,
            valid_f=valid_f,
            f_lat=f_lat,
            lead_f_lat=lead_f_lat,
            h_lat=h_lat,
            w_lat=w_lat,
            c=c,
            m=m,
            w=w,
            h=h,
            t0=t0,
        )

    def denoise_decode_async(self, encoded: _EncodedCanvas, lead: np.ndarray | None = None):
        """Enqueue optional lead VAE encode + 2-step DiT denoise + VAE decode without blocking host."""
        b = int(encoded.ref_latent.shape[0])
        if lead is not None:
            y_bgr = np.ascontiguousarray(lead, dtype=np.uint8)
            lead_latent = self.vae.encode_bgr_u8(y_bgr[None])
            if lead_latent.shape[1] > encoded.lead_f_lat:
                lead_latent = lead_latent[:, : encoded.lead_f_lat]
            lead_strength = self._lead_strength_active
        else:
            zkey = (b, encoded.lead_f_lat, encoded.h_lat, encoded.w_lat, encoded.c)
            lead_latent = self._zero_lead_cache.get(zkey)
            if lead_latent is None:
                lead_latent = jnp.zeros(zkey, dtype=self.dtype)
                self._zero_lead_cache[zkey] = lead_latent
            lead_strength = self._lead_strength_zero

        valid_tokens = np.int32(encoded.valid_f * encoded.h_lat * encoded.w_lat)
        denoised = self._denoise(encoded.ref_latent, lead_latent, lead_strength, valid_tokens)
        out_latent = denoised if getattr(self.vae.cfg, "causal_decoder", False) else denoised[:, : encoded.valid_f]

        tile_lat = max(3, (self.vae_tile_frames + 7) // 8) if self.vae_tile_frames > 0 else 0
        dec_handle = self.vae.decode_bgr_u8_async(out_latent, temporal_tile_latents=tile_lat)
        return (dec_handle, encoded.n, encoded.m, encoded.w, encoded.h, encoded.t0)

    def finish_restore_async(self, pending) -> np.ndarray:
        """Complete an async restore handle from ``denoise_decode_async`` into a C-contiguous BGR clip."""
        dec_handle, n, m, w, h, t0 = pending
        out_bgr_full, is_finite = self.vae.finish_decode_bgr_u8(dec_handle)
        if not is_finite:
            raise RuntimeError("TPU kiyo-ltx produced non-finite (NaN/Inf) values")
        out_bgr = np.ascontiguousarray(out_bgr_full[0, :n])
        logger.debug("TPU LTX clip %d frames (bucket %d, %dx%d): %.2f s", n, m, w, h, time.time() - t0)
        return out_bgr

    def restore_canvas(self, crops: np.ndarray, lead: np.ndarray | None = None) -> np.ndarray:
        """Restore a BGR uint8 clip ``(N, H, W, 3)`` using LTX-2.5 on TPU.

        The transformer and the strictly causal 3D VAE encoder both reuse static
        buckets (trailing padding cannot affect earlier causal latents). The
        noncausal decoder still receives exactly ``min_m`` frames so real frames
        stay numerically identical to upstream.
        """
        enc = self.encode_canvas_async(crops)
        pending = self.denoise_decode_async(enc, lead)
        return self.finish_restore_async(pending)


def precompile_ltx_denoise(
    header: dict,
    meta: dict,
    *,
    prompt_shape: tuple[int, ...] = (1, 1024, 4096),
    quant_mode: QuantMode = "w8a16",
    attention_backend: AttentionBackend = "auto",
    dtype: jnp.dtype | None = None,
    buckets: tuple[int, ...] = (CLIP,),
    canvas: int = 512,
) -> dict[str, object]:
    """Precompile the LTX-2.5 unified denoise XLA executable using zero-HBM abstract shapes.

    Writes directly into JAX's persistent compilation cache (``jax_compilation_cache_dir``)
    so compilation can overlap with downloading the 13+ GB transformer safetensors file.
    """
    if attention_backend not in ("auto", "jax", "pallas", "flash"):
        raise ValueError(f"Unknown LTX attention backend {attention_backend!r}")
    if attention_backend in ("pallas", "flash") and jax.default_backend() != "tpu":
        raise ValueError(f"--attention {attention_backend} requires a TPU")
    ensure_tpu_pallas_imported()

    dt = dtype if dtype is not None else preferred_compute_dtype()
    cfg, tr_params_sds = build_abstract_ltx_params(
        header,
        meta,
        prompt_shape=prompt_shape,
        sigmas=SIGMAS[:-1],
        dtype=dt,
    )
    auto_att = attention_backend == "auto"
    resolved: AttentionBackend = (
        ("flash" if jax.default_backend() == "tpu" and cfg.attention_head_dim == 128 else "jax")
        if auto_att
        else attention_backend
    )

    h_lat = canvas // SCALE_HW
    w_lat = canvas // SCALE_HW
    key_sample = jax.random.PRNGKey(SEED)
    rng_sds = jax.ShapeDtypeStruct(key_sample.shape, key_sample.dtype)
    strength_sds = jax.ShapeDtypeStruct((), jnp.float32)
    context_sds = jax.ShapeDtypeStruct(prompt_shape, dt)
    valid_tokens_sds = jax.ShapeDtypeStruct((), jnp.int32)

    unique_buckets = tuple(dict.fromkeys(select_bucket(pad_len(int(b)), DEFAULT_LTX_FRAME_BUCKETS) for b in buckets))
    t0 = time.time()
    compiled_buckets: list[int] = []

    for bucket in unique_buckets:
        f_lat = (bucket - 1) // SCALE_T + 1
        lead_f_lat = min((LEAD - 1) // SCALE_T + 1, f_lat)
        ref_sds = jax.ShapeDtypeStruct((1, f_lat, h_lat, w_lat, cfg.in_channels), dt)
        lead_sds = jax.ShapeDtypeStruct((1, lead_f_lat, h_lat, w_lat, cfg.in_channels), dt)

        while True:
            cur_cfg = replace(cfg, attention_backend=resolved)
            denoise_jit = jax.jit(partial(_denoise_core, cfg=cur_cfg, quant_mode=quant_mode))
            try:
                t_b = time.time()
                denoise_jit.lower(
                    ref_sds,
                    lead_sds,
                    strength_sds,
                    rng_sds,
                    context_sds,
                    tr_params_sds,
                    valid_tokens=valid_tokens_sds,
                ).compile()
                logger.info(
                    "TPU precompile: LTX denoise bucket=%d (%dx%d, attention=%s, quant=%s) ready in %.1fs",
                    bucket,
                    canvas,
                    canvas,
                    resolved,
                    quant_mode,
                    time.time() - t_b,
                )
                compiled_buckets.append(bucket)
                break
            except Exception as error:
                if not auto_att or resolved not in ("flash", "pallas"):
                    raise
                detail = f"{type(error).__module__} {error}".lower()
                if any(tag in detail for tag in ("resource_exhausted", "out of memory", "hbm allocation")):
                    raise
                nxt: AttentionBackend = (
                    "pallas" if (resolved == "flash" and jax.default_backend() == "tpu") else "jax"
                )
                logger.warning("TPU precompile: %s unavailable, switching to %s: %s", resolved, nxt, error)
                resolved = nxt

    return {
        "backend": resolved,
        "quant": quant_mode,
        "buckets": compiled_buckets,
        "compile_s": round(time.time() - t0, 2),
    }
