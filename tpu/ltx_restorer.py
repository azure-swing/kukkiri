"""Pure JAX IC-LoRA diffusion restorer (kiyo-ltx-v1.1 / kiyo-ltx-v1) for Google TPU v6e.

Implements the exact inference pipeline from ``kukkiri.ltx.LtxRestorer`` without PyTorch:
- BGR uint8 -> RGB [-1, 1] -> Causal 3D VAE encode (NDHWC)
- IC-LoRA Reference-Video Conditioning (concatenated clean reference tokens)
- Optional seam lead-frame conditioning (``VideoConditionByLatentIndex``, strength=0.85)
- 2-step distilled Euler sampler (``SIGMAS = (1.0, 0.725, 0.0)``)
- Static temporal bucketing (17, 33, 49, 65, 81, 97 frames) to eliminate XLA recompilations
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from kukkiri.geometry import CLIP, LEAD
from kukkiri.weights import adapter_extra, lora_path, ltx_paths
from tpu.ltx_transformer import LtxTransformerConfig, load_ltx_transformer_params, precompute_rope_freqs, x0_predict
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
) -> jax.Array:
    """Unified JIT-compiled IC-LoRA Euler denoising loop on TPU.

    Uses a single static graph for both no-lead (``lead_strength=0.0``) and with-lead
    (``lead_strength=0.85``) clips, scans the Euler steps via ``jax.lax.scan`` (4x fewer
    compiled 48-block scan bodies per bucket), precomputes FP32 3D RoPE once on the
    half-length target grid and mirrors it for reference tokens, generates initial noise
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

    # Precompute FP32 3D RoPE once on pos_single and mirror across [target, ref] (4x less trig work)
    cos_single, sin_single = precompute_rope_freqs(pos_single, cfg, jnp.float32)
    pe = (
        jnp.concatenate([cos_single, cos_single], axis=1),
        jnp.concatenate([sin_single, sin_single], axis=1),
    )

    # Target initial clean latent & denoise mask
    lead_str_f32 = lead_strength.astype(jnp.float32)
    tgt_clean = jnp.zeros((b, n_tgt, c), dtype=dtype).at[:, :n_lead].set(lead_tokens.astype(dtype))
    tgt_mask = jnp.ones((b, n_tgt, 1), dtype=jnp.float32).at[:, :n_lead].set(1.0 - lead_str_f32)

    # Keyframes mask marks only target's first latent frame (not reference tokens)
    kf_tgt = jnp.zeros((b, n_tgt, 1), dtype=jnp.float32).at[:, :tokens_per_frame].set(1.0)
    kf_ref = jnp.zeros((b, n_tgt, 1), dtype=jnp.float32)
    keyframes_mask = jnp.concatenate([kf_tgt, kf_ref], axis=1)

    # Concatenate target + reference conditioning tokens (IC-LoRA)
    ref_mask = jnp.zeros((b, n_tgt, 1), dtype=jnp.float32)
    clean_latent = jnp.concatenate([tgt_clean, ref_tokens], axis=1)
    denoise_mask = jnp.concatenate([tgt_mask, ref_mask], axis=1)
    positions = jnp.concatenate([pos_single, pos_single], axis=2)

    # Boolean masks for compact 3-segment AdaLN modulation (lead / target / ref)
    tok_idx = jnp.arange(2 * n_tgt, dtype=jnp.int32)
    is_lead = jnp.broadcast_to((tok_idx < n_lead)[None, :, None], (b, 2 * n_tgt, 1))
    is_ref = jnp.broadcast_to((tok_idx >= n_tgt)[None, :, None], (b, 2 * n_tgt, 1))

    # Generate Gaussian noise inside XLA (zero eager host dispatch) and lerp(clean, noise, denoise_mask)
    noise_tokens = jax.random.normal(rng_key, (b, 2 * n_tgt, c), dtype=jnp.float32)
    latent = (
        clean_latent.astype(jnp.float32) * (1.0 - denoise_mask)
        + noise_tokens * denoise_mask
    ).astype(dtype)

    # Scan distilled Euler steps via jax.lax.scan: SIGMAS = (1.0, 0.725, 0.0)
    sigmas_cur = jnp.asarray(SIGMAS[:-1], dtype=jnp.float32)
    sigmas_next = jnp.asarray(SIGMAS[1:], dtype=jnp.float32)

    def _euler_step(carry_latent, step_sigmas):
        sigma_val, sigma_next = step_sigmas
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
            carry_latent,
            positions,
            denoise_mask,
            sigma_vec,
            context,
            keyframes_mask,
            params,
            cfg,
            quant_mode=quant_mode,
            ts_segments=(ts_values_3, is_lead, is_ref),
            pe=pe,
        )
        # post_process_latent: clamp conditioned positions back to clean_latent
        denoised = (
            denoised.astype(jnp.float32) * denoise_mask
            + clean_latent.astype(jnp.float32) * (1.0 - denoise_mask)
        ).astype(dtype)

        # EulerDiffusionStep
        dt = sigma_next - sigma_val
        velocity = (carry_latent.astype(jnp.float32) - denoised.astype(jnp.float32)) / sigma_val
        next_latent = (carry_latent.astype(jnp.float32) + velocity * dt).astype(dtype)
        return next_latent, None

    latent, _ = jax.lax.scan(_euler_step, latent, (sigmas_cur, sigmas_next))

    # Clear reference conditioning tokens and unpatchify back to (B, F', H', W', C)
    out_tokens = latent[:, :n_tgt]
    return _unpatchify_latent_ndhwc(out_tokens, f_lat, h_lat, w_lat)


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
        version: str | None = "ltx-v1.1",
        strength: float = 1.0,
        adapter: Path | None = None,
        quant_mode: QuantMode = "w8a16",
        buckets: tuple[int, ...] = DEFAULT_LTX_FRAME_BUCKETS,
        dtype: jnp.dtype | None = None,
        vae_tile_frames: int = 0,
    ) -> None:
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
        self.vae = JaxLtxVae(vae_path, dtype=self.dtype)

        # Single unified JIT graph handles both no-lead (lead_strength=0.0) and with-lead (0.85)
        self._denoise_jit = jax.jit(
            lambda ref, lead, lstr, rkey, ctx, p: _denoise_core(
                ref, lead, lstr, rkey, ctx, p, self.cfg, self.quant_mode
            )
        )
        self._rng_key = jax.random.PRNGKey(SEED)
        self._lead_strength_zero = jnp.float32(0.0)
        self._lead_strength_active = jnp.float32(LEAD_STRENGTH)
        self._zero_lead_cache: dict[tuple[int, int, int, int, int], jax.Array] = {}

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

    def restore_canvas(self, crops: np.ndarray, lead: np.ndarray | None = None) -> np.ndarray:
        """Restore a BGR uint8 clip ``(N, H, W, 3)`` using LTX-2.5 on TPU.

        Pads temporally to the smallest static bucket (``17/33/49/65/81/97``) so XLA
        reuses compiled executables across clips of varying length.
        """
        t0 = time.time()
        x_bgr = np.ascontiguousarray(crops, dtype=np.uint8)
        n, h, w = x_bgr.shape[:3]
        if h % SCALE_HW != 0 or w % SCALE_HW != 0:
            raise ValueError(f"LTX canvas spatial size must be divisible by {SCALE_HW}, got {h}x{w}")

        # Pad to 8k+1, and snap to static bucket whenever buckets are configured (512x512 or --full-frame)
        min_m = pad_len(n)
        m = select_bucket(min_m, self.buckets) if self.buckets else min_m
        if m > n:
            pad_frames = np.repeat(x_bgr[-1:], m - n, axis=0)
            x_bgr = np.concatenate([x_bgr, pad_frames], axis=0)

        # Fused uint8 BGR -> BF16 RGB [-1, 1] inside VAE JIT (4x less Host->TPU transfer)
        ref_latent = self.vae.encode_bgr_u8(x_bgr[None], temporal_tile_frames=self.vae_tile_frames)
        b, f_lat, h_lat, w_lat, c = ref_latent.shape
        lead_f_lat = min((LEAD - 1) // SCALE_T + 1, f_lat)

        if lead is not None:
            y_bgr = np.ascontiguousarray(lead, dtype=np.uint8)
            lead_latent = self.vae.encode_bgr_u8(y_bgr[None])
            if lead_latent.shape[1] > lead_f_lat:
                lead_latent = lead_latent[:, :lead_f_lat]
            lead_strength = self._lead_strength_active
        else:
            zkey = (b, lead_f_lat, h_lat, w_lat, c)
            lead_latent = self._zero_lead_cache.get(zkey)
            if lead_latent is None:
                lead_latent = jnp.zeros(zkey, dtype=self.dtype)
                self._zero_lead_cache[zkey] = lead_latent
            lead_strength = self._lead_strength_zero

        out_latent = self._denoise_jit(ref_latent, lead_latent, lead_strength, self._rng_key, self.context, self.tr_params)

        tile_lat = (self.vae_tile_frames - 1) // 8 + 1 if self.vae_tile_frames > 0 else 0
        out_bgr_full, is_finite = self.vae.decode_bgr_u8(out_latent, temporal_tile_latents=tile_lat)

        if not is_finite:
            raise RuntimeError("TPU kiyo-ltx produced non-finite (NaN/Inf) values")

        out_bgr = np.ascontiguousarray(out_bgr_full[0, :n])
        logger.debug("TPU LTX clip %d frames (bucket %d, %dx%d): %.2f s", n, m, w, h, time.time() - t0)
        return out_bgr
