# kukkiri TPU/JAX Edition (Google TPU v6e Trillium / Colab TPU)

Pure **JAX** port of `kukkiri` designed specifically for Google Cloud TPU **v6e (Trillium)** and **Google Colab TPU** runtimes, with **zero PyTorch / CUDA / TensorRT dependency** and full integration with kukkiri's video transcoding, tracking, blending, audio/subtitle muxing, and live HLS streaming pipeline.

All TPU code is isolated inside this `tpu/` directory so upstream `kukkiri/` files remain untouched.

---

## Key TPU v6e Optimizations

1. **48-Layer `jax.lax.scan` + Unified Single-Graph Euler Scan (`tpu/ltx_transformer.py`, `tpu/ltx_restorer.py`)**
   - Stacks all 48 identical LTX-2.5 DiT blocks along axis 0 on host CPU before upload (eliminating 2x HBM peak during load) and executes them via `jax.lax.scan`.
   - Unifies no-lead and with-lead inference into a single JIT graph (`lead_strength = 0.0` vs `0.85`), scans the distilled Euler steps via `jax.lax.scan`, generates noise inside XLA, and hoists FP32 3D RoPE outside the Euler loop (computed once on the half-length target grid and mirrored).
   - Evaluates AdaLN-Single only on the 3 discrete IC-LoRA timestep buckets (~220 KB instead of streaming a 490 MB modulation tensor 48x from HBM).
   - Fuses self-attention `to_q`/`to_k`/`to_v` into `to_qkv` (and cross-attention `to_k`/`to_v` into `to_kv`) at load time, and shares pre-quantized INT8 activations between QKV/Q and gate logits in `w8a8`.
2. **INT8 Weight Residency Inside 32 GB HBM + Pallas TPU FlashAttention (`tpu/ops.py`, `tpu/weights.py`)**
   - Keeps the 22B distilled LTX-2.5 weights in INT8 (~13.4 GB) + 3D VAE in BF16 (~1.5 GB) = **~15 GB total HBM**.
   - Dispatches self-attention (`head_dim=128`, `T >= 128`) to Pallas TPU `flash_attention` — automatically padding arbitrary resolutions (e.g. `--full-frame` 720p/1080p) to multiples of 128 with `SegmentIds` masking so the `O(T^2)` score matrix (~5.7 GB for 97-frame clips) is never materialized in HBM.
   - Fits comfortably on a **single TPU v6e-1 (32 GB HBM)** with **zero CPU offload and zero 3-pass staging**.
   - Supports two matmul modes:
     - `--quant w8a16` (default): INT8 weights cast to BF16 inside fused XLA matmuls with post-matmul FP32 per-channel scaling (TPU v6e 918 TFLOPS BF16).
     - `--quant w8a8`: Dynamic per-token INT8 activation quantization (reciprocal multiply, automatic W8A16 fallback for `<= 16` tokens) + native `INT8 x INT8 -> INT32` dot_general (TPU v6e 1836 TOPS INT8 MXU, matching `kukkiri.ltx.Int8Linear`).
   - Merges `kiyo-ltx-v1.1` LoRA adapters directly into INT8 weights at load time in shape-grouped `jax.vmap` batches (zero runtime LoRA overhead).
3. **Native NDHWC / NHWC 3D Video VAE with Fused `uint8` I/O (`tpu/ltx_vae.py`)**
   - Exact JAX port of `CausalVideoAutoencoder` (170 tensors) operating natively in TPU-optimal `NDHWC` layout with pre-transposed `DHWIO` kernels, FP32 `per_channel_statistics`, and `jax.lax.scan`-stacked `res_x` 3D ResBlock stages.
   - Fuses `uint8 BGR <-> BF16 RGB` conversion and finiteness checks directly inside VAE JIT (4x lower host↔TPU PCIe transfer).
   - Includes exact causal-aligned temporal tiling (`--vae-tile-frames`) with zero CPU→TPU→CPU round-trip in tiled `decode_bgr_u8`.
4. **Static Temporal Bucketing + Persistent XLA Cache (`tpu/runtime.py`)**
   - Clips pad to fixed temporal buckets (`17, 33, 49, 65, 81, 97` for LTX; `16, 32, 64, 96` for BasicVSR++; single `97`-frame bucket for multi-clip `--full-frame` videos) so XLA executables are reused across clips including the final tail clip.
   - Persistent compilation cache (`--xla-cache`, e.g. on Google Drive in Colab) eliminates recompilation across restarts.
5. **Native JAX RF-DETR Detector via ONNX-to-JAX Compiler (`tpu/detector_jax.py`)**
   - Compiles kukkiri's official pre-exported `rfdetr-seg-medium.h16.onnx` (batch=32) directly into a `@jax.jit` TPU BF16 function, with automatic CPU ONNXRuntime fallback (`--detector-backend auto`).
6. **Pure JAX BasicVSR++ with DCNv2 + Double `lax.scan` (`tpu/basicvsrpp_jax.py`)**
   - Pure JAX modulated deformable convolution (`deform_conv2d_nhwc`) + `SPyNet` + double `lax.scan` across frames and ResBlocks with fused `uint8 BGR <-> BF16 RGB` I/O inside XLA for small mosaics (`< --ltx-min-size`) or `kiyo-v4` mode.
   - Tip: pass `--ltx-min-size 0` on TPU v6e to route **all** mosaics straight to LTX-2.5 and skip BasicVSR++ entirely.
7. **CPU-Optimized FFmpeg Decode/Encode & Full Muxing Parity (`tpu/video_io.py`, `tpu/pipeline.py`)**
   - Tuned for hardware-codec-free TPU VMs (no NVDEC/NVENC): multi-threaded FFmpeg decode (`-threads`, `-filter_threads`), FFmpeg-side downscaling (`--max-1080p`) and stride decimation (`select`), zero-copy per-frame pipe reads, enlarged Linux pipes (`F_SETPIPE_SZ`), explicit `libx264`/`libx265` thread-pool control (`-x265-params pools=...`), bounded async writer queue, and async decode/encode overlap in `--full-frame`.
   - Zero-PyTorch section cutting (`--start`/`--duration`), automatic odd-dimension padding, and audio-only AAC transcoding for non-MP4 audio (WMA/Vorbis/DTS/FLAC) with zero video re-encoding.
   - Reuses `kukkiri.video_io`, `kukkiri.mux.LiveMuxer`, `kukkiri.tracker.GappedTracker`, `kukkiri.geometry`, and `kukkiri.patch` for audio tracks, embedded subtitles (MP4 text / MKV full), SAR, rotation, VFR sync, face-mosaic exclusion, Gaussian local-mean color matching, `--live` HLS streaming, `--patch` delta files, and damaged-file auto-repair.

---

## Quick Start (Colab TPU v6e / Cloud TPU VM)

Open **`tpu/colab_tpu_v6e.ipynb`** in Google Colab (Runtime -> Change runtime type -> **TPU v6e-1**), or run from CLI:

```bash
# 1. Install lightweight non-PyTorch dependencies (Colab TPU already includes jax[tpu])
pip install -r tpu/requirements-tpu.txt

# 2. Check TPU device, HBM, FFmpeg, and XLA cache
python -m tpu check --model kiyo-ltx-v1.1

# 3. Download weights (supports HF_ENDPOINT=https://hf-mirror.com)
python -m tpu download-weights ./weights/ltx-v1.1 --model kiyo-ltx-v1.1

# 4. Benchmark compiled steady-state throughput on your TPU
python -m tpu benchmark --model kiyo-ltx-v1.1 --weights ./weights/ltx-v1.1 --quant w8a16 --frames 97

# 5. Restore a 15-second test section first
python -m tpu restore input.mp4 -o test_out.mp4 \
    --model kiyo-ltx-v1.1 \
    --weights ./weights/ltx-v1.1 \
    --xla-cache ./xla_cache \
    --start 0:30 --duration 15

# 6. Full video restore (route all mosaics to LTX + preserve MKV subtitles)
python -m tpu restore input.mkv -o restored.mkv \
    --model kiyo-ltx-v1.1 \
    --weights ./weights/ltx-v1.1 \
    --xla-cache ./xla_cache \
    --ltx-min-size 0 \
    --quant w8a8
```

---

## File Layout

| File | Purpose |
| :--- | :--- |
| `tpu/runtime.py` | TPU v6e detection, HBM probing, persistent XLA cache, static frame bucketing |
| `tpu/ops.py` | W8A16/W8A8 linear, RMSNorm, PixelNorm, fused SDPA, NDHWC CausalConv3D, pure JAX `grid_sample` & DCNv2 |
| `tpu/weights.py` | Zero-PyTorch safetensors loader (native BF16 bitcast) + JAX LoRA merging & INT8 requantization |
| `tpu/ltx_vae.py` | Pure JAX `CausalVideoAutoencoder` (3D Encoder + Decoder + temporal tiling) |
| `tpu/ltx_transformer.py` | Pure JAX LTX-2.5 22B Video-Only DiT (`lax.scan` 48 blocks, 3D Split RoPE, CA-AdaLN, Gated Attention) |
| `tpu/ltx_restorer.py` | IC-LoRA 2-step Euler diffusion restorer with lead-frame seam conditioning & static bucketing |
| `tpu/basicvsrpp_jax.py` | Pure JAX BasicVSR++ (`kiyo-v4`) with SPyNet + pure JAX DCNv2 + double `lax.scan` |
| `tpu/detector_jax.py` | ONNX-to-JAX static graph compiler for official RF-DETR FP16 ONNX + CPU ORT fallback |
| `tpu/video_io.py` | Zero-PyTorch FFmpeg frame store, multi-core encoder, section cutting, repair, and `LiveMuxer` integration |
| `tpu/pipeline.py` | Full end-to-end streaming restoration pipeline (detect, track, route, restore, color-match, blend, mux) |
| `tpu/cli.py` | CLI (`check`, `download-weights`, `benchmark`, `restore`) |
| `tpu/colab_tpu_v6e.ipynb` | Ready-to-run Google Colab TPU v6e notebook with Drive caching |
| `tpu/tests/` | Unit & numerical parity tests (`test_ops_and_models.py`, `test_e2e_pipeline.py`) |
