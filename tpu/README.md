# kukkiri TPU/JAX Edition (Google TPU v6e Trillium / Colab TPU)

Pure **JAX** port of `kukkiri` designed specifically for Google Cloud TPU **v6e (Trillium)** and **Google Colab TPU** runtimes, with **zero PyTorch / CUDA / TensorRT dependency** and full integration with kukkiri's video transcoding, tracking, blending, audio/subtitle muxing, and live HLS streaming pipeline.

All TPU code is isolated inside this `tpu/` directory so upstream `kukkiri/` files remain untouched.

---

## LTX inference on v6e

The default `--attention auto` prefers JAX's built-in TPU `flash_attention` (`--attention flash`, using `SegmentIds` to isolate padded tokens on both halves; measured 1.53× faster than custom Pallas on v6e-1 at 8.41 ms vs 12.90 ms for 97-frame video self-attention), and on TPU falls back through the custom forward-only JAX/Pallas kernel (`--attention pallas`) before tiled JAX (`--attention jax`). Explicit `--attention flash` or `--attention pallas` reports compilation failures directly. All three paths live in [ltx_attention.py](ltx_attention.py).

- At 512×512, 97 frames produce 13 latent frames and 3,328 spatial-temporal tokens per half. Each of the 32 heads sees a combined sequence of 6,656 target and reference tokens. The same kernel handles 1,024 text keys per head.
- Attention processes 256 queries and 512 keys per tile with FP32 running maxima, denominators and accumulators. The TPU grid parallelizes by batch, head and query tile and streams the key/value tiles through VMEM. Both backends preserve full noncausal attention. Storage for scores stays bounded per tile. Arithmetic still grows quadratically with video sequence length.
- Length bucketing applies to the 48-layer DiT. Both video halves share one dynamic valid length and one FP32 RoPE grid. Short clips use the minimum `8k+1` VAE length. Extra bucket positions are excluded from attention and removed before the noncausal decoder. The two Euler steps update only the target and reuse the clean reference.
- The loader memory-maps safetensors, stacks and transposes QKV/KV/FFN layers across CPU threads in cache-friendly tiles, and merges the 480 released LTX v1.2/v1.1 LoRA pairs on the device. Sparse and mixed adapters retain the general merge path. The two fixed prompt K/V sets replace the text projections when they fit in the same storage budget. A new prompt, strength or quantization mode requires reloading the restorer.
- `--quant w8a16` keeps INT8 weights and uses floating point activations. `--quant w8a8` also quantizes activations per token above 16 rows and accumulates into INT32. The feed-forward layer tiles long sequences to bound its expanded activations.
- The VAE keeps temporal overlap and FP32 blending on the device. Tiling changes available temporal context. Full-frame mode defaults to a 40-frame tile budget, aligned to the causal grid. Set `--vae-tile-frames` to at least 97 for an untiled standard full-frame clip if memory permits.
- RF-DETR compiles the release ONNX graph with JAX and transfers a detection summary plus packed masks for threshold hits in pages of 128. `--detector-backend ort` uses ONNX Runtime on CPU. BF16 scores and masks can differ near decision thresholds.
- `--ltx-min-size 0` routes every eligible crop to LTX and skips loading BasicVSR++. `--full-frame` skips detection. FFmpeg decoding and encoding run on CPU. Only the 12 overlapping full-frame samples are blended in FP32.

## Check the attention kernels without weights

Run these commands on the target device from the repository root. The benchmark warms each executable, synchronizes every timed call, and compares sampled rows with an independent FP32 calculation over all keys. It reports compiler temporary bytes when the backend provides them. Those bytes exclude the rest of the model and allocator overhead.

```bash
python -m tpu benchmark-attention --attention all --frames 97 --runs 5
python -m tpu benchmark-attention --attention all --width 1920 --height 1080 --frames 97 --runs 3
```

The last command uses the padded 1920×1088 token grid. For a quick CPU check use `--attention jax --heads 1 --frames 9`. The CPU tests exercise Pallas in interpret mode. Release-weight smoke tests are separate. TPU throughput and peak HBM depend on the device, runtime and video dimensions. Use the model benchmark below to measure the full restoration call. Large full-frame clips may require a smaller tile or resolution.

## Quick Start (Colab TPU v6e / Cloud TPU VM)

Open **`tpu/colab_tpu_v6e.ipynb`** in Google Colab (Runtime -> Change runtime type -> **TPU v6e-1**), or run from CLI:

```bash
# 0. On Cloud TPU v6e VMs (`--version=v2-alpha-tpuv6e`, which ships with Python 3.10),
#    create a Python 3.12+ venv via uv so you get modern `jax >= 0.12` + `libtpu >= 0.0.53`.
#    Avoid Python 3.10 + old jax 0.6.x / libtpu 0.0.17 (which can SIGSEGV when compiling Conv layers).
#    Fast install with uv (~5s):
#      uv venv --python 3.12 .venv
#      uv pip install --python .venv/bin/python -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html -r tpu/requirements-tpu.txt

# 1. Install lightweight non-PyTorch dependencies (Colab TPU already includes jax[tpu])
pip install -r tpu/requirements-tpu.txt

# 2. Check TPU device, HBM, FFmpeg, and weights (defaults to kiyo-ltx-v1.2 + detector v2)
python -m tpu check --model kiyo-ltx-v1.2

# 3. Download weights in parallel (supports HF_ENDPOINT / optional HF_TOKEN) while precompiling XLA cache on TPU
python -m tpu download-weights ./weights/ltx-v1.2 --model kiyo-ltx-v1.2 --xla-cache ./xla_cache

# 4. Benchmark compiled steady-state throughput on your TPU (use --quant both to compare w8a16 vs w8a8)
python -m tpu benchmark --model kiyo-ltx-v1.2 --weights ./weights/ltx-v1.2 --xla-cache ./xla_cache --quant both --frames 97

# 5. Restore a 15-second test section first
python -m tpu restore input.mp4 -o test_out.mp4 \
    --model kiyo-ltx-v1.2 \
    --weights ./weights/ltx-v1.2 \
    --xla-cache ./xla_cache \
    --start 0:30 --duration 15

# 6. Full video restore (route all mosaics to LTX + preserve MKV subtitles)
python -m tpu restore input.mkv -o restored.mkv \
    --model kiyo-ltx-v1.2 \
    --weights ./weights/ltx-v1.2 \
    --xla-cache ./xla_cache \
    --ltx-min-size 0 \
    --quant w8a8
```

---

## File Layout

| File | Purpose |
| :--- | :--- |
| `tpu/runtime.py` | TPU v6e detection, HBM probing, persistent XLA cache, static frame bucketing |
| `tpu/ops.py` | W8A16/W8A8 linear, RMSNorm, PixelNorm, NDHWC CausalConv3D, pure JAX `grid_sample` & DCNv2 |
| `tpu/weights.py` | Zero-PyTorch safetensors loader (native BF16 bitcast) + JAX LoRA merging & INT8 requantization |
| `tpu/ltx_vae.py` | Pure JAX `CausalVideoAutoencoder` (3D Encoder + Decoder + temporal tiling) |
| `tpu/ltx_attention.py` | Noncausal LTX attention in Pallas and portable JAX |
| `tpu/benchmark_attention.py` | Weight-free timing and sampled FP32 reference check |
| `tpu/ltx_transformer.py` | Pure JAX LTX-2.5 22B Video-Only DiT (`lax.scan` 48 blocks, 3D Split RoPE, CA-AdaLN, Gated Attention) |
| `tpu/ltx_restorer.py` | IC-LoRA 2-step Euler diffusion restorer with lead-frame seam conditioning & static bucketing |
| `tpu/basicvsrpp_jax.py` | Pure JAX BasicVSR++ (`kiyo-v4`) with SPyNet + pure JAX DCNv2 + double `lax.scan` |
| `tpu/detector_jax.py` | ONNX-to-JAX static graph compiler for official RF-DETR FP16 ONNX + CPU ORT fallback |
| `tpu/video_io.py` | Zero-PyTorch FFmpeg frame store, multi-core encoder, section cutting, repair, and `LiveMuxer` integration |
| `tpu/pipeline.py` | Full end-to-end streaming restoration pipeline (detect, track, route, restore, color-match, blend, mux) |
| `tpu/cli.py` | CLI (`check`, `download-weights`, `benchmark-attention`, `benchmark`, `restore`) |
| `tpu/colab_tpu_v6e.ipynb` | Ready-to-run Google Colab TPU v6e notebook with Drive caching |
| `tpu/tests/` | Numerical, JIT, Pallas interpreter and FFmpeg regression tests |
