# kukkiri on Linux

## Requirements

- An NVIDIA GTX 16-series / RTX 20-series or newer GPU, with driver 580 or newer, or an AMD Radeon RX 7900 / 7800 / 7700
  or RX 9070 / 9060 (alpha; Python 3.12, and the amdgpu driver)
- Python 3.12 or newer with its `venv` module, and `ffmpeg` on the `PATH` (Debian/Ubuntu: `sudo apt install python3-venv
  ffmpeg`; Docker includes both)
- At least 12 GB of free disk space to install (kukkiri and its packages take about 10 GB), plus the models (about
  450 MB for kiyo-v4, about 17 GB for kiyo-ltx) and room for the restored videos
- For kiyo-ltx: a C compiler and Python's headers make it faster (`sudo apt install build-essential python3-dev`)

## Install

```
git clone https://github.com/treehog2/kukkiri && cd kukkiri
./install.sh            # add --gui for the desktop app
```

`install.sh` checks the NVIDIA driver (or finds an AMD GPU and installs AMD's PyTorch instead), Python and ffmpeg, installs kukkiri and kiyo-ltx's packages into `.venv` and
runs `kukkiri check`. `KUKKIRI_VENV=/path/to/venv` picks another folder, and `PYTHON=/path/to/python3.12` another
Python. To install by hand instead, the pinned packages are in [packaging/linux](../packaging/linux).

Then run it from the `.venv` folder (or after `source .venv/bin/activate`):

```
.venv/bin/kukkiri restore input.mp4
```

To update: `git pull`, then `./install.sh` again. Run from a clone, kukkiri reports its version as `0.0.0.dev0`; the
log still lists everything else.

## Docker

The image needs the NVIDIA Container Toolkit and driver 580 or newer, and includes kiyo-ltx's packages:

```
docker run --rm --gpus all -v "$PWD:/data" -v "$PWD/weights:/weights" -e KUKKIRI_LOG_DIR=/data/logs \
    ghcr.io/treehog2/kukkiri restore /data/input.mp4 -o /data/restored.mp4 --weights /weights
```

- Keep the weights folder mounted writable: the GPU engines built on the first run are saved there and reused
  ([where the models are](weights.md)).
- `KUKKIRI_LOG_DIR=/data/logs` keeps the run's log next to your video: without it, the log is lost with the container.
- The image asks for the GPU's video decoder and encoder (`NVIDIA_DRIVER_CAPABILITIES=all`). If they still fail to open
  (an `NVENC` or `cuvid` error), check whether the host overrides video access (some cloud GPU rentals do) or lacks
  support for the video's codec; the log shows other causes.
- `ghcr.io/treehog2/kukkiri:<version>` (for example `:0.12.2`) pins a release; without a tag you get the latest.
- To build the image yourself: `docker build -t kukkiri .`

## Desktop app

`./install.sh --gui` also installs the desktop app; start it with `.venv/bin/kukkiri-gui` (or `kukkiri-gui` after
`source .venv/bin/activate`). It works as described in the [Windows guide](windows.md).

## Faster kiyo-ltx kernels (optional)

With the [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) package installed in kukkiri's environment
(`pip install comfy-kitchen`), kiyo-ltx runs its self-attention and the VAE's convolutions on comfy-kitchen's kernels,
which is faster on some GPUs. The output differs very slightly. The log says `self-attention on comfy-kitchen's int8
kernel` when they are used; `KUKKIRI_LTX_KITCHEN=0` turns them off.

On an RTX 50 GPU, `KUKKIRI_LTX_NVFP4=1` also turns most of the model's weights into 4-bit ones (NVFP4) when it loads: faster,
with less memory while restoring, and a little less exact. Nothing more is downloaded. Loading takes about 10 s longer, so it
pays off on `--full-frame` and longer kiyo-ltx runs more than on short restores.

## Several GPUs

`--gpu 1` picks one GPU (numbered as in `nvidia-smi`). `--gpus 0,1` (or `all`) restores each video split across
several GPUs at once; an interrupted run resumes when run again.

## Logs

Every run keeps a log, by default in `~/.cache/kukkiri/logs` (the last 30; in Docker, set `KUKKIRI_LOG_DIR` as above).
Please attach it to bug reports. kukkiri replaces your user folder, video names and their folders in it, but read it
before posting.

## If it runs out of memory

- `--max-1080p` restores videos above 1080p at 1080p.
- `KUKKIRI_FRAME_BUDGET_GB=1` holds fewer decoded frames on the GPU (the default is 6 GB, less on small GPUs and in
  kiyo-ltx's passes).
- `KUKKIRI_LTX_STAGED=1` runs kiyo-ltx in separate passes (detection, kiyo-ltx, then kiyo), as on GPUs under 12 GB (under 16 GB for video above 1080p); `KUKKIRI_LTX_STAGED=0` keeps it in one pass, also after running out of GPU memory.

## GPU memory

kukkiri sets `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7`, so PyTorch hands unused
GPU memory back on long runs. Your own `PYTORCH_CUDA_ALLOC_CONF` replaces it (`backend:native` turns this default off).
The log's setup line shows the value in use.
