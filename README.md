<img src="docs/media/logo.png" width="96" alt="kukkiri logo">

# kukkiri

Restore mosaic-censored video. kukkiri finds the pixelated areas in every frame, follows them through the scene and
rebuilds what is under them, then writes the result back into the original video with its sound. It streams the
video, so a two-hour film needs no more memory than a two-minute clip.

It also works the other way: [`kukkiri add-mosaic`](#add-mosaics) adds a block mosaic over the areas that are
normally censored.

> **kukkiri is in beta.** Please expect some issues and regular updates.

[![original, mosaic and kukkiri side by side](docs/media/strawberry.webp)](docs/media/strawberry.mp4)

*Left to right: original, mosaic, kukkiri (kiyo-ltx-v1, `--sensitivity high`). An AI-generated clip with a synthetic mosaic; click for the full-quality video.*

## Requirements

- An NVIDIA GTX 16-series / RTX 20-series or newer GPU (compute capability 7.5+) and driver 580 or newer, an AMD
  Radeon RX 7900 / 7800 / 7700 or RX 9070 / 9060 on Windows or Linux (and the graphics of recent Ryzen processors on Windows) ([alpha](docs/windows.md#amd-gpus-alpha)),
  or an Apple Silicon Mac ([experimental](#mac-apple-silicon-experimental))
- With pip: Python 3.10+ and `ffmpeg` on the `PATH` (the Windows app includes both)

## Install

### Windows

Download the installer, [kukkiri-setup.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup.exe)
(about 3 GB), and follow the [Windows guide](docs/windows.md), which walks through installing and using the app with
screenshots. For an AMD GPU, download [kukkiri-setup-amd.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup-amd.exe) instead
([alpha](docs/windows.md#amd-gpus-alpha)).

On Windows, use the installer rather than pip: a working pip setup needs NVIDIA's package index
(`--extra-index-url https://pypi.nvidia.com`), PyTorch's CUDA 13 builds, ffmpeg on the `PATH` and the CUDA 12 runtime
next to PyNvVideoCodec, all of which the installer brings with it. A plain `pip install` can pick a CPU-only PyTorch
or versions that do not work together.

### Linux

```
git clone https://github.com/treehog2/kukkiri && cd kukkiri
./install.sh            # add --gui for the desktop app
```

Or with Docker (NVIDIA Container Toolkit, driver 580 or newer):

```
docker run --rm --gpus all -v "$PWD:/data" -v "$PWD/weights:/weights" -e KUKKIRI_LOG_DIR=/data/logs \
    ghcr.io/treehog2/kukkiri restore /data/input.mp4 -o /data/restored.mp4 --weights /weights
```

Details, the desktop app, several GPUs and memory settings: [Linux guide](docs/linux.md).

### Mac (Apple Silicon, experimental)

```
brew install ffmpeg
git clone https://github.com/treehog2/kukkiri && cd kukkiri
python3 -m venv .venv && source .venv/bin/activate    # Python 3.10 or newer
pip install .
kukkiri restore input.mp4
```

- `restore` with kiyo-v4 and `add-mosaic` work; VR needs an NVIDIA GPU. kiyo-ltx is experimental here: very slow (about 1 frame a second) and refused on Macs with less than 36 GB of memory. To set it up, in the same environment:

```
pip install ".[ltx]"
LTX=https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip
pip install --no-deps torchaudio==2.11.0 cloudpickle "ltx-core @ $LTX#subdirectory=packages/ltx-core" "ltx-pipelines @ $LTX#subdirectory=packages/ltx-pipelines"
```
- A 2-minute 720p film takes about 2 minutes on a high-end chip; smaller chips will be slower.
- It uses about 3 GB of memory at 1080p and 9 GB at 4K; `--max-1080p` lowers that.

### ComfyUI

[ComfyUI-kukkiri](https://github.com/treehog2/ComfyUI-kukkiri) adds Kukkiri Mosaic Restore and Kukkiri Mosaic Add
nodes (they run an installed kukkiri), plus a core-nodes workflow for the kiyo-ltx LoRA alone.

## Models

| | kiyo-v4 (default) | kiyo-ltx-v1.2 |
|---|---|---|
| Best for | speed | the clearest detail on larger mosaics |
| GPU memory | 6 GB or more (videos above 1080p are restored at 1080p below 8 GB) | 8 GB or more, 6 GB on RTX 30 and newer (slower below 32 GB) |
| First-use download | about 450 MB | about 17 GB |
| Speed on a high-end GPU | a 2-minute 720p film in about 20 seconds | a 10-second 1080p clip in about 45 seconds, including loading the model |

Smaller GPUs are slower. The weights are downloaded on first use ([where they go](docs/weights.md)), and the first run
on a machine takes a few extra minutes to prepare the GPU. kiyo-ltx sends small mosaics to kiyo and the larger ones to
Lightricks' LTX-2.5 video model, fine-tuned to restore mosaics; its memory modes, system memory needs and licence are
in [docs/kiyo-ltx.md](docs/kiyo-ltx.md). The earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` are still available.

## Usage

```
kukkiri restore input.mp4 -o restored.mp4
kukkiri restore input.mp4 --model kiyo-ltx-v1.2
kukkiri restore movies/ extra.mkv -o restored/                       # several files and folders, one after another
kukkiri restore input.mp4 -o section.mp4 --start 37:45 --duration 30   # only part (mp4: from the keyframe before)
```

Without `-o` the result goes next to the input as `<name>.kukkiri-<model>.mp4`. Before restoring, kukkiri samples the
file and skips it when there is nothing to restore (already uncensored or already processed). In a batch, a file that
is declined or fails is reported and the rest go on; earlier kukkiri outputs in those folders are left out. Inputs the
GPU decoder cannot read directly (AVI, WMV, MPEG-TS, ...) are converted to MP4 first.

Subtitles are kept. Image subtitles (e.g. Blu-ray) need an `.mkv` output: `-o restored.mkv`.

The output can be played while it is written (`<name>.part`, renamed when done; in the app, **Watch** opens it in VLC,
except with kiyo-ltx on smaller GPUs, where it restores in passes and writes the video only in the last one; see [kiyo-ltx](docs/kiyo-ltx.md)). On an NVIDIA GPU, a video of 15
minutes or more is restored in parts, kept in a `<output>.kukkiri-job` folder until it is done: if the restore is
interrupted, run the same command again and it carries on from the last finished part. The folder needs up to about
twice the output's size on the output's disk. On those smaller GPUs kiyo-ltx needs temporary files: about 22 GB per hour of
video (`KUKKIRI_SPLIT=1`: about half, in parts, slower). Temporary files go to the system's temporary folder, usually on C: on Windows; set the environment variable `KUKKIRI_TEMP` to a folder on another drive to put them there.

| Option | |
|---|---|
| `--model` | `kiyo-v4` (default), `kiyo-ltx-v1.2`, `kiyo-ltx-v1.1`, `kiyo-ltx-v1` or `kiyo-v3`; or the folder of a [custom model](docs/weights.md#custom-models): a detector and / or a kiyo-ltx LoRA of your own (**+ Custom…** in the app's model list) |
| `--sensitivity high` / `low` | `high` also finds faint or small mosaics (and may touch things that are not mosaics), `low` makes fewer false finds |
| `--max-1080p` | restore sources above 1080p (4K) at 1080p: faster, smaller files |
| `--ltx-strength 0.7` | kiyo-ltx: how strongly its restoration training applies (default 1.0; 0.7 to 1.2 recommended). Lower invents less detail but restores less firmly |
| `--keep-fps` | kiyo-ltx: keep sources above 30 fps at their full rate (about twice as slow; by default 59.94 becomes 29.97) |
| `--full-frame` | kiyo-ltx: redraw the whole picture, for mosaics that are not found otherwise (see Limitations) |
| `--vr sbs` | side-by-side 180° VR video ([details](docs/vr.md)) |
| `--patch` | also write a small patch file; `kukkiri apply`, or the small kukkiri-apply program on Windows, rebuilds the restored video from it and the original, no GPU needed (alpha, [details](docs/patches.md)) |
| `--codec hevc` | HEVC output: about a third smaller at the same quality (`h264`, the default, plays everywhere) |
| `--quality smaller` / `higher` | Output size and quality: `same` (the default) is about the source's bitrate, `smaller` about 0.7x (a little softer), `higher` about 1.5x |
| `--gpu 1` | restore on another NVIDIA GPU (numbered as `nvidia-smi` lists them) |
| `--gpus 0,1` / `all` | split each video across several NVIDIA GPUs |
| `--restart` | start an interrupted restore over instead of resuming it |
| `--previews` | also write up to three watermarked before/after clips |
| `--skip-check` | restore even if the input looks uncensored |
| `kukkiri check` | test the GPU, driver, disk, model files and ffmpeg |

## Add mosaics

```
kukkiri add-mosaic input.mp4
```

Adds a block mosaic (blocks of about a 36th of the frame height, on a grid fixed to the frame) over the areas
that are normally censored, written next to the input as `<name>.kukkiri-mosaic.mp4` (or to `-o`). `--block` sets the
block size in pixels; `--sensitivity high` misses fewer. Subtitles are kept. It needs only the kiyo-v4 weights. It is best effort: a frame
the detector misses for longer than a few frames stays uncensored, so check the result before relying on it.

## Limitations

- Pixelated faces are recognised and left as they are; kukkiri never restores them.
- Content another tool has already "decensored" into smooth shapes cannot be recovered; the input check declines it.
- The restored detail is generated, not recovered.
- `--full-frame` is slow and needs a 16 GB GPU for 1080p, so leave it off for ordinary censored video. It also redraws
  faces and areas without a mosaic: do not use it to try to identify real people. A 5-second clip takes about 40
  seconds on a high-end GPU.

How kukkiri works: [docs/how-it-works.md](docs/how-it-works.md).

## Help

- **Restored areas look odd or misshapen (kiyo-ltx):** lower the kiyo-ltx strength, for example to 0.7 (Advanced in the
  app, `--ltx-strength 0.7` on the command line). Lower values invent less detail but restore less firmly.
- **Some mosaic is left, often faint or in dark scenes:** set the detection sensitivity to High (Advanced, or
  `--sensitivity high`).
- **The models do not download (no access to huggingface.co):** set a mirror, e.g. `HF_ENDPOINT=https://hf-mirror.com`
  (Windows: `setx HF_ENDPOINT https://hf-mirror.com`, then restart kukkiri), or download the model's folder from
  [Hugging Face](https://huggingface.co/treehog/kukkiri/tree/main) by hand into one folder and use it as the Weights
  folder (`--weights`).
- **Windows, "ran out of system memory" with kiyo-ltx:** close other programs and let Windows manage the page file
  size.

Questions and results: [Discussions](https://github.com/treehog2/kukkiri/discussions). Bugs:
[Issues](https://github.com/treehog2/kukkiri/issues); please include the log (the app's **Save log**, or the run's log
file). Every run keeps one in `%LOCALAPPDATA%\kukkiri\logs` (Windows) or `~/.cache/kukkiri/logs` (the last 30). It lists
your GPU, RAM and versions. kukkiri replaces your user folder, video names and their folders in it, but please read
the log before posting it and remove anything you would rather keep private.

## License

Copyright (c) 2026 kukkiri authors. The code is licensed under the GNU General Public License v3.0 only
(`LICENSE`); the vendored BasicVSR++ code keeps its Apache-2.0 license (`licenses/APACHE-2.0.txt`). Third-party
components and their licenses are listed in `NOTICE.md`. The model weights are released under the same license.
`LICENSE-EXCEPTION.md` grants an additional permission to combine kukkiri with NVIDIA's CUDA, TensorRT and Video
Codec SDK libraries. The kiyo-ltx weights are not GPL: they are a derivative of Lightricks' LTX-2.x, under the LTX-2.x
Community License ([details](docs/kiyo-ltx.md#licence)). The kukkiri name and logo are not covered by the license;
see `CONTRIBUTING.md`.

## Acknowledgements

- [Lada](https://github.com/ladaapp/lada), for showing what open mosaic restoration can do
- [BasicVSR++](https://arxiv.org/abs/2104.13371) (Chan et al., CVPR 2022), via OpenMMLab's
  [MMagic](https://github.com/open-mmlab/mmagic): the restoration network
- Roboflow's [RF-DETR](https://github.com/roboflow/rf-detr): the detector
- Lightricks' [LTX-2](https://github.com/Lightricks/LTX-2): the video diffusion model behind kiyo-ltx
- Special thanks to testers: secretsecret
