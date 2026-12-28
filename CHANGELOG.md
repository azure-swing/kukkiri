# Changelog

## 0.19.8

### Improvements

- kiyo-ltx on Apple Silicon keeps its 8-bit weights: it now needs a Mac with 36 GB of memory instead of 64, at the same speed (thanks to @Shuichi346 for the idea, [#76](https://github.com/treehog2/kukkiri/issues/76))
- GPU time can also be set to 90% in the app (Advanced): on some AMD GPUs it keeps long kiyo-ltx restores from resetting the graphics driver ([#103](https://github.com/treehog2/kukkiri/issues/103))

### Fixes

- A video whose tags are not in UTF-8 (a title in Shift-JIS, for example) no longer fails at the end of the restore with "mux failed" (thanks to @green3031 for the analysis, [#100](https://github.com/treehog2/kukkiri/issues/100))

## 0.19.7

### New

- kiyo-ltx on Apple Silicon Macs with 64 GB of memory or more, experimental and slow (about 1 frame a second), command line only. [How to set it up](https://github.com/treehog2/kukkiri#mac-apple-silicon-experimental)

### Fixes

- Patch files are labelled alpha again: their format may still change while they settle
- Patch files of videos below 720p keep more of the restored detail (about 1.8x the size, still small). `KUKKIRI_PATCH_QUALITY` sets the quality by hand ([details](https://github.com/treehog2/kukkiri/blob/main/docs/patches.md))
- Videos rebuilt from a patch file no longer have a thin dark outline around the restored areas. New patches are made without it, and applying an older patch removes it (kukkiri-apply 0.19.7 or `kukkiri apply`)
- Shut down when done now works while the PC is locked, the usual case overnight (thanks to @278678351-ctrl for finding the cause, [#85](https://github.com/treehog2/kukkiri/issues/85))
- A test build of a version (for testers) is offered that version once it is released, instead of no updates at all
- Videos whose audio repeats a frame no longer stop the restore with "mux failed" (thanks to @royemilan for the analysis, [#92](https://github.com/treehog2/kukkiri/issues/92))
- Applying a patch keeps the original video's colour information, so videos in less common colour formats play with the right colours

## 0.19.6

Also new if you are updating from 0.19.4 or older ([0.19.5](https://github.com/treehog2/kukkiri/releases/tag/v0.19.5)): custom models, kukkiri-apply for patch files, kiyo-ltx on 6 GB cards, a faster kiyo-ltx start, and temporary files on another drive.

### Improvements

- The update offer shows what is new in every version since yours, not only the latest

### Fixes

- Patch files made on NVIDIA GPUs now match the restored video's colours exactly in the restored areas (they were about 1% off)

## 0.19.5

### New

- Custom models: in the app, **+ Custom…** at the end of the model list adds a folder with a detector and / or a kiyo-ltx LoRA of your own, to share and use like any model. On the command line, `--model <folder>`. [What the folder holds](https://github.com/treehog2/kukkiri/blob/main/docs/weights.md#custom-models)
- kiyo-ltx on RTX 50 GPUs can run with 4-bit weights: a little faster, with less GPU memory, and slightly less exact. Off by default. It needs the comfy-kitchen package, which is not in the Windows installer. [How to turn it on](https://github.com/treehog2/kukkiri/blob/main/docs/linux.md) (thanks to @sh202603 for the idea, [#77](https://github.com/treehog2/kukkiri/discussions/77))
- kiyo-ltx now also runs on 6 GB NVIDIA cards from the RTX 30 series on, slowly, for videos up to 1080p ([#67](https://github.com/treehog2/kukkiri/issues/67))
- kukkiri-apply: a small Windows program that applies patch files, for people without kukkiri. No install, no GPU. Download `kukkiri-apply-0.19.5-windows.zip` below, unzip, start it. [Details](https://github.com/treehog2/kukkiri/blob/main/docs/patches.md)
- Patch files are no longer alpha: every later version applies the patches made by earlier ones

### Improvements

- `--full-frame` works at 1080p on 16 GB GPUs, and needs less GPU memory on every card (thanks to @sh202603 for the analysis, [#87](https://github.com/treehog2/kukkiri/issues/87))
- The log says how kiyo-ltx runs on your GPU
- kiyo-ltx starts faster and no longer pauses partway through a video to recompile for a shorter scene (thanks to @361586 for the idea, [#91](https://github.com/treehog2/kukkiri/pull/91))
- Temporary files can go to another drive: set the environment variable `KUKKIRI_TEMP` to a folder there ([#89](https://github.com/treehog2/kukkiri/issues/89))

### Fixes

- A long video restored in parts goes on from its finished parts after kukkiri is updated, instead of starting over
- Sleep or shut down when done: the saved log shows what happened after the last video, and the app says why if Windows refuses ([#85](https://github.com/treehog2/kukkiri/issues/85))

## 0.19.4

### New

- The app keeps its list of videos when it is closed: the next time it opens, the list is back with what is finished, stopped or failed, and Start goes on with the rest. The arrow on **Remove** has **Remove finished videos**

### Fixes

- The Advanced settings scroll when the window is too short for them, as on small or high-DPI screens, instead of being cut off, and the mouse wheel no longer changes a setting by accident ([#84](https://github.com/treehog2/kukkiri/pull/84), thanks to @shouchidazhugan-crypto)
- kiyo-ltx needs far less GPU memory on AMD GPUs without a memory-efficient attention in PyTorch ([#72](https://github.com/treehog2/kukkiri/issues/72))
- When the finished file comes out without its video track, the restored video is kept and the error says where ([#71](https://github.com/treehog2/kukkiri/issues/71))
- When a long video restored in parts stops because its output cannot be written, the error says why, and that starting it again goes on from the finished parts ([#78](https://github.com/treehog2/kukkiri/issues/78))

## 0.19.3

### Fixes

- kiyo-ltx on smaller GPUs restores long videos in one go again, as fast as 0.19.1. To use less disk space instead (slower), set the environment variable `KUKKIRI_SPLIT` to `1` ([#69](https://github.com/treehog2/kukkiri/issues/69))

## 0.19.2

### New

- Portable mode on Windows: with a folder named `data` in the install folder, kukkiri keeps its settings, logs and temporary files there, so it can run from an external drive. [How to set it up](https://github.com/treehog2/kukkiri/blob/main/docs/windows.md#portable-mode) ([#57](https://github.com/treehog2/kukkiri/issues/57))
- AMD: the Radeon 8060S / 8050S of Ryzen AI Max processors, and, untested, the RX 7600 and the graphics of other recent Ryzen processors (890M / 880M, 860M / 840M, 780M / 760M) ([#54](https://github.com/treehog2/kukkiri/issues/54)). AMD users download the full installer once for this update

### Improvements

- kiyo-ltx runs in one pass on 12 GB GPUs up to 1080p and on 16 GB GPUs above it: 12 to 32 % faster, and Watch works during the restore. If other programs leave too little GPU memory, it carries on in three passes by itself ([#59](https://github.com/treehog2/kukkiri/issues/59))
- kiyo-ltx in passes (on smaller GPUs) restores videos of 45 minutes or more in 30-minute parts: temporary files take about 11 GB for most videos instead of 22 GB per hour of video, and an interrupted restore resumes. NVIDIA only ([#66](https://github.com/treehog2/kukkiri/issues/66))

### Fixes

- kiyo-v4 no longer runs out of GPU memory on GPUs with 12 to 16 GB, and is faster there ([#59](https://github.com/treehog2/kukkiri/issues/59))
- Temporary files left behind by a stopped or crashed restore are deleted when the next restore starts ([#55](https://github.com/treehog2/kukkiri/issues/55))
- The harmless `[Torch-TensorRT] - WARNING The logger passed into createInferRuntime` message is gone ([#61](https://github.com/treehog2/kukkiri/issues/61))

## 0.19.1

### Fixes

- kiyo-ltx no longer runs out of GPU memory on videos above 1080p on GPUs with 12 to 20 GB ([#58](https://github.com/treehog2/kukkiri/issues/58))

## 0.19.0

### New

- New model kiyo-ltx-v1.2: more stable restorations. With kiyo-ltx-v1.1 already downloaded, it is a download of about 1.3 GB.
- New detector (detector v2): incremental improvement on finding more mosaics; used by every model, a one-time download of about 206 MB. `--detector v1` keeps the previous one
- Restored videos record in their `comment` tag which kukkiri version, model and settings made them
- `--live` now works with videos of 15 minutes or more restored in parts, and with `--gpus`: an interrupted restore resumes, and its live stream with it

### Fixes

- kiyo-ltx on GPUs with 12 to 20 GB keeps part of the model on the card instead of copying all of it for every clip: faster, most of all where copies to the GPU are slow

## 0.18.1

### New

- `kukkiri apply --info <patch>` shows what a patch was made with and the original it fits, without applying it
- Watch in the app has a menu: **Open with…** any player, and **Show in folder**

### Fixes

- kiyo-ltx on Windows PCs with 32 GB of RAM or less no longer runs out of memory on long videos ([#44](https://github.com/treehog2/kukkiri/issues/44), thanks to @zwk1556538514-sketch for the analysis and fix)
- Watch with VLC on Windows no longer stops early or shows a smeared picture
- Videos whose file gives a broken frame rate stay in sync with their sound ([#42](https://github.com/treehog2/kukkiri/issues/42))

## 0.18.0

### New

- `kukkiri estimate <file>` says how long a restore will take, learnt from past restores on your computer (rough until one has run)
- `--live <folder>` writes a live stream of the restore (HLS) while it runs, to watch it in a browser or VLC
- Patch files (alpha): `--patch` also writes a small file holding only what the restore changed; `kukkiri apply` rebuilds the restored video from the original and the patch, on any computer, no GPU needed. In the app: **Also write a patch file** under Advanced

### Fixes

- The time left now covers the whole restore when kiyo-ltx runs in passes on smaller GPUs, not just the current pass
- Videos cut without re-encoding no longer play out of sync with their sound
- `--start` no longer re-encodes the rest of the video first: an mp4 section is cut in seconds, from the keyframe just before the start; other formats show the cut's progress ([#43](https://github.com/treehog2/kukkiri/issues/43))
- Videos whose frame rate varies a lot (e.g. a busy intro, then few frames per second) stay in sync with their sound ([#42](https://github.com/treehog2/kukkiri/issues/42))

## 0.17.1

### Fixes

- A weights folder you pick now holds every model, each in its own subfolder, so switching models just works. A folder that already has models in it keeps working as before, nothing is downloaded again. Clear the field (✕) to go back to the automatic folder ([#41](https://github.com/treehog2/kukkiri/issues/41))
- The system check no longer says GPU preparation is not done after a restore ([#39](https://github.com/treehog2/kukkiri/issues/39))
- Videos with an uneven frame rate stay in sync with their sound ([#42](https://github.com/treehog2/kukkiri/issues/42))

## 0.17.0

### New

- New model kiyo-ltx-v1.1: invents fewer artifacts (e.g. hands) on ambiguous mosaics
- kiyo-ltx updates now download as small add-ons to a shared base model, so they are much quicker; this first one needs a one-time download of about 17 GB
- Embedded subtitles are kept in restored and add-mosaic videos: text subtitles go into the mp4, with their languages; name the output `.mkv` (`-o`) to keep every track as it is, image subtitles and fonts included. A section is written without subtitles ([#26](https://github.com/treehog2/kukkiri/pull/26), [#35](https://github.com/treehog2/kukkiri/pull/35), thanks to @hanulis and @MisterMcDuck for the idea)

### Fixes

- Videos whose pixels are almost but not exactly square no longer come out squashed ([#38](https://github.com/treehog2/kukkiri/issues/38))
- The time left is never shown as negative, and long restores split into parts count their progress correctly ([#37](https://github.com/treehog2/kukkiri/issues/37))
- Larger text and a clearer progress bar in the app ([#32](https://github.com/treehog2/kukkiri/issues/32))
- A video a frame or two short of its stated length is restored normally instead of being redone ([#34](https://github.com/treehog2/kukkiri/issues/34))
- Restoring several videos in one go no longer runs out of GPU memory on 24 GB cards
- kiyo-v4 no longer runs out of GPU memory on 8 GB cards ([#20](https://github.com/treehog2/kukkiri/issues/20))
- AMD: with a CPU's integrated graphics listed first, kukkiri now uses the graphics card instead; `HIP_VISIBLE_DEVICES` still chooses another GPU

## 0.16.2

### Fixes

- Videos with a wrong frame rate in the file no longer come out too long and out of sync
- Logs list all restore options
- The add-mosaic command works again
- kiyo-ltx's memory-mapped test option no longer turns restored areas black on Windows
- If kiyo-ltx produces invalid values (NaN), the restore stops with an error instead of writing black areas

## 0.16.1

### Fixes

- Faster restores: up to about 35% less time with kiyo-v4 and kiyo-ltx, most on 1080p and larger videos
- kiyo-ltx starts faster on GPUs with 32 GB or more: its model loads in seconds on Linux and in about half the time on Windows with NVIDIA
- Clearer logs: face mosaics left unrestored on purpose are listed with their times

## 0.16.0

### New

- AMD GPUs (alpha): Radeon RX 7900 / 7800 / 7700 and RX 9070 / 9060 on Windows 11 ([kukkiri-setup-amd.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup-amd.exe)) and Linux. Slower than NVIDIA
- Settings profiles: save the restore settings under a name and switch between them (Advanced)
- When the queue finishes, the PC can sleep or shut down (the button next to Watch)

### Fixes

- A clip that runs out of GPU memory in kiyo-ltx is tried once more before the restore fails
- Restores work with FFmpeg 9 (they failed at once with "Unrecognized option 'vsync'"); FFmpeg 4.4 keeps working
- Less GPU memory for 4K VR and other video above 1080p, which ran out of memory on 16 GB cards

## 0.15.8

### Fixes

- kiyo-ltx on Windows runs at full speed when kukkiri or its models folder is in a folder with non-English characters (it ran uncompiled, slower)

## 0.15.7

### Fixes

- A mosaic that suddenly grows, jumps or is cut by the edge of the picture no longer flashes unrestored for a frame

### Changes

- kiyo-ltx minimum area size (Advanced, or `--ltx-min-size`): areas smaller than this share of the picture height are restored by kiyo, larger ones by kiyo-ltx. Lower it if small areas look smeared or change shape between frames
- The kiyo-ltx strength setting has an (i) that explains when to change it

## 0.15.6

### Changes

- The update prompt has a Quick update button when an update is a quick one (a few MB, settings and models kept) and no longer shows the installer download

### Fixes

- Restores on Windows work when kukkiri or its models folder is in a folder with non-English characters
- On NVIDIA systems without the driver's video decoder and encoder libraries (some Docker setups and rented GPUs), restores read and write video with ffmpeg instead of failing, and say so in the log (kiyo-ltx running in passes and `--gpus` still need them). On GPUs without a video encoder (A100, H100) the video is encoded with ffmpeg

## 0.15.5

### Fixes

- kiyo-ltx on smaller GPUs uses less GPU memory in its last pass, so it is much less likely to run out there, and an out-of-memory error is now logged before the cleanup

## 0.15.4

### New

- The app shows how long each finished video took, in its Time left column
- Model downloads, announcements and the app's full-installer updates use a Hugging Face mirror when `HF_ENDPOINT` is set (for example `https://hf-mirror.com`), for networks that cannot reach huggingface.co
- Model files downloaded by hand from Hugging Face are recognised under their published names: put them in one folder and pick it as the Weights folder (Advanced). They are checked and moved into place at the first restore, and a missing file is named
- kiyo-ltx uses comfy-kitchen's int8 attention and fp16 convolution kernels when the comfy-kitchen package is installed (optional; faster on some GPUs, output not bit-identical). Without it nothing changes (thanks to @sh202603)

### Fixes

- Only missing model files are downloaded: files already in the Weights folder are never replaced (they may be your own weights), and nothing is downloaded into a folder with your own trained detector. `kukkiri download-weights` still replaces files that differ from the release

## 0.15.3

### Fixes

- GPU memory limit errors are reported as the limit, not as system memory, and the details always go into the log
- kiyo-ltx frees locked memory between passes

## 0.15.2

### New

- The app shows each video's progress as a percentage on its bar (with one decimal, so it visibly moves on long restores)
- The app can show short announcements from the kukkiri team (once each), and asks again at every start to update a version that has a known problem

### Fixes

- kiyo-ltx uses less GPU memory in its VAE: about 0.5 GB less in one pass and 1 GB less in the staged pass on 16 GB cards (thanks to @sh202603)

## 0.15.1

This update comes as the full installer once (about 3 GB); quick in-app updates work again after it.

### Fixes

- Windows: in-app updates downloaded and prepared the new version but never applied it at the next start; they now apply
- Windows: every update step is written to `kukkiri-update.log` in the log folder, including at start-up; an update left waiting is offered again with Restart now
- 8K VR on a GPU without enough memory stops right away and says how much it needs (it ran out of memory a few minutes in)

## 0.15.0

### New

- kiyo-ltx strength (`--ltx-strength`, and in the app under Advanced): how strongly kiyo-ltx applies its restoration training (default 1.0; 0.7 to 1.2 recommended). Lower values invent less detail but restore less firmly; any value other than 1.0 downloads a 1.3 GB file once, and restoring is just as fast

### Fixes

- `-o` with a folder (an existing one, or a path ending in `/`) for a single input video writes the usual file name inside it (it took the folder as the file name, and the final step failed)

## 0.14.3

### Faster

- kiyo-ltx on 32 GB GPUs is about 40% faster: the whole model now stays on the GPU (these cards report a bit under 32 GB and ran in low-VRAM mode)
- kiyo-ltx on GPUs under 32 GB is about 14% faster: the model blocks streamed from RAM are copied one block ahead, while the block before runs (thanks to @sh202603)

### New

- `--bitrate MBPS` sets the output's average bitrate directly (command line; replaces `--quality`)
- Windows: each release from now on also has a small installer of its code alone (`kukkiri-update-<version>.exe` on GitHub), to go back to it later in seconds; see the Windows guide
- In-app updates write each step (offered, downloaded, checked, handed over, or why it failed) to `kukkiri-update.log` in the log folder
- Hugging Face keeps the newest full installer of every minor version from 0.13 on, besides the five newest

### Fixes

- 8K VR (and any output wider or taller than 4096) is encoded as HEVC: H.264 stops at 4096 a side, and such videos failed right after the start
- Windows guide: uninstalling also removes the downloaded models (the guide said they were kept); how to keep them for a reinstall

## 0.14.2

### Fixes

- The update check runs at every start (it ran once a day, so a version released after the day's first start was only offered the next day); Later puts an update off for the rest of the day
- Output quality "Same as the source" now comes out about the source's size (it averaged a bit under, which could show slight banding in smooth gradients)
- Long 4K and VR restores hand unused GPU memory back after busy scenes when the card is nearly full (e.g. about 2 GB less at the peak on a 24 GB card), so they are less likely to run out of memory late in the video

## 0.14.1

### New

- Move videos up and down the queue (▲ ▼ next to Remove): the queue restores from the top
- Output quality in Advanced (`--quality` on the command line): same as the source (default), smaller files, or higher

### Fixes

- Windows: PyTorch hands unused GPU memory back on long runs, as on Linux (about 9 % faster for kiyo-v4 at 4K in our test)
- Restored videos come out about the size of the source (they were 1.5x larger, and up to 2x on low-bitrate videos such as 540p)

## 0.14.0

### New

- In-app updates on Windows (alpha): kukkiri tells you when a new version is out and shows its notes; most updates download a few MB instead of the full installer, and a version that does not start is rolled back automatically. This release still needs the full installer once; quick updates start with the next one
- Earlier Windows installers stay available on Hugging Face (the last five versions)
- Resource use in Advanced (alpha): cap kukkiri's GPU memory, RAM and GPU time (`--gpu-memory`, `--ram`, `--gpu-time` on the command line)
- Pause button: freeze a restore and resume it later

### Fixes

- After running out of GPU memory, kukkiri now stops instead of staying open with the GPU memory still in use
- Restores of long videos (15 minutes or more, or several GPUs) no longer keep up to a few GB of GPU memory in the background ([#10](https://github.com/treehog2/kukkiri/issues/10), thanks to @sh202603 for the report and the fix)
- 4K on 8 GB GPUs no longer runs out of GPU memory
- kiyo-ltx above 1080p on 16 GB GPUs runs in passes instead of running out of GPU memory ([#9](https://github.com/treehog2/kukkiri/issues/9), thanks to @sh202603 for the measurements)
- kiyo-v4 on 6 GB GPUs; videos above 1080p are restored at 1080p on GPUs under 8 GB

## 0.13.0

Much less morphing: fixes for mosaics that sit close together, merge or split, and for kiyo-ltx's chunk seams.

### Fixes

- No more morphing on still shots where two mosaics sit close together: a weak box spanning both no longer splits the restoration in two
- When two mosaics merge into one, or one separates into two, the restoration fades across over 12 frames where the two areas overlap, instead of switching in one frame
- A mosaic the detector half-misses for a single frame no longer flashes back for that frame
- kiyo-ltx: no more details drawn twice where its 3-second chunks overlap (an eye or a nail changing mid-blend); each chunk continues from the previous one

## 0.12.3

### Fixes

- Less GPU memory at the start of each batch: 4K and VR videos stalled or ran out of GPU memory partway on 24 GB cards
- On Linux (not WSL), PyTorch hands unused GPU memory back on long runs ([GPU memory](https://github.com/treehog2/kukkiri/blob/main/docs/linux.md#gpu-memory))

## 0.12.2

### Fixes

- kiyo-ltx: no faint bright rim or soft band around the restored areas ([#8](https://github.com/treehog2/kukkiri/issues/8), thanks to @sh202603 for the measurements and the fix)
- kiyo-ltx on 8-12 GB GPUs uses about 2 GB less GPU memory near the end of a restore, which ran out on some cards ([#7](https://github.com/treehog2/kukkiri/issues/7))

## 0.12.1

### Fixes

- Black restored areas on GTX 16-series and Quadro T-series GPUs (T400 to T2000): kiyo now runs in full precision on them (slower)
- kiyo-v4 on 6 GB GPUs no longer runs out of GPU memory

## 0.12.0

### Fixes

- New detector for restoration: finds more faint or partial mosaics
- The time left is closer to the real time on long videos and in kiyo-ltx's passes on smaller GPUs
- Less GPU memory in the detection step, which filled 8 GB cards

### Improvements

- Log files: the RAM line works on Windows, no folder paths in the settings, no repeated progress lines, and no warning about the detector "not optimized for inference"
- The Windows guide and the download sizes are up to date

## 0.11.0

### Fixes

- kiyo-ltx on 8-15 GB GPUs no longer runs out of memory on long videos ([#3](https://github.com/treehog2/kukkiri/issues/3), thanks to @sh202603 for finding the cause)
- Long videos no longer slow down or stall on 16 GB GPUs: kiyo-ltx uses less GPU memory, and memory no longer builds up from one part to the next
- Model downloads continue where they stopped after a dropped connection, instead of starting over ([#5](https://github.com/treehog2/kukkiri/issues/5))
- kiyo-ltx on GPUs under 15 GB uses much less temporary disk space, and checks there is enough before starting

### Improvements

- Every run saves a log file in `%LOCALAPPDATA%\kukkiri\logs` (Windows) or `~/.cache/kukkiri/logs`. It lists your GPU, RAM and versions, and hides your folder and video names. Please attach it when reporting a problem
- Error messages say what to try next
- The time left is estimated from the first restored frames, and "preparing" is shown until then
