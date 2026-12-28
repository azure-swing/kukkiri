# kukkiri on Windows

The Windows installer contains everything kukkiri needs: Python, PyTorch, TensorRT and ffmpeg. You do not need to
install anything else apart from an up-to-date NVIDIA driver. For AMD GPUs there is a separate installer, see
[AMD GPUs](#amd-gpus-alpha).

## Requirements

- Windows 10 or 11, 64-bit
- An NVIDIA GTX 16-series / RTX 20-series or newer GPU with 6 GB of memory or more, and driver 580 or newer
  ([nvidia.com/drivers](https://www.nvidia.com/drivers)), or an AMD GPU ([alpha](#amd-gpus-alpha))
- About 6 GB of free disk space for kukkiri and kiyo-v4, or about 23 GB with kiyo-ltx, plus room for the restored videos
- For kiyo-ltx on a GPU with less than 32 GB of memory: 32 GB of RAM recommended (16 GB can work, slowly, with other programs closed)

## Install

Download [kukkiri-setup.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup.exe) (about 3 GB; it always holds the latest release) and run it. It installs for your user only, so it does not ask for administrator rights. If Windows SmartScreen
says it protected your PC, click **More info**, then **Run anyway**.

Accept the license (GPL-3.0) and click **Next**.

![The license page of the installer](media/windows/install-license.png)

kukkiri installs into `%LOCALAPPDATA%\Programs\kukkiri`. Keep that folder unless you have a reason to change it.

![The installer's folder page](media/windows/install-folder.png)

On the next page you can add a desktop shortcut. Then click **Install**. Unpacking takes a few minutes. When it
finishes, leave **Start kukkiri** ticked and click **Finish**.

![The last page of the installer](media/windows/install-finished.png)

Later, start kukkiri from the Start menu.

![kukkiri in the Start menu](media/windows/start-menu.png)

## The window

![kukkiri with an empty queue](media/windows/app-empty.png)

kukkiri works through a queue. You add videos, press **Start**, and they are restored one after another. Each
restored video is saved as a new file next to the original; the original is never changed.

The menu at the top right switches the language: English, 한국어, 简体中文 or 繁體中文. The bottom right shows how busy the
GPU, its memory, the CPU and the RAM are while kukkiri works.

## Add videos

Click **Add videos…** and pick one or more files, or drag them onto the window. **Add folder…** adds every video in
a folder and its subfolders; files kukkiri restored earlier are left out.

![Picking videos to add](media/windows/add-videos.png)

kukkiri reads MP4, MKV, MOV, AVI, WMV, TS, M2TS, MPG, M4V, WebM and FLV. Formats the GPU cannot decode directly are
converted to MP4 automatically before restoring.

Each video becomes a row in the queue.

![A queue of three videos](media/windows/queue.png)

To take a video out of the queue, select its row and click **Remove**.

## Restore only part of a video

To restore only a section of a video, for example to try kukkiri on a short scene first, click **✂** on its row
and fill in **Start** and **Duration**. Both take seconds, `mm:ss` or `hh:mm:ss`. Leave Duration empty to restore
from Start to the end; **Whole video** goes back to restoring all of it. The **Section** column shows what each row
will restore. A row can be changed until it starts.

![Restoring only part of a video](media/windows/section-dialog.png)

## Advanced

**Advanced…** shows more settings, which kukkiri remembers:

- **Model:** which kiyo model restores. The app starts on `kiyo-ltx-v1.2` (the clearest detail; about 17 GB, downloaded
  the first time it is used) on an NVIDIA GPU with 8 GB or more, and on `kiyo-v4` otherwise or when VR video is turned
  on. `kiyo-v4` is much faster and runs on any supported GPU; the earlier `kiyo-ltx-v1.1` and `kiyo-ltx-v1` and an
  older one (`kiyo-v3`) are still available.
- **Weights folder:** where the models are kept, by default the `models` folder inside the install folder. Pick
  another folder to keep them elsewhere: each model gets its own subfolder in it (shown under the field). A folder
  that already has model files in it, from an older version or downloaded by hand, is used as it is for every model.
  Clear the field (✕) to go back to the default.
- **Output folder:** where restored videos go. Empty means next to each original.
- **Detection sensitivity:** **High** also finds faint or small mosaics, but may touch things that are not mosaics;
  **Low** makes fewer false detections but may miss some. **Normal** suits most videos.
- **Limit to 1080p:** restores 4K and other large videos at 1080p, which is much faster and gives smaller files.
- **VR video:** for side-by-side 180° VR videos (experimental).
- **kiyo-ltx strength:** how strongly kiyo-ltx applies its restoration training. 1.0 (the default) is the model as
  published, and 0.7 to 1.2 is the recommended range; lower values invent less detail but restore
  less firmly.
- **Video format:** H.264 plays everywhere; HEVC is about a third smaller at the same quality.
- **Output quality:** Same as the source (the default) keeps files about the source's size; Smaller files are about 0.7x and a little softer; Higher is about 1.5x.
- **Restore even if a video looks uncensored:** skips the check described under Restore, for a video it skipped by
  mistake.
- **Keep videos over 30 fps at their full frame rate:** kiyo-ltx restores videos above 30 fps at about 30 fps by
  default (1 frame in 2 at 60 fps, 1 in 4 at 120), which cuts the work; this keeps the full rate, at about twice the
  time for 60 fps.


## Restore

Click **Start**.

The very first time with a model, kukkiri downloads it (about 17 GB for kiyo-ltx, 450 MB for kiyo-v4; it asks
first) and then prepares it for your GPU, during which the first video stays at **Starting** with no progress. This
happens once; later runs start much sooner. A dropped download continues where it stopped.

![The first run: preparing the GPU](media/windows/first-run.png)

Before restoring a video, kukkiri checks a few frames from across it. A video that is not censored, or one that
another tool has already "decensored" into smooth shapes, is skipped with the reason in its Status.

While a video is restoring, its row shows the progress and the time left.

![A video being restored](media/windows/restoring.png)

When the queue is done, every row says **Done** and the status bar says *Queue finished.* Double-click a finished
row to play the restored video.

![A finished queue](media/windows/finished.png)

## The restored files

Restored videos are named after the original plus `.kukkiri` and the model that restored them: `beach-day.mp4`
becomes `beach-day.kukkiri-kiyo-v4.mp4`. A section also carries its start and duration, so `party-night.mp4` restored
from 0:02 for 5 seconds becomes `party-night.kukkiri-kiyo-v4.0-02_5.mp4`.

![Originals and restored files side by side](media/windows/output-files.png)

The restored video keeps the original's resolution, frame rate, audio and subtitles. Pixelated faces are recognised as such and
always left as they are.

## Before/after previews

Tick **Before/after previews** (next to **Start**) to also get up to three 30-second side-by-side clips of each
video: the original on the left, the restored video on the right, from the moments with the most restoration. They
are saved next to the restored video as `<name>.kukkiri-kiyo-v4.preview-<start>.mp4`, carry a small kukkiri
watermark in the top right corner and have no sound, ready to share. The restored video itself never has a watermark.

## Stop, and files that fail

**Watch** plays the video being restored while it is restored: it opens in VLC and keeps playing as the restore goes
on (double-clicking the row does the same). The arrow next to it opens the video in another player (**Open with…**) or shows the file; without VLC installed, Watch asks which player to open it in. VLC keeps playing as the restore goes on; other players may stop at the end of what is written so far and need reopening. With kiyo-ltx on a
smaller GPU, the video is restored in three passes and only written in the last one, so Watch turns on later there (which
GPUs: [kiyo-ltx](kiyo-ltx.md)).

**Stop** ends the video being restored and pauses the queue; its row says **Stopped** and the rest of the queue stays
**Waiting**. Click **Start** to continue: a video of 15 minutes or more (45 with kiyo-ltx on those smaller GPUs) carries on from the parts it has finished
(kept in a `.kukkiri-job` folder next to its output), a shorter one starts again. **Remove** on a stopped row deletes
those parts.

If a file cannot be read, for example because it is damaged or not really a video, its row says **Failed** and the
**Log** below the queue explains why. The queue carries on with the next video.

![A file that failed, with the reason in the log](media/windows/failed-file.png)

## Command line

The installer also includes the command-line version, `kukkiri.cmd`, in the install folder. Open a Command Prompt
and run, for example:

```
"%LOCALAPPDATA%\Programs\kukkiri\kukkiri.cmd" restore "C:\Videos\beach-day.mp4"
```

It uses the same models as the app, so nothing is downloaded or prepared twice. `restore --help` lists every option;
the [README](../README.md#usage) explains them.

![The command-line options](media/windows/command-line-help.png)

## Portable mode

To run kukkiri from an external drive, or on a PC where it should leave nothing behind, install it into a folder on that
drive and create an empty folder named `data` inside the install folder (next to `kukkiri.ico`). From then on kukkiri
keeps everything it writes in that folder: settings, logs, temporary files and its GPU caches. The models are in the
install folder already. Move or copy the whole install folder to use it elsewhere.

- Use a folder name in English letters (for example `E:\kukkiri`): kiyo-ltx runs slower from a folder with other
  characters in its path.
- A video of 15 minutes or more keeps its finished parts in a `.kukkiri-job` folder next to its output until it is done.
- When an update is installed, kukkiri writes a few lines to its update log in the PC's user folder, and an update that
  needs the full installer adds kukkiri to that PC's list of installed programs.
- The PC it runs on needs an NVIDIA driver of version 580 or newer. Windows itself may still record that a program was
  run, like it does for any program.

## Update

When a new version is out, kukkiri offers it when you open it. Most updates are quick (a few MB) and keep your settings
and models. Some updates need the full installer (about 3 GB):
kukkiri then downloads and runs it for you.

## Go back to an older version

Each release from 0.14.3 on has, on [GitHub](https://github.com/treehog2/kukkiri/releases), a small installer of its code alone,
`kukkiri-update-<version>.exe` (a few MB). Close kukkiri and run it: your settings and models are kept. It only works
over a version built on the same runtime (0.14.x and later releases that say so); otherwise it tells you so, and the
full installer of that version is on [Hugging Face](https://huggingface.co/treehog/kukkiri/tree/main/windows) (the
five newest versions, and the newest of every minor version from 0.13 on). When kukkiri offers the newer version again, click **Skip this version**.

## AMD GPUs (alpha)

kukkiri runs on AMD Radeon RX 7900, RX 7800 / 7700 and RX 9070 / 9060 GPUs, and on the Radeon 8060S / 8050S of Ryzen AI
Max processors, with its own installer,
[kukkiri-setup-amd.exe](https://huggingface.co/treehog/kukkiri/resolve/main/windows/kukkiri-setup-amd.exe) (about 3 GB). It installs as **kukkiri (AMD)**, next to the NVIDIA version if you
have both, and updates itself from the AMD downloads. It needs Windows 11 and AMD Adrenalin driver 26.11.2 or newer
(Windows 10 is untested); nothing else needs installing.

The RX 7600 and the Radeon graphics of other recent Ryzen processors (890M / 880M, 860M / 840M, 780M / 760M) are
included but untested. Built-in graphics are much slower than a graphics card: use kiyo-v4 there. RX 6000 GPUs are not supported.

Compared with an NVIDIA GPU:

- Restoring is slower: video is decoded and encoded on the CPU, and TensorRT is NVIDIA-only.
- Long videos are restored in one go: an interrupted restore starts over, and **All GPUs** is not available.
- With an AMD CPU's integrated graphics as well, kukkiri picks the graphics card itself. To choose another GPU, start
  kukkiri from a Command Prompt after `set HIP_VISIBLE_DEVICES=1` (the GPU's number).
- kiyo-ltx on a 16 GB card works with 32 GB of RAM and the page file left to Windows (system managed).

Please report how an untested GPU runs, with the log, on
[GitHub](https://github.com/treehog2/kukkiri/issues).

## Uninstall

Open **Settings → Apps**, find **kukkiri** (or **kukkiri (AMD)**) and click **Uninstall**. This removes the program and the folder it is in,
including the downloaded models (`models` in that folder); your restored videos are not touched. To keep the models
for a reinstall, copy that `models` folder somewhere first and put it back into the new install's folder (or point
**Advanced → Weights folder** at it).

## Problems

**System check** (top right) tests this computer: the graphics card and its driver, GPU memory, free disk space,
the model files, ffmpeg and whether the one-time GPU preparation is done. Each line says what to do if something is
wrong.

- **"no NVIDIA GPU found" or "driver … which kukkiri cannot use":** update the NVIDIA driver to 580 or newer from
  [nvidia.com/drivers](https://www.nvidia.com/drivers) and restart.
- **"(GPU) is not supported":** kukkiri needs a GTX 16-series / RTX 20-series or newer card.
- **The first video sits at Starting for a long time:** that is the one-time GPU preparation described above.
- **Restored areas look odd or misshapen (kiyo-ltx):** lower **kiyo-ltx strength** (in Advanced), for example to 0.7,
  and restore that video again. Lower values invent less detail but restore less firmly.
- **Some mosaic is left, often faint or in dark scenes:** set **Detection sensitivity** (in Advanced) to **High** and
  restore that video again.
- **The models do not download (no access to huggingface.co):** set a mirror before starting kukkiri, for example
  `setx HF_ENDPOINT https://hf-mirror.com` in a Command Prompt, then restart kukkiri. Or download the model's folder
  from [Hugging Face](https://huggingface.co/treehog/kukkiri/tree/main) by hand into one folder and pick it as
  **Weights folder** in Advanced. `kiyo-ltx-v1.2` needs the files of `ltx-v1.2/`, `ltx-v1/` and
  `shared/ltx-2.5-22b-distilled/`.
- **"ran out of system memory" with kiyo-ltx:** close other programs and let Windows manage the page file size
  (System Properties → Advanced → Performance Settings → Advanced → Virtual memory).
- **GPU memory:** kukkiri sets `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.7` so PyTorch hands unused GPU
  memory back on long runs. To turn it off, run `setx PYTORCH_CUDA_ALLOC_CONF backend:native` in a Command Prompt and
  restart kukkiri (`setx PYTORCH_CUDA_ALLOC_CONF ""` undoes it).
- Anything else: click **Save log** (above the Log panel) and include the log when you
  [report an issue](https://github.com/treehog2/kukkiri/issues).
  Every run also keeps a log file in `%LOCALAPPDATA%\kukkiri\logs`. kukkiri replaces your user folder, video names and
  their folders in it, but please read it first and remove anything you would rather keep private.
