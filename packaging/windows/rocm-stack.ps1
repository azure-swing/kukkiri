# The AMD (ROCm) build's own step 2, swapped into build.ps1 by rocm_build.py (which also writes constraints-rocm.txt
# next to the generated script). Everything else in the AMD build is build.ps1's, so shared steps are edited once.
# 2. the GPU stack and kukkiri: PyTorch for ROCm from AMD's index (no TensorRT, PyNvVideoCodec or NVML: video goes
# through ffmpeg, kukkiri.video_io_sw), every package pinned by constraints-rocm.txt (the AMD runtime fingerprint).
# Device packages for RX 7900 (gfx1100), RX 7800 / 7700 (gfx1101), RX 7600 (gfx1102),
# RX 9070 / 9060 (gfx1200, gfx1201) and the Radeon graphics of Ryzen processors: 780M / 760M (gfx1103), 890M / 880M
# (gfx1150), 8060S / 8050S (gfx1151) and 860M / 840M and smaller (gfx1152, gfx1153). Not RX 6000 (gfx103x): AMD does
# not list it for PyTorch on Windows. Wheels are fetched with the regular Python on the PATH (same 3.12).
$wh = Join-Path $Out "wheels"
$idx = @("--index-url", "https://pypi.org/simple", "--extra-index-url", "https://stable.repo.amd.com/rocm/whl-next/")
$pins = @("torch[device-gfx1100,device-gfx1101,device-gfx1102,device-gfx1103,device-gfx1150,device-gfx1151,device-gfx1152,device-gfx1153,device-gfx1200,device-gfx1201]==2.14.0+rocm10.2.0",
          "torchvision[device-gfx1100,device-gfx1101,device-gfx1102,device-gfx1103,device-gfx1150,device-gfx1151,device-gfx1152,device-gfx1153,device-gfx1200,device-gfx1201]==0.29.0+rocm10.2.0", "numpy==2.3.5",
          "opencv-python-headless==5.0.0.93", "rfdetr==1.10.1", "safetensors==0.8.0", "PySide6-Essentials==6.11.2",
          # kiyo-ltx: what Lightricks' LTX packages import
          "transformers==5.17.0", "accelerate==1.15.0", "einops==0.8.2", "scipy==1.18.1", "colour-science==0.4.7",
          "av==18.1.0", "OpenImageIO==3.2.2.0", "pillow", "tqdm")
# torchaudio 2.11 declares torch==2.11 but imports fine on 2.14 (the LTX packages only import it)
$nodeps = @("dllist==2.0.0", "psutil==7.2.2", "torchaudio==2.11.0.3+rocm10.2.0",
            # Lightricks' LTX-2 packages at a fixed commit; their published pins are older than the versions above
            "ltx-core @ https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip#subdirectory=packages/ltx-core",
            "ltx-pipelines @ https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip#subdirectory=packages/ltx-pipelines")
$cons = @("-c", (Join-Path $PSScriptRoot "constraints-rocm.txt"))
& python -m pip wheel --wheel-dir $wh @idx @cons @pins
if ($LASTEXITCODE) { throw "fetching wheels failed" }
& python -m pip wheel --no-deps --wheel-dir $wh @idx @nodeps .
if ($LASTEXITCODE) { throw "fetching no-deps wheels failed" }
& $py @pip --no-index --find-links $wh @cons @pins
if ($LASTEXITCODE) { throw "dependency install failed" }
& $py @pip --no-index --find-links $wh --no-deps dllist psutil torchaudio ltx-core ltx-pipelines kukkiri
if ($LASTEXITCODE) { throw "kukkiri install failed" }
Remove-Item -Recurse -Force $wh
