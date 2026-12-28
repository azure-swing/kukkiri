# Build kukkiri-apply (dist\kukkiri-apply, zipped into dist\apply): the small window that applies a patch file
# (kukkiri.apply_app), for people without kukkiri. A folder app from PyInstaller with ffmpeg + ffprobe beside it; no
# PyTorch, no GPU stack. Run from the repo root on Windows with a full Python 3.12 on the PATH (the embeddable one has
# no tkinter):
#   powershell -File packaging\windows\build-apply.ps1 -Version 0.19.5
param(
    [string]$Out = "dist",
    [string]$Version = "0.0.0"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Here = $PSScriptRoot
$Root = (Resolve-Path (Join-Path $Here "..\..")).Path
$App = Join-Path $Out "kukkiri-apply"
foreach ($d in $App, "$Out\apply", "$Out\apply-build") { if (Test-Path $d) { Remove-Item -Recurse -Force $d } }
New-Item -ItemType Directory -Force -Path "$Out\dl", "$Out\apply" | Out-Null

# 1. the build tools, in their own environment
& python -m venv "$Out\apply-build\venv"
if ($LASTEXITCODE) { throw "venv failed" }
$py = "$Out\apply-build\venv\Scripts\python.exe"
& $py -m pip install --no-cache-dir -c (Join-Path $Here "constraints-apply.txt") pyinstaller tkinterdnd2
if ($LASTEXITCODE) { throw "installing the build tools failed" }

# 2. the app: a folder, not a single self-extracting exe (those are flagged by antivirus far more often)
$ico = Join-Path $Here "kukkiri.ico"
$no = @("torch", "torchvision", "numpy", "cv2", "av", "PySide6") | ForEach-Object { "--exclude-module", $_ }
& $py -m PyInstaller --noconfirm --clean --onedir --windowed --name kukkiri-apply --icon $ico --add-data "$ico;." `
    --paths $Root @no --distpath $Out --workpath "$Out\apply-build\work" --specpath "$Out\apply-build" `
    (Join-Path $Here "kukkiri-apply.py")
if ($LASTEXITCODE) { throw "pyinstaller failed" }

# 3. ffmpeg + ffprobe (GPL build: libx264), the build build.ps1 pins; its download is used when it is there
if (-not (Test-Path "$Out\dl\ffmpeg")) {
    $FfmpegUrl = (Select-String -Path (Join-Path $Here "build.ps1") -Pattern '^\$FfmpegUrl = "(.+)"').Matches[0].Groups[1].Value
    Invoke-WebRequest $FfmpegUrl -OutFile "$Out\dl\ffmpeg.zip"
    Expand-Archive "$Out\dl\ffmpeg.zip" -DestinationPath "$Out\dl\ffmpeg"
}
$ff = Get-ChildItem "$Out\dl\ffmpeg" -Directory | Select-Object -First 1
New-Item -ItemType Directory -Force -Path "$App\ffmpeg" | Out-Null
Copy-Item "$($ff.FullName)\bin\ffmpeg.exe", "$($ff.FullName)\bin\ffprobe.exe" "$App\ffmpeg\"
Copy-Item "$($ff.FullName)\LICENSE.txt" "$App\ffmpeg\LICENSE.txt"

# 4. licenses, and a few words on how to use it
Copy-Item (Join-Path $Root "LICENSE"), (Join-Path $Root "LICENSE-EXCEPTION.md"), (Join-Path $Root "NOTICE.md") "$App\"
Copy-Item -Recurse (Join-Path $Root "licenses") "$App\licenses"
$pyLicense = Join-Path (& python -c "import sys; print(sys.base_prefix)") "LICENSE.txt"
if (Test-Path $pyLicense) { Copy-Item $pyLicense "$App\licenses\PYTHON.txt" }
Set-Content "$App\README.txt" @"
kukkiri-apply $Version

Rebuilds a restored video from the original video and a kukkiri patch file (.patch.mkv). No GPU needed.

Start kukkiri-apply.exe, pick the original video and the patch file (or drop both on the window), and press Apply.
The restored video is written next to the patch file.

The original must be the exact file the patch was made from. Keep this folder together: the program needs the
files beside it.

https://github.com/treehog2/kukkiri/blob/main/docs/patches.md
"@

$zip = "$Out\apply\kukkiri-apply-$Version-windows.zip"
Compress-Archive -Path $App -DestinationPath $zip -CompressionLevel Optimal
Write-Output ("kukkiri-apply: {0:N0} MB in {1} files, zip {2:N0} MB" -f ((Get-ChildItem $App -Recurse -File | Measure-Object Length -Sum).Sum / 1MB), (Get-ChildItem $App -Recurse -File).Count, ((Get-Item $zip).Length / 1MB))
