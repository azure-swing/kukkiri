import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
ORIGINAL, PATCH, APPLIED = "golden.mp4", "golden.kukkiri-kiyo-v4.patch.mkv", "golden.kukkiri-kiyo-v4.mp4"
W, H, FRAMES = 64, 48, 10
COLOUR, LEFT_ALONE = (240, 200, 40), (3, 7)


def frames(ffmpeg: str, video: Path) -> list[bytes]:
    raw = subprocess.run([ffmpeg, "-loglevel", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-pix_fmt", "rgb24",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    size = W * H * 3
    return [raw[i:i + size] for i in range(0, len(raw), size)]


def _off(frame: bytes, rows: range, cols: range, other) -> float:
    at = [(y * W + x) * 3 + c for y in rows for x in cols for c in range(3)]
    return sum(abs(frame[k] - (other[k] if isinstance(other, bytes) else other[k % 3])) for k in at) / len(at)


def check(original: list[bytes], got: list[bytes]) -> None:
    assert len(original) == FRAMES and len(got) == FRAMES, (len(original), len(got))
    for i in range(FRAMES):
        box = range(20, 28), range(8 + 4 * i, 16 + 4 * i)
        assert _off(original[i], *box, COLOUR) > 80, i
        if i in LEFT_ALONE:
            assert _off(got[i], *box, original[i]) < 30, (i, "a frame without a box got one")
        else:
            assert _off(got[i], *box, COLOUR) < 40, (i, "the box is not on its frame")
        assert _off(got[i], range(36, H), range(W), original[i]) < 30, (i, "the picture around the box changed")


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve()
    ffmpeg = exe.parent / "ffmpeg" / "ffmpeg.exe"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        for name in (ORIGINAL, PATCH):
            shutil.copy(DATA / name, tmp / name)
        decoys = tmp / "decoys"
        decoys.mkdir()
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            (decoys / name).write_text("not a program")
        env = {**os.environ, "PATH": str(decoys) + os.pathsep + os.environ["PATH"]}
        r = subprocess.run([str(exe), "--no-window", str(tmp / PATCH), str(tmp / ORIGINAL)], cwd=decoys, env=env,
                           capture_output=True, text=True, errors="replace", timeout=300)
        assert r.returncode == 0 and (tmp / APPLIED).is_file(), (r.returncode, r.stdout, r.stderr)
        check(frames(str(ffmpeg), tmp / ORIGINAL), frames(str(ffmpeg), tmp / APPLIED))
        other = tmp / "other.mp4"
        subprocess.run([str(ffmpeg), "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate=25:duration=0.4",
                        "-pix_fmt", "yuv420p", str(other)], check=True)
        (tmp / APPLIED).unlink()
        r = subprocess.run([str(exe), "--no-window", str(other), str(tmp / PATCH)], capture_output=True, timeout=300)
        assert r.returncode == 1 and not (tmp / APPLIED).exists(), r.returncode
    print("kukkiri-apply smoke test ok")
