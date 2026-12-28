import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kukkiri import apply_app, mux, patch
from kukkiri.video_io import _ffmpeg_version, probe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "windows"))
import smoke_apply as golden

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
no_av = pytest.mark.skipif((0, 0) < _ffmpeg_version("ffmpeg") < (5, 0), reason="needs ffmpeg 5")


def _golden(tmp_path) -> tuple[Path, Path]:
    for name in (golden.ORIGINAL, golden.PATCH):
        shutil.copy(golden.DATA / name, tmp_path / name)
    return tmp_path / golden.ORIGINAL, tmp_path / golden.PATCH


def _check(original: Path, out: Path) -> None:
    golden.check(golden.frames("ffmpeg", original), golden.frames("ffmpeg", out))


@pytest.mark.parametrize("av", [True, pytest.param(False, marks=no_av)])
def test_the_first_patch_of_format_1_still_applies(tmp_path, monkeypatch, av):
    monkeypatch.setattr(mux, "_has_av", lambda: av)
    original, file = _golden(tmp_path)
    meta, n = patch.read_patch(file)
    assert (meta["version"], meta["kukkiri"], n) == (1, "0.19.4", golden.FRAMES)
    assert patch.apply(original, file, tmp_path / "out.mp4") == golden.FRAMES
    _check(original, tmp_path / "out.mp4")
    out = probe(tmp_path / "out.mp4")
    assert out["nb_frames"] == golden.FRAMES and out["fps"] == 25.0
    streams = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                                       str(tmp_path / "out.mp4")], text=True).split()
    assert streams == ["h264", "aac"] and not list(tmp_path.glob("*.part"))


BLOCKED = '''
import sys

class Blocked:
    names = {"torch", "torchvision", "numpy", "cv2", "av", "PySide6", "PyNvVideoCodec", "tensorrt"}

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.names:
            raise ImportError(name + " is not in the patch app")

sys.meta_path.insert(0, Blocked())
from kukkiri import apply_app

code = apply_app.main(["--no-window", *sys.argv[1:]])
assert not Blocked.names & {m.split(".")[0] for m in sys.modules}, sorted(sys.modules)
sys.exit(code)
'''


@no_av
def test_the_app_applies_a_patch_without_the_heavy_packages(tmp_path):
    original, file = _golden(tmp_path)
    r = subprocess.run([sys.executable, "-c", BLOCKED, str(file), str(original)], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0 and "done:" in r.stderr, r.stderr
    _check(original, tmp_path / golden.APPLIED)


def test_the_patch_is_told_by_its_tag_not_by_order_or_name(tmp_path):
    original, file = _golden(tmp_path)
    assert apply_app.roles([original, file]) == apply_app.roles([str(file), str(original)]) == (original, file)
    a, b = shutil.copy(file, tmp_path / "video.mkv"), shutil.copy(original, tmp_path / "b.patch.mkv")
    assert apply_app.roles([a, b]) == (Path(b), Path(a))
    assert apply_app.patch_tag(file)["model"] == "kiyo-v4" and apply_app.patch_tag(original) is None
    (tmp_path / "notes.txt").write_text("no video")
    assert apply_app.patch_tag(tmp_path / "notes.txt") is None and apply_app.patch_tag(tmp_path / "missing.mkv") is None
    for files, said in (([file, a], "Both files are patch files"), ([original, b], "Neither file is a kukkiri patch"),
                        ([file], "Two files are needed"), ([file, ""], "Two files are needed"),
                        ([file, tmp_path / "missing.mp4"], "was not found")):
        with pytest.raises(apply_app.Explained, match=said):
            apply_app.roles(files)
    assert apply_app.made_with(apply_app.patch_tag(file)) == "Patch made with kiyo-v4, detector r9, sensitivity normal (kukkiri 0.19.4)"


def test_the_video_is_written_next_to_the_patch_under_kukkiri_applys_name(tmp_path, capsys):
    original, file = _golden(tmp_path)
    assert patch.applied_path(file) == tmp_path / golden.APPLIED
    assert patch.applied_path(patch.patch_path(tmp_path / "a.kukkiri-kiyo-x.mp4")) == tmp_path / "a.kukkiri-kiyo-x.mp4"
    seen = []
    assert apply_app.apply_files([file, original], progress=lambda k, n: seen.append((k, n))) == tmp_path / golden.APPLIED
    assert seen[-1] == (golden.FRAMES, golden.FRAMES)
    _check(original, tmp_path / golden.APPLIED)
    before = (tmp_path / golden.APPLIED).read_bytes()
    assert apply_app.main(["--no-window", str(original), str(file)]) == 1
    assert "already exists" in capsys.readouterr().err and (tmp_path / golden.APPLIED).read_bytes() == before
    assert apply_app.main(["--no-window", str(original), str(file), str(tmp_path / "named.mp4")]) == 0
    assert probe(tmp_path / "named.mp4")["nb_frames"] == golden.FRAMES
    other = bytearray(original.read_bytes())
    other[-100] ^= 1
    (tmp_path / "other.mp4").write_bytes(other)
    assert apply_app.main(["--no-window", str(tmp_path / "other.mp4"), str(file), str(tmp_path / "no.mp4")]) == 1
    assert "is not the video this patch was made from" in capsys.readouterr().err and not list(tmp_path.glob("no*"))


def _retagged(tmp_path, file, tag: str) -> Path:
    (tmp_path / "meta.txt").write_text(patch._ffmetadata({patch.PATCH_TAG: tag}))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(file), "-f", "ffmetadata", "-i",
                    str(tmp_path / "meta.txt"), "-map", "0", "-c", "copy", "-map_metadata", "1", str(tmp_path / "bad.mkv")], check=True)
    return tmp_path / "bad.mkv"


@pytest.mark.parametrize("change", [{"repeats": [[10**12, 1]]}, {"repeats": [[10**12, 1], [-(10**12), 1]]}, {"repeats": [[5, -3]]},
                                    {"repeats": [1, 2]}, {"stride": 0}, {"stride": 10**12}, {"padding": "x" * 5000}])
def test_a_description_no_restore_writes_is_not_read(tmp_path, monkeypatch, change):
    original, file = _golden(tmp_path)
    monkeypatch.setattr(patch, "TAG_MAX", 4000)
    meta = {**patch.read_patch(file)[0], **change}
    bad = _retagged(tmp_path, file, json.dumps(meta))
    with pytest.raises(patch.PatchMismatch, match="is not a kukkiri patch file"):
        patch.read_patch(bad)
    if "padding" in change:
        assert apply_app.patch_tag(bad) is None
    newer = _retagged(tmp_path, file, json.dumps({**meta, "version": 2}))
    with pytest.raises(patch.PatchMismatch, match="is not a kukkiri patch file" if "padding" in change else "newer kukkiri"):
        patch.read_patch(newer)


def test_no_console_windows_on_windows(monkeypatch):
    seen = []

    class Seen(subprocess.Popen):
        def __init__(self, *args, **kw):
            seen.append(kw.get("creationflags"))
            super().__init__(*args, **kw)

    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(subprocess, "Popen", Seen)
    subprocess.run([sys.executable, "-c", "pass"], check=True)
    apply_app._no_consoles()
    subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert seen == [None, 0]


@pytest.mark.parametrize("av", [True, pytest.param(False, marks=no_av)])
def test_a_stopped_apply_leaves_nothing_behind(tmp_path, monkeypatch, av):
    monkeypatch.setattr(mux, "_has_av", lambda: av)
    original, file = _golden(tmp_path)

    def stop(done, frames):
        if done == 3:
            raise apply_app._Closed

    with pytest.raises(apply_app._Closed):
        apply_app.apply_files([original, file], progress=stop)
    assert sorted(p.name for p in tmp_path.iterdir()) == [golden.PATCH, golden.ORIGINAL]


@no_av
def test_without_pyav_a_video_that_cannot_be_written_is_an_error(tmp_path):
    part = mux.PipedMp4(tmp_path / "missing" / "out.mp4.part", 25.0)
    try:
        part.stdin.write(b"not h264")
    except OSError:
        pass
    part.close()
    assert part.error is not None and not (tmp_path / "missing").exists()
