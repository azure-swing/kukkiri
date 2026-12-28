import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kukkiri import cli, patch
from kukkiri.streaming import _blend_frame_gpu
from kukkiri.video_io import TO_BGR, frame_rate_mode, probe

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

W, H = 320, 240


def _video(path, seconds=2, rate=25, *more):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
                    f"testsrc2=size={W}x{H}:rate={rate}:duration={seconds}", "-f", "lavfi", "-i", f"sine=duration={seconds}",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "8", "-c:a", "aac", *more, str(path)], check=True)
    return path


def _frames(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", str(path), "-map", "0:v:0", "-vf", TO_BGR, "-f",
                          "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(np.float32)


def _psnr(a, b):
    return 10 * np.log10(255**2 / max(float(((a - b) ** 2).mean()), 1e-9))


def _meta(src, **kw):
    return {"kukkiri": "0", "model": "kiyo-x", "source": patch.identity(src), "fps": 25.0, "stride": 1, "repeats": None,
            "reader": patch.FFMPEG_READER, **kw}


def _layer(i):
    yy, xx = np.mgrid[:H, :W]
    a = np.clip(1.5 - np.hypot(xx - (100 + 2 * i), yy - 120) / 40, 0, 1).astype(np.float32)[None]
    crop = np.stack([np.full((H, W), 200.0), np.full((H, W), 4.0 * i), xx / 2]).astype(np.float32)
    return crop, a


def _write(path, src, n, layers=_layer, skip=lambda i: i % 5 == 4, **meta):
    w = patch.PatchWriter(path, W, H, 25.0, _meta(src, **meta))
    for i in range(n):
        if skip(i):
            w.write({})
            continue
        crop, a = layers(i)
        w.write({"color": torch.from_numpy(crop * a), "alpha": torch.from_numpy(a)})
    w.close()
    return path


def test_the_layer_is_what_was_blended_into_the_frame():
    g = torch.Generator().manual_seed(0)
    frame = torch.randint(0, 256, (H, W, 3), generator=g, dtype=torch.uint8)
    original = frame.clone().float()
    tracks, acc = [], {}
    for k, rect in enumerate([(40, 30, 200, 190), (120, 60, 280, 220)]):
        x0, y0, x1, y1 = rect
        mask = np.zeros((H, W), np.uint8)
        mask[y0 + 30 : y1 - 30, x0 + 30 : x1 - 30] = 1
        tracks.append(SimpleNamespace(track_id=k, start=0, masks={7: mask}, fade={}, ltx_frames=set()))
        canvas = torch.randint(0, 256, (y1 - y0, x1 - x0, 3), generator=g, dtype=torch.uint8)
        acc[(k, 7)] = [(1.0, canvas, (0, 0), (y1 - y0, x1 - x0), rect, None, None, 1)]
    layer = {}
    assert _blend_frame_gpu(7, tracks, acc, frame, (H, W), layer)
    a, c = layer["alpha"], layer["color"]
    rebuilt = original.permute(2, 0, 1) * (1 - a) + c
    assert (rebuilt - frame.permute(2, 0, 1).float()).abs().max() <= 1.0
    assert a.max() == 1.0 and a[:, :20].max() == 0.0 and ((a > 0) & (a < 1)).sum() > 1000
    assert (frame.float() - original).abs().max() > 50


def test_no_layer_is_kept_unless_asked_for():
    frame = torch.zeros((H, W, 3), dtype=torch.uint8)
    track = SimpleNamespace(track_id=0, start=0, masks={}, fade={}, ltx_frames=set())
    acc = {(0, 0): [(1.0, torch.full((50, 50, 3), 90, dtype=torch.uint8), (0, 0), (50, 50), (10, 10, 60, 60), None, None, 1)]}
    assert _blend_frame_gpu(0, [track], acc, frame, (H, W)) and frame[20, 20, 0] == 90


def test_identity_tells_files_apart(tmp_path):
    a = _video(tmp_path / "a.mp4")
    same = tmp_path / "same.mp4"
    shutil.copy(a, same)
    other = bytearray(a.read_bytes())
    other[-100] ^= 1
    (tmp_path / "other.mp4").write_bytes(other)
    one = patch.identity(a)
    assert one == patch.identity(same) and one["sha256"] != patch.identity(tmp_path / "other.mp4")["sha256"]
    assert (one["frames"], one["width"], one["height"], one["fps"], one["duration"]) == (50, W, H, 25.0, 2.0)
    assert one["size"] == a.stat().st_size


def test_identity_samples_the_middle_of_a_large_file(tmp_path, monkeypatch):
    monkeypatch.setattr(patch, "probe", None, raising=False)
    from kukkiri import video_io

    monkeypatch.setattr(video_io, "probe", lambda v: {"nb_frames": 1, "video_duration": 1.0, "width": 2, "height": 2, "fps": 1.0})
    monkeypatch.setattr(patch, "HASH_BYTES", 1000)
    monkeypatch.setattr(patch, "HASH_SAMPLE_BYTES", 100)
    data = bytearray(np.random.default_rng(0).integers(0, 256, 100_000, dtype=np.uint8).tobytes())
    (tmp_path / "a.bin").write_bytes(data)
    one = patch.identity(tmp_path / "a.bin")["sha256"]
    step = (len(data) - 100) // 15
    for at, seen in ((0, True), (len(data) - 1, True), (5 * step + 50, True), (8 * step, True), (5 * step + 500, False)):
        other = bytearray(data)
        other[at] ^= 1
        (tmp_path / "b.bin").write_bytes(other)
        assert (patch.identity(tmp_path / "b.bin")["sha256"] != one) == seen, at
    (tmp_path / "small.bin").write_bytes(b"abc")
    assert patch.identity(tmp_path / "small.bin")["size"] == 3


def test_frame_plan_follows_the_restore():
    assert patch.frame_plan(3) == [(0, 1), (1, 1), (2, 1)]
    assert patch.frame_plan(3, stride=2) == [(0, 1), (2, 1), (4, 1)]
    assert patch.frame_plan(6, 1, [1, 2, 0, 3]) == [(0, 1), (1, 2), (2, 0), (3, 3)]
    assert patch.frame_plan(4, 2, [2, 1]) == [(0, 2), (2, 1), (4, 1)]
    assert patch.frame_plan(2, 1, [1, 5]) == [(0, 1), (1, 1)]
    repeats = [1] * 1000 + [2, 0] * 500 + [1]
    assert patch.unpack_repeats(patch.pack_repeats(repeats)) == repeats and len(patch.pack_repeats(repeats)) == 1002
    assert patch.pack_repeats(None) is None and patch.unpack_repeats(None) is None


def test_the_description_comes_back_as_written(tmp_path):
    src = _video(tmp_path / "a.mp4")
    repeats = patch.pack_repeats([1, 2, 0] * 4000)
    made = _write(tmp_path / "a.patch.mkv", src, 3, model="kiyo; a=b #c \\ d", repeats=repeats, stride=2)
    meta, n = patch.read_patch(made)
    assert n == 3 and meta["format"] == patch.FORMAT and meta["version"] == patch.VERSION and meta["frames"] == 3
    assert meta["model"] == "kiyo; a=b #c \\ d" and meta["repeats"] == repeats and meta["stride"] == 2
    assert meta["source"] == patch.identity(src)
    streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                                                  "-of", "json", str(made)]))["streams"]
    assert [(s["codec_name"], s["width"], s["height"]) for s in streams] == [("h264", W, H), ("h264", W // 2, H // 2)]
    assert not list(tmp_path.glob("*.part"))


def test_apply_rebuilds_the_restored_video(tmp_path):
    src = _video(tmp_path / "a.mp4")
    original = _frames(src)
    want = original.copy()
    for i in range(50):
        if i % 5 != 4:
            crop, a = _layer(i)
            want[i] = original[i] * (1 - a[0][..., None]) + (crop * a).transpose(1, 2, 0)
    made = _write(tmp_path / "a.patch.mkv", src, 50)
    seen = []
    assert patch.apply(src, made, tmp_path / "out.mp4", progress=lambda k, n: seen.append((k, n))) == 50
    got = _frames(tmp_path / "out.mp4")
    assert len(got) == 50 and seen[-1] == (50, 50)
    assert _psnr(got, want) > 38 > 25 > _psnr(got, original)
    assert min(_psnr(got[i], want[i]) for i in range(50)) > 35
    area = _layer(10)[1][0] > 0
    assert _psnr(got[10][area], want[10][area]) > 33
    assert _psnr(got[4], original[4]) > 36
    streams = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                                       str(tmp_path / "out.mp4")], text=True).split()
    assert streams == ["h264", "aac"] and abs(probe(tmp_path / "out.mp4")["duration"] - 2.0) < 0.1


def test_apply_follows_the_restores_frame_timeline(tmp_path):
    src = _video(tmp_path / "a.mp4", 2, 50)
    original = _frames(src)
    repeats = [1] * 10 + [2, 0] * 5 + [1] * 30
    plan = patch.frame_plan(50, 2, repeats)
    made = _write(tmp_path / "a.patch.mkv", src, 50, skip=lambda i: True, stride=2, repeats=patch.pack_repeats(repeats))
    assert patch.apply(src, made, tmp_path / "out.mp4") == 50
    got = _frames(tmp_path / "out.mp4")
    want = [k for k, times in plan for _ in range(times)]
    assert len(got) == 50 and want[:12] == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20]
    for i in (0, 9, 10, 11, 12, 13, 20, 35, 49):
        best = max(range(100), key=lambda k: _psnr(got[i], original[k]))
        assert best == want[i], (i, best, want[i])


@pytest.mark.parametrize("rate", ["30", "30000/1001", "60", "24000/1001"])
def test_apply_keeps_every_frame_at_any_rate(tmp_path, rate):
    src = _video(tmp_path / "a.mp4", 2, rate)
    n, fps = probe(src)["nb_frames"], probe(src)["fps"]
    w = patch.PatchWriter(tmp_path / "a.patch.mkv", W, H, fps, _meta(src, fps=fps))
    for _ in range(n):
        w.write({})
    w.close()
    assert patch.apply(src, tmp_path / "a.patch.mkv", tmp_path / "out.mp4") == n
    out = probe(tmp_path / "out.mp4")
    assert out["nb_frames"] == n and abs(out["fps"] - fps) < 1e-3
    original, got = _frames(src), _frames(tmp_path / "out.mp4")
    assert min(_psnr(got[i], original[i]) for i in range(n)) > 30


def test_an_original_one_frame_short_keeps_its_last_picture(tmp_path):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, 51, skip=lambda i: True)
    assert patch.apply(src, made, tmp_path / "out.mp4") == 51
    assert probe(tmp_path / "out.mp4")["nb_frames"] == 51


@pytest.mark.parametrize("n, stride, said", [(53, 1, "50 frames where the restore read 53 or so"),
                                             (45, 1, "more than 46 frames where the restore read 45 at most"),
                                             (22, 2, "more than 45 frames where the restore read 44 at most"),
                                             (27, 2, "50 frames where the restore read 54 or so")])
def test_an_original_with_other_frames_than_the_restore_read_is_refused(tmp_path, n, stride, said):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, n, skip=lambda i: True, stride=stride)
    with pytest.raises(patch.PatchMismatch, match=said):
        patch.apply(src, made, tmp_path / "out.mp4")
    assert not list(tmp_path.glob("out*"))
    for ok in ((49, 50) if stride == 1 else (25,)):
        made = _write(tmp_path / "ok.patch.mkv", src, ok, skip=lambda i: True, stride=stride)
        assert patch.apply(src, made, tmp_path / "ok.mp4") == ok


def _cut(tmp_path):
    src = _video(tmp_path / "long.mp4", 4, 25, "-g", "50")
    cut = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-ss", "2.4", "-i", str(src), "-c", "copy", str(cut)], check=True)
    return cut


def _count(path, *options):
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", *options, "-i", str(path), "-map", "0:v:0",
                          *frame_rate_mode("ffmpeg", "passthrough"), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return len(out) // (W * H)


def test_a_video_cut_without_re_encoding(tmp_path):
    cut = _cut(tmp_path)
    all_frames, shown = _count(cut, "-ignore_editlist", "1"), _count(cut)
    assert probe(cut)["nb_frames"] == all_frames == 50 and shown == 40
    assert patch.starts_unshown(cut) and not patch.starts_unshown(tmp_path / "long.mp4")
    original = _frames(cut)
    made = _write(tmp_path / "sw.patch.mkv", cut, shown, skip=lambda i: True)
    assert patch.apply(cut, made, tmp_path / "sw.mp4") == 40
    got = _frames(tmp_path / "sw.mp4")
    assert len(got) == 40 and min(_psnr(got[i], original[i]) for i in range(40)) > 30
    made = _write(tmp_path / "all.patch.mkv", cut, all_frames, skip=lambda i: True)
    with pytest.raises(patch.PatchMismatch, match="does not have the frames the patch was made from"):
        patch.apply(cut, made, tmp_path / "all.mp4")


def test_apply_refuses_another_video(tmp_path):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, 5)
    longer = _video(tmp_path / "longer.mp4", 3)
    with pytest.raises(patch.PatchMismatch, match="is not the video this patch was made from.*frames 75 .the patch's video: 50"):
        patch.apply(longer, made, tmp_path / "out.mp4")
    other = bytearray(src.read_bytes())
    other[-100] ^= 1
    (tmp_path / "other.mp4").write_bytes(other)
    with pytest.raises(patch.PatchMismatch, match="same size and length, different content"):
        patch.apply(tmp_path / "other.mp4", made, tmp_path / "out.mp4")
    with pytest.raises(patch.PatchMismatch, match="is not a kukkiri patch file"):
        patch.apply(src, longer, tmp_path / "out.mp4")
    (tmp_path / "text.mkv").write_text("no video")
    with pytest.raises(patch.PatchMismatch, match="is not a kukkiri patch file"):
        patch.read_patch(tmp_path / "text.mkv")
    assert not (tmp_path / "out.mp4").exists() and not list(tmp_path.glob("out*"))


def test_a_patch_of_a_newer_format_says_to_update(tmp_path, monkeypatch):
    src = _video(tmp_path / "a.mp4")
    monkeypatch.setattr(patch, "VERSION", 2)
    made = _write(tmp_path / "a.patch.mkv", src, 2)
    monkeypatch.setattr(patch, "VERSION", 1)
    with pytest.raises(patch.PatchMismatch, match="newer kukkiri"):
        patch.read_patch(made)


@pytest.mark.parametrize("drop", ["version", "source", "fps", "frames", ("source", "sha256"), ("source", "size")])
def test_a_patch_with_an_incomplete_description_is_not_a_patch(tmp_path, monkeypatch, drop):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, 2)
    meta, _ = patch.read_patch(made)
    if isinstance(drop, tuple):
        del meta[drop[0]][drop[1]]
    else:
        del meta[drop]
    (tmp_path / "meta.txt").write_text(patch._ffmetadata({patch.PATCH_TAG: json.dumps(meta)}))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(made), "-f", "ffmetadata", "-i",
                    str(tmp_path / "meta.txt"), "-map", "0", "-c", "copy", "-map_metadata", "1", str(tmp_path / "bad.mkv")], check=True)
    with pytest.raises(patch.PatchMismatch, match="is not a kukkiri patch file"):
        patch.apply(src, tmp_path / "bad.mkv", tmp_path / "out.mp4")


def test_odd_sizes_are_refused_by_name():
    assert patch.size_problem(1920, 1080) is None
    assert "odd width or height (853x480)" in patch.size_problem(853, 480)
    assert "odd width or height (640x361)" in patch.size_problem(640, 361)


def test_the_patch_never_takes_the_place_of_the_video(tmp_path, monkeypatch):
    src = tmp_path / "movie.patch.mkv"
    src.write_bytes(b"the original")
    args = cli.argparse.Namespace(patch=True, max_1080p=False, model="kiyo-v4", sensitivity="normal", keep_fps=False,
                                  full_frame=False, codec="h264", threshold=None, ffmpeg="ffmpeg", gpu=None)
    monkeypatch.setattr(cli, "_small_gpus", lambda a: False)
    monkeypatch.setattr(cli, "_fit_codec", lambda s, cfg: cfg)
    monkeypatch.setattr(cli, "_split_gpus", lambda *a: None)
    monkeypatch.setattr(cli, "_subtitle_source", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_input_line", lambda *a: "")
    monkeypatch.setattr(cli, "pick", lambda: cli.Device.CPU)

    def never(*a, **k):
        raise AssertionError("restored")

    with pytest.raises(cli.Explained, match="would be written over movie.patch.mkv"):
        cli._run_remaster(never, src, tmp_path / "movie.mkv", tmp_path, args)
    assert src.read_bytes() == b"the original"
    assert patch.patch_path(tmp_path / "a.patch.mkv") == tmp_path / "a.patch.patch.mkv"


def test_apply_takes_what_fits_says(tmp_path):
    src = _video(tmp_path / "a.mp4")
    for n, stride in ((53, 1), (45, 1), (22, 2), (27, 2), (49, 1), (50, 1), (51, 1), (25, 2), (47, 1), (24, 2), (26, 2)):
        made = _write(tmp_path / "a.patch.mkv", src, n, skip=lambda i: True, stride=stride)
        try:
            patch.apply(src, made, tmp_path / "out.mp4")
            applied = True
        except patch.PatchMismatch:
            applied = False
        assert applied == patch.fits(n, stride, 50), (n, stride)


def _restore_patch(tmp_path, src, n, name="a.patch.mkv"):
    w = patch.PatchWriter(tmp_path / name, W, H, 25.0, _meta(src))
    for _ in range(n):
        w.write({})
    return w


def test_a_restore_without_a_new_patch_leaves_no_earlier_one(tmp_path, caplog):
    from kukkiri.remaster import _drop_stale_patch, _finish_patch

    src = _video(tmp_path / "a.mp4")
    made = tmp_path / "a.patch.mkv"
    assert _finish_patch(_restore_patch(tmp_path, src, 50), [], 50, 1) == str(made)
    first = made.read_bytes()
    with caplog.at_level("WARNING"):
        w = _restore_patch(tmp_path, src, 50)
        w.abort()
        assert _finish_patch(w, ["no space left"], 50, 1) == "" and not made.exists()
    assert "could not be written; the restored video is complete: no space left" in caplog.text
    assert "removed the earlier patch file a.patch.mkv" in caplog.text
    made.write_bytes(first)
    w = _restore_patch(tmp_path, src, 50)
    w.ffmpeg = str(tmp_path / "no_such_ffmpeg")
    assert _finish_patch(w, [], 50, 1) == "" and [p.name for p in tmp_path.iterdir()] == ["a.mp4"]
    made.write_bytes(first)
    _drop_stale_patch(made)
    _drop_stale_patch(made)
    assert not made.exists()


def test_a_patch_that_would_not_apply_is_not_written(tmp_path, caplog):
    from kukkiri.remaster import _finish_patch

    src = _video(tmp_path / "a.mp4")
    made = tmp_path / "a.patch.mkv"
    made.write_bytes(b"an earlier patch")
    with caplog.at_level("WARNING"):
        assert _finish_patch(_restore_patch(tmp_path, src, 40), [], 50, 1) == ""
    assert "the restore read 40 of the video's 50 frames" in caplog.text and [p.name for p in tmp_path.iterdir()] == ["a.mp4"]
    assert _finish_patch(_restore_patch(tmp_path, src, 49), [], 50, 1) == str(made)
    assert patch.apply(src, made, tmp_path / "out.mp4") == 49
    assert _finish_patch(_restore_patch(tmp_path, src, 40), [], 0, 1) == str(made)


def test_a_refused_patch_converts_nothing(tmp_path, monkeypatch):
    from kukkiri import device, remaster, video_io_gpu

    made = []
    run = subprocess.run

    def watched(cmd, *a, **k):
        made.extend(c for c in cmd[-1:] if str(c).endswith(("source_readable.mp4", "source_repaired.mp4")))
        return run(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", watched)
    monkeypatch.setattr(device, "rocm", lambda: False)
    cfg = remaster.RemasterConfig()
    cut = _cut(tmp_path)
    plain = tmp_path / "long.mp4"
    for nv, video, said in ((True, cut, "starts with frames it does not show"), (False, cut, "converted before it is restored"),
                            (True, plain, None), (False, plain, None)):
        monkeypatch.setattr(device, "nv_video", lambda nv=nv: nv)
        why = remaster._patch_refusal(video, cfg, False, False)
        assert (said in why) if said else why is None, (nv, video.name, why)
    avi = tmp_path / "a.avi"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-i", str(plain), "-c", "copy", str(avi)], check=True)
    assert "converted before it is restored" in remaster._patch_refusal(avi, cfg, False, False)
    assert "cut or converted" in remaster._patch_refusal(plain, cfg, True, False)
    assert "split restore" in remaster._patch_refusal(plain, cfg, False, True)
    assert "split restore" in remaster._patch_refusal(plain, remaster.RemasterConfig(vr="sbs"), False, False)
    assert not made and not list(tmp_path.glob("source_*"))
    assert video_io_gpu.gpu_readable_source(cut, tmp_path) != cut and made


def test_a_video_that_rules_a_patch_out_is_restored_without_one(tmp_path, monkeypatch, caplog):
    from kukkiri import device, remaster

    monkeypatch.setattr(device, "rocm", lambda: False)
    monkeypatch.setattr(device, "nv_video", lambda: True)
    monkeypatch.setattr(remaster, "_load_models", lambda *a, **k: 1 / 0)
    earlier = tmp_path / "o.patch.mkv"
    earlier.write_bytes(b"an earlier patch")
    with pytest.raises(ZeroDivisionError):
        remaster.remaster(_cut(tmp_path), tmp_path / "o.mp4", tmp_path, patch=earlier)
    said = "no patch file for this video: it starts with frames it does not show"
    assert said in caplog.text and not earlier.exists()


def test_an_earlier_patch_that_cannot_be_removed_does_not_fail_the_restore(tmp_path, monkeypatch, caplog):
    from kukkiri.remaster import _drop_stale_patch, _finish_patch

    src = _video(tmp_path / "a.mp4")
    made = tmp_path / "a.patch.mkv"
    made.write_bytes(b"an earlier patch")

    def held(self, *a, **k):
        if self == made:
            raise PermissionError(13, "in use")
        return unlink(self, *a, **k)

    unlink = Path.unlink
    monkeypatch.setattr(Path, "unlink", held)
    with caplog.at_level("WARNING"):
        _drop_stale_patch(made)
        w = _restore_patch(tmp_path, src, 50)
        w.abort()
        assert _finish_patch(w, ["no space left"], 50, 1) == ""
    assert caplog.text.count("could not remove the earlier patch file a.patch.mkv") == 2 and "delete it by hand" in caplog.text
    assert made.read_bytes() == b"an earlier patch"


def test_a_failed_patch_leaves_no_file(tmp_path):
    src = _video(tmp_path / "a.mp4")
    w = patch.PatchWriter(tmp_path / "a.patch.mkv", W, H, 25.0, _meta(src))
    w.write({})
    w.abort()
    assert [p.name for p in tmp_path.iterdir()] == ["a.mp4"]


def _main(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return e.value.code, capsys.readouterr().err


def test_the_apply_command(tmp_path, capsys):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.kukkiri-kiyo-x.patch.mkv", src, 50)
    assert patch.patch_path(tmp_path / "a.kukkiri-kiyo-x.mp4") == made
    code, err = _main(["apply", str(src), str(made)], capsys)
    out = tmp_path / "a.kukkiri-kiyo-x.mp4"
    assert code == 0 and "done:" in err and probe(out)["nb_frames"] == 50
    code, err = _main(["apply", str(src), str(made)], capsys)
    assert code == 1 and "already exists" in err
    code, err = _main(["apply", str(src), str(made), "-o", str(tmp_path / "b.mp4")], capsys)
    assert code == 0 and (tmp_path / "b.mp4").exists() and "made with kiyo-x\n" in err
    assert cli._made_with({"model": "kiyo-ltx-v1.1", "ltx_strength": 0.7, "sensitivity": "normal", "ltx_min_size": 0.09,
                           "later": 1}) == "made with kiyo-ltx-v1.1, strength 0.7, sensitivity normal, min area 9%"
    assert cli._made_with({"model": "kiyo-v4", "ltx_strength": None, "sensitivity": "high", "ltx_min_size": None}) == \
        "made with kiyo-v4, sensitivity high"
    from kukkiri.remaster import RemasterConfig, made_with

    assert cli._made_with(made_with(RemasterConfig(ltx=True, version="ltx-v1.1", ltx_strength=0.7, sensitivity="normal"))) == \
        "made with kiyo-ltx-v1.1, detector v1, strength 0.7, sensitivity normal, min area 9%"
    assert cli._made_with(made_with(RemasterConfig(version="v4", sensitivity="high"))) == "made with kiyo-v4, detector v1, sensitivity high"
    code, err = _main(["apply", str(_video(tmp_path / "c.mp4", 1)), str(made), "-o", str(tmp_path / "d.mp4")], capsys)
    assert code == 1 and "is not the video this patch was made from" in err and "Traceback" not in err
    code, err = _main(["apply", str(tmp_path / "none.mp4"), str(made)], capsys)
    assert code == 1 and "was not found" in err


@pytest.mark.parametrize("flags, named", [(["--start", "10"], "--start / --duration"), (["--duration", "5"], "--start / --duration"),
                                          (["--full-frame"], "--full-frame"), (["--gpus", "0"], "--gpus"),
                                          (["--max-1080p"], "--max-1080p"), (["--vr", "sbs"], "--vr")])
def test_patch_refuses_the_restores_it_cannot_describe(monkeypatch, flags, named):
    seen = {}
    monkeypatch.setattr(cli, "_restore", lambda a: seen.setdefault("args", a) and 0)
    monkeypatch.setattr(cli, "env_problem", lambda: None)
    monkeypatch.setattr(cli, "_gpu_count", lambda: 1)
    for argv in (["restore", "in.mp4", "--patch", *flags], ["restore", "in.mp4", "--patch"], ["restore", "in.mp4", *flags]):
        seen.clear()
        with pytest.raises(SystemExit):
            cli.main(argv)
        problem = cli._patch_problem(seen["args"])
        assert (problem == f"--patch does not work with {named} yet") if len(argv) > 3 and "--patch" in argv else problem is None


@pytest.mark.parametrize("size, tags, want", [
    ("1280x720", [], "bt709"), ("720x480", [], "bt601"), ("720x576", [], "bt601"), ("854x480", [], "bt709"),
    ("720x480", ["-colorspace", "bt709"], "bt709"), ("1280x720", ["-colorspace", "smpte170m"], "bt601"),
    ("1280x720", ["-colorspace", "bt470bg"], "bt601"), ("1280x720", ["-colorspace", "bt2020nc"], "bt2020"),
    ("1280x720", ["-colorspace", "smpte240m"], "smpte240m"), ("1280x720", ["-colorspace", "fcc"], "fcc")])
def test_nvdec_matrix_follows_the_tag_then_the_size(tmp_path, size, tags, want):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i", f"testsrc2=size={size}:duration=0.1",
                    "-c:v", "libx264", *tags, str(video)], check=True)
    assert patch.nvdec_matrix(video) == want


def test_nvdec_matrix_of_an_unreadable_file_is_bt601(tmp_path):
    (tmp_path / "x.mp4").write_bytes(b"not a video")
    assert patch.nvdec_matrix(tmp_path / "x.mp4") == "bt601"


def test_patch_writer_writes_its_picture_with_the_given_matrix(tmp_path):
    color = torch.zeros(3, 48, 64)
    color[0], color[1], color[2] = 60.0, 120.0, 200.0
    for matrix in ("bt601", "bt709"):
        out = tmp_path / f"{matrix}.patch.mkv"
        w = patch.PatchWriter(out, 64, 48, 25.0, {"source": {}, "fps": 25.0}, matrix=matrix)
        for _ in range(3):
            w.write({"color": color.clone(), "alpha": torch.ones(1, 48, 64)})
        w.close()
        for read in ("bt601", "bt709"):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(out), "-map", "0:v:0", "-frames:v", "1", "-vf",
                                  f"scale=in_color_matrix={read}:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int,format=bgr24",
                                  "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            off = np.abs(np.frombuffer(raw, np.uint8).reshape(-1, 3).mean(0) - [60, 120, 200]).max()
            assert (off < 1.5) == (read == matrix), (matrix, read, off)


@pytest.mark.parametrize("tags", [["-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m"],
                                  ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"], []])
def test_apply_keeps_the_originals_colour_tags(tmp_path, tags):
    src = _video(tmp_path / "a.mp4", 2, 25, *tags)
    made = _write(tmp_path / "a.patch.mkv", src, 50)
    patch.apply(src, made, tmp_path / "out.mp4")
    def tags_of(v):
        return subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "stream=color_space,color_primaries,color_transfer", "-of", "csv=p=0", str(v)], text=True).strip()
    assert tags_of(tmp_path / "out.mp4") == tags_of(src)


def test_the_patch_picture_carries_its_colours_past_the_mask(tmp_path):
    color, alpha = torch.zeros(3, 48, 64), torch.zeros(1, 48, 64)
    alpha[:, 16:32, 20:44] = 1.0
    color[:, 16:32, 20:44] = 180.0
    out = tmp_path / "e.patch.mkv"
    w = patch.PatchWriter(out, 64, 48, 25.0, {"source": {}, "fps": 25.0})
    for _ in range(3):
        w.write({"color": color.clone(), "alpha": alpha.clone()})
    w.close()
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(out), "-map", "0:v:0", "-frames:v", "1", "-vf",
                          "format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.uint8).reshape(48, 64).astype(float)
    ring = y[13:35, 17:47].copy()
    ring[3:19, 3:27] = np.nan
    assert np.nanmin(ring) > 120, np.nanmin(ring)
    assert y[2, 2] < 40


def test_a_patch_records_its_writer_and_a_patch_without_one_is_writer_1(tmp_path):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, 50)
    assert patch.read_patch(made)[0]["writer"] == patch.WRITER == 2
    old, _ = patch.read_patch(Path(__file__).parent / "data" / "golden.kukkiri-kiyo-v4.patch.mkv")
    assert "writer" not in old


def test_padding_works_per_area_and_at_the_frame_border():
    color, valid = torch.zeros(3, 48, 64), torch.zeros(1, 48, 64, dtype=torch.bool)
    for x0, y0, x1, y1 in ((0, 0, 8, 8), (50, 36, 60, 44)):
        color[:, y0:y1, x0:x1], valid[:, y0:y1, x0:x1] = 150.0, True
    out = patch._edge_padded(color.clone(), valid, [(0, 0, 8, 8), (50, 36, 60, 44)])
    assert torch.equal(out[:, valid[0]], color[:, valid[0]])
    assert out[0, 10, 4] > 140 and out[0, 34, 55] > 140 and out[0, 40, 61] > 140
    assert out[0, 24, 30] == 0


@pytest.mark.parametrize("bad", ["x", None, [2]])
def test_a_patch_with_a_bad_writer_is_refused(tmp_path, monkeypatch, bad):
    src = _video(tmp_path / "a.mp4")
    made = _write(tmp_path / "a.patch.mkv", src, 50)
    real = subprocess.run

    def run(cmd, *a, **k):
        r = real(cmd, *a, **k)
        if isinstance(cmd, list) and "format_tags:stream=nb_read_packets" in cmd:
            j = json.loads(r.stdout)
            tag = json.loads(j["format"]["tags"][patch.PATCH_TAG])
            tag["writer"] = bad
            j["format"]["tags"][patch.PATCH_TAG] = json.dumps(tag)
            r = SimpleNamespace(stdout=json.dumps(j), returncode=0, stderr="")
        return r

    monkeypatch.setattr(patch.subprocess, "run", run)
    with pytest.raises(patch.PatchMismatch):
        patch.read_patch(made)


@pytest.mark.parametrize("writer", [1, 2])
def test_no_dark_line_past_the_restored_area_with_either_writer(tmp_path, monkeypatch, writer):
    src = _video(tmp_path / "a.mp4")
    original = _frames(src)

    def box(i):
        a = np.zeros((1, H, W), np.float32)
        a[:, 80:160, 100:220] = 1.0
        return np.full((3, H, W), 200.0, np.float32), a

    if writer == 1:
        monkeypatch.setattr(patch, "_edge_padded", lambda color, valid, rects=None: color)
        monkeypatch.setattr(patch, "WRITER", 1)
    made = _write(tmp_path / "a.patch.mkv", src, 50, layers=box)
    assert patch.read_patch(made)[0]["writer"] == writer
    patch.apply(src, made, tmp_path / "out.mp4")
    got = _frames(tmp_path / "out.mp4")
    ring = np.zeros((H, W), bool)
    ring[77:163, 97:223] = True
    ring[80:160, 100:220] = False
    idx = [i for i in range(50) if i % 5 != 4]
    darker = (original[idx] - got[idx]).mean(-1)[:, ring]
    assert np.percentile(darker, 99) < (15 if writer == 1 else 6), np.percentile(darker, 99)


@pytest.mark.parametrize("size, want", [((1920, 1080), 24), ((1280, 720), 24), ((1080, 1920), 24), ((960, 540), 18),
                                        ((426, 240), 18), ((720, 1280), 24), ((540, 960), 18)])
def test_the_patch_quality_follows_the_frame_size(monkeypatch, size, want):
    monkeypatch.delenv(patch.QUALITY_ENV, raising=False)
    assert patch.patch_crf(*size) == want


@pytest.mark.parametrize("env, want", [("12", 12), ("0", 0), ("51", 51), ("52", 24), ("-1", 24), ("high", 24), ("", 24)])
def test_the_patch_quality_can_be_set_for_a_debugger(monkeypatch, env, want):
    monkeypatch.setenv(patch.QUALITY_ENV, env)
    assert patch.patch_crf(1920, 1080) == want


def test_a_lower_patch_quality_number_makes_a_bigger_patch(tmp_path, monkeypatch):
    src = _video(tmp_path / "a.mp4")
    sizes = []
    for crf in ("30", "10"):
        monkeypatch.setenv(patch.QUALITY_ENV, crf)
        sizes.append(_write(tmp_path / f"{crf}.patch.mkv", src, 50).stat().st_size)
    assert sizes[1] > sizes[0]
