import pytest

from kukkiri.remaster import RemasterConfig
from kukkiri.split import _assign, _identity, job_dir


def test_parts_are_shared_out_by_length_and_kept_in_film_order():
    bounds = [[0, 100], [100, 400], [400, 450], [450, 700]]
    out = _assign(bounds, [0, 1])
    assert sorted(i for ids in out.values() for i in ids) == [0, 1, 2, 3]
    load = {g: sum(bounds[i][1] - bounds[i][0] for i in ids) for g, ids in out.items()}
    assert max(load.values()) - min(load.values()) <= 100
    assert all(ids == sorted(ids) for ids in out.values())


def test_one_gpu_takes_every_part():
    assert _assign([[0, 10], [10, 20]], [3]) == {3: [0, 1]}


def test_a_job_is_tied_to_its_source_and_settings(tmp_path):
    src, w = tmp_path / "film.mp4", tmp_path / "weights"
    src.write_bytes(b"x" * 10)
    a = _identity(src, RemasterConfig(), None, w)
    assert a == _identity(src, RemasterConfig(), None, w)
    assert a != _identity(src, RemasterConfig(codec="hevc"), None, w)
    assert a != _identity(src, RemasterConfig(), 0.5, w)
    assert a != _identity(src, RemasterConfig(), None, tmp_path / "other")
    assert a != _identity(src, RemasterConfig(), None, w, section=(60.0, 30.0))
    src.write_bytes(b"x" * 11)
    assert a != _identity(src, RemasterConfig(), None, w)
    assert job_dir(tmp_path / "out.mp4").name == "out.mp4.kukkiri-job"


def test_folder_scans_skip_a_split_job_folder(tmp_path):
    from kukkiri.cli import collect_videos

    (tmp_path / "film.mp4").write_bytes(b"x")
    job = tmp_path / "film.kukkiri-kiyo-v4.mp4.kukkiri-job"
    job.mkdir()
    (job / "source_readable.mp4").write_bytes(b"x")
    assert collect_videos([tmp_path]) == [tmp_path / "film.mp4"]


def test_a_saved_job_identity_matches_a_new_one(tmp_path):
    import json

    src = tmp_path / "film.mp4"
    src.write_bytes(b"x")
    a = _identity(src, RemasterConfig(), None, tmp_path, section=(240.0, 360.0))
    assert json.loads(json.dumps(a)) == _identity(src, RemasterConfig(), None, tmp_path, section=(240.0, 360.0))


def test_a_second_restore_of_the_same_output_is_refused(tmp_path):
    import shutil
    import subprocess
    import sys

    from kukkiri.split import _clear, _lock, _unlock, lock_path

    job = job_dir(tmp_path / "out.mp4")
    held = _lock(job)
    job.mkdir()
    probe = f"from kukkiri.split import _lock; _lock(__import__('pathlib').Path({str(job)!r}))"
    (job / "part000.h264").write_bytes(b"x")
    other = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert other.returncode != 0 and "already restoring to out.mp4" in other.stderr
    _clear(job)
    assert list(job.iterdir()) == []
    shutil.rmtree(job)
    again = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert again.returncode != 0 and "already restoring" in again.stderr
    _unlock(job, held)
    assert not lock_path(job).exists()
    _unlock(job, _lock(job))


def test_a_running_part_is_counted_in_output_frames():
    from kukkiri.split import _part_out

    repeats = [1, 0, 1, 0, 2, 1, 0, 1, 1, 0]
    a, b = 2, 8
    counts = [_part_out(repeats, a, b, done) for done in range(b - a + 3)]
    assert counts == sorted(counts) and counts[3] == 3 and max(counts) == sum(repeats[a:b])
    assert sum(repeats[:a]) + max(counts) <= sum(repeats)
    assert _part_out(None, a, b, 5) == 5


def test_only_the_last_part_may_end_a_little_short():
    from kukkiri.split import TRUNCATED_EXIT, _short_end_ok

    meta = {"parts": [[0, 100], [100, 200], [200, 300]], "fps": 30.0}
    assert _short_end_ok(70, 100, 2, meta) and _short_end_ok(100, 100, 2, meta)
    assert not _short_end_ok(69, 100, 2, meta)
    assert not _short_end_ok(99, 100, 1, meta)
    assert TRUNCATED_EXIT not in (1, 3)


def test_a_lock_on_a_removed_lock_file_counts_as_busy(tmp_path, monkeypatch):
    import os

    import pytest

    import kukkiri.split as split

    if os.name == "nt":
        pytest.skip("Windows cannot remove a file another process has open")
    job = job_dir(tmp_path / "out.mp4")
    a = split._lock(job)
    real_open = open
    opened = {}

    def pausing_open(path, mode="r", *args, **kw):
        f = real_open(path, mode, *args, **kw)
        if str(path).endswith(".lock") and "b_opened" not in opened:
            opened["b_opened"] = True
            split._unlock(job, a)
            opened["c"] = split._lock(job)
        return f

    monkeypatch.setattr("builtins.open", pausing_open)
    with pytest.raises(split.JobBusy):
        split._lock(job)
    monkeypatch.setattr("builtins.open", real_open)
    opened["c"].close()


def test_an_output_finished_by_another_run_while_waiting_is_left_alone(tmp_path, monkeypatch):
    import pytest

    import kukkiri.split as split

    dst = tmp_path / "out.mp4"
    real_lock = split._lock

    def lock_after_other_finished(job):
        dst.write_bytes(b"finished by the other run")
        return real_lock(job)

    monkeypatch.setattr(split, "_lock", lock_after_other_finished)
    with pytest.raises(split.JobBusy):
        split.remaster_split(tmp_path / "src.mp4", dst, tmp_path, config=None, gpus=[0])
    assert dst.read_bytes() == b"finished by the other run"
    assert not split.job_dir(dst).exists()


def test_a_failed_split_removes_only_an_output_it_could_have_written(tmp_path, monkeypatch):
    import pytest

    import kukkiri.split as split

    dst = tmp_path / "out.mp4"

    def fail(*a, **k):
        dst.write_bytes(b"half written")
        raise RuntimeError("GPU failed")

    monkeypatch.setattr(split, "_split_once", fail)
    with pytest.raises(RuntimeError):
        split.remaster_split(tmp_path / "src.mp4", dst, tmp_path, config=None, gpus=[0])
    assert not dst.exists()
    dst.write_bytes(b"done earlier")
    with pytest.raises(RuntimeError):
        split.remaster_split(tmp_path / "src.mp4", dst, tmp_path, config=None, gpus=[0])
    assert dst.exists()



def test_a_worker_exits_when_its_coordinator_is_killed(tmp_path):
    import os
    import subprocess
    import sys
    import time

    import pytest

    if os.name == "nt":
        pytest.skip("checked on Windows by a real split restore")
    worker = "import threading, time; from kukkiri.split import _exit_with_parent; threading.Thread(target=_exit_with_parent, daemon=True).start(); time.sleep(60)"
    parent = f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', {worker!r}]); print(p.pid, flush=True); time.sleep(60)"
    coord = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    pid = int(coord.stdout.readline())
    time.sleep(1)
    os.kill(pid, 0)
    coord.kill()
    coord.wait()
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        with open(f"/proc/{pid}/stat") as f:
            assert f.read().split()[2] == "Z", "the worker outlived its coordinator"
    except FileNotFoundError:
        pass


def test_a_worker_whose_coordinator_died_before_it_looked_exits(tmp_path):
    import os
    import subprocess
    import sys

    import pytest

    if os.name == "nt":
        pytest.skip("checked on Windows by a real split restore")
    worker = "from kukkiri.split import _exit_with_parent; _exit_with_parent()"
    r = subprocess.run([sys.executable, "-c", worker], env={**os.environ, "KUKKIRI_COORDINATOR_PID": "999999999"},
                       timeout=20)
    assert r.returncode == 1



def test_parts_of_a_source_restored_1_frame_in_2_add_up_to_the_whole():
    from kukkiri.split import _part_out

    stride, n_src = 2, 20
    repeats = [1, 2, 0, 1, 1, 3, 1, 0, 2, 1]
    bounds = [(0, 6), (6, 14), (14, 20)]
    full = [_part_out(repeats, a, b, len(range(a, b, stride)), stride) for a, b in bounds]
    assert sum(full) == sum(repeats)
    assert _part_out(repeats, 6, 14, 2, stride) == sum(repeats[3:5])


def test_a_resumed_job_writes_the_same_live_set_again(tmp_path, monkeypatch):
    import hashlib
    import json
    import shutil
    import subprocess

    import kukkiri.device as device
    import kukkiri.split as split
    import kukkiri.video_io_gpu as video_io_gpu
    from kukkiri.mux import LiveMuxer

    monkeypatch.setattr(device, "nvidia", lambda: True)
    monkeypatch.setattr(device, "nv_video", lambda: True)
    monkeypatch.setattr(video_io_gpu, "gpu_readable_source", lambda src, *a, **k: src)
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-nostdin"]
    src, dst, cfg = tmp_path / "src.mp4", tmp_path / "o.mp4", RemasterConfig()
    subprocess.run([*ff, "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=26", "-f", "lavfi", "-i",
                    "sine=duration=26", "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    bounds, finished = [[0, 260], [260, 650]], tmp_path / "finished"
    finished.mkdir()
    for i, (a, b) in enumerate(bounds):
        part = split.part_path(finished, i, "h264")
        subprocess.run([*ff, "-i", str(src), "-vf", f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS", "-an",
                        "-c:v", "libx264", "-bf", "0", "-g", str(LiveMuxer.idr_period(25.0)), "-keyint_min", "100",
                        "-sc_threshold", "0", "-f", "h264", str(part)], check=True)
        (finished / f"part{i:03d}.json").write_text(json.dumps({
            "output_bytes": part.stat().st_size, "frames": b - a, "width": 320, "height": 240, "frames_touched": 0,
            "n_tracks": 0, "n_clips": 0, "source_bitrate": 0, "tracks": []}))
    (finished / "job.json").write_text(json.dumps({
        "identity": _identity(src, cfg, None, tmp_path), "readable": str(src), "parts": bounds, "repaired": False}))

    def run() -> dict:
        shutil.copytree(finished, job_dir(dst))
        split.remaster_split(src, dst, tmp_path, config=cfg, gpus=[None], live_dir=tmp_path / "live")
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "live").iterdir() if p.is_file()}

    first = run()
    assert run() == first and "init.mp4" in first
    playlist = (tmp_path / "live" / "index.m3u8").read_text()
    lengths = [float(line[8:-1]) for line in playlist.splitlines() if line.startswith("#EXTINF:")]
    assert playlist.rstrip().endswith("#EXT-X-ENDLIST") and len(lengths) == len(first) - 2
    assert [round(n, 1) for n in lengths] == [4, 4, 2.4, 4, 4, 4, 3.6]
    assert "#EXT-X-TARGETDURATION:4\n" in playlist


def test_a_writer_that_stops_is_named_and_the_parts_are_kept(tmp_path, monkeypatch):
    import json
    import subprocess

    import kukkiri.device as device
    import kukkiri.split as split
    import kukkiri.video_io_gpu as video_io_gpu

    monkeypatch.setattr(device, "nvidia", lambda: True)
    monkeypatch.setattr(device, "nv_video", lambda: True)
    monkeypatch.setattr(video_io_gpu, "gpu_readable_source", lambda src, *a, **k: src)
    ff = ["ffmpeg", "-y", "-loglevel", "error", "-nostdin"]
    src, dst, cfg = tmp_path / "src.avi", tmp_path / "o.mp4", RemasterConfig()
    subprocess.run([*ff, "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=10", "-f", "lavfi", "-i",
                    "sine=duration=10", "-c:v", "libx264", "-bf", "0", "-c:a", "wmav2", str(src)], check=True)
    job = job_dir(dst)
    job.mkdir()
    part = split.part_path(job, 0, "h264")
    subprocess.run([*ff, "-i", str(src), "-an", "-c:v", "libx264", "-bf", "0", "-f", "h264", str(part)], check=True)
    (job / "part000.json").write_text(json.dumps({
        "output_bytes": part.stat().st_size, "frames": 250, "width": 320, "height": 240, "frames_touched": 0,
        "n_tracks": 0, "n_clips": 0, "source_bitrate": 0, "tracks": []}))
    (job / "job.json").write_text(json.dumps({
        "identity": _identity(src, cfg, None, tmp_path), "readable": str(src), "parts": [[0, 250]], "repaired": False}))
    with pytest.raises(RuntimeError, match="mux failed.*wmav2.*parts are kept"):
        split.remaster_split(src, dst, tmp_path, config=cfg, gpus=[None])
    assert part.exists() and not list(tmp_path.glob("o.mp4.part"))


@pytest.mark.parametrize("resume, now, kept", [("v2", "0.19.4", True), ("v2", "0.19.5", True), ("v1", "0.19.4", False)])
def test_a_job_resumed_with_another_detector_starts_over(tmp_path, monkeypatch, resume, now, kept):
    import json

    import kukkiri
    import kukkiri.device as device
    import kukkiri.split as split
    import kukkiri.video_io_gpu as video_io_gpu
    from kukkiri import weights

    class Decided(Exception):
        pass

    def stop(*a, **k):
        raise Decided

    monkeypatch.setattr(device, "nvidia", lambda: True)
    monkeypatch.setattr(device, "nv_video", lambda: True)
    monkeypatch.setattr(video_io_gpu, "gpu_readable_source", stop)
    src, dst, cfg = tmp_path / "src.mp4", tmp_path / "o.mp4", RemasterConfig(version="v4")
    src.write_bytes(b"x" * 10)
    weights.select_detector("v2")
    monkeypatch.setattr(kukkiri, "__version__", "0.19.4")
    job = job_dir(dst)
    job.mkdir()
    part = split.part_path(job, 0, "h264")
    part.write_bytes(b"restored with v2")
    (job / "job.json").write_text(json.dumps({"identity": _identity(src, cfg, None, tmp_path), "parts": [[0, 5], [5, 10]],
                                              "readable": str(job / "gone.mp4"), "repaired": False}))
    weights.select_detector(resume)
    monkeypatch.setattr(kukkiri, "__version__", now)
    with pytest.raises(Decided):
        split.remaster_split(src, dst, tmp_path, config=cfg, gpus=[None])
    assert part.exists() == kept


def _passes(monkeypatch, staged: bool, minutes: float, less_disk: bool = False):
    from types import SimpleNamespace

    from kukkiri import cli, device, remaster, video_io

    monkeypatch.delenv("KUKKIRI_SPLIT", raising=False)
    if less_disk:
        monkeypatch.setenv("KUKKIRI_SPLIT", "1")
    monkeypatch.setattr(device, "nv_video", lambda: True)
    monkeypatch.setattr(remaster, "_ltx_staged", lambda big=False: staged)
    monkeypatch.setattr(remaster, "_above_1080p", lambda info, cfg: False)
    monkeypatch.setattr(video_io, "probe", lambda p: {"duration": minutes * 60})
    return cli, SimpleNamespace(gpus=None, gpu=None, restart=False)


@pytest.mark.parametrize("staged, minutes, less_disk, parts", [(True, 45, False, False), (True, 44, True, False),
                                                              (True, 45, True, True), (False, 14, False, False),
                                                              (False, 15, False, True)])
def test_long_videos_restore_in_parts(tmp_path, monkeypatch, staged, minutes, less_disk, parts):
    from kukkiri.remaster import RemasterConfig

    cli, args = _passes(monkeypatch, staged, minutes, less_disk)
    got = cli._split_gpus(args, tmp_path / "in.mp4", tmp_path / "out.mp4", RemasterConfig(ltx=True))
    assert got == ([None] if parts else None)


def test_full_frame_in_passes_is_not_split(tmp_path, monkeypatch):
    from kukkiri.remaster import RemasterConfig

    cli, args = _passes(monkeypatch, True, 120, less_disk=True)
    cfg = RemasterConfig(ltx=True, full_frame=True)
    assert cli._split_gpus(args, tmp_path / "in.mp4", tmp_path / "out.mp4", cfg) is None


def test_a_part_in_passes_reports_every_pass(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from kukkiri import health, remaster, split

    sent = []
    monkeypatch.setattr(split, "_exit_with_parent", lambda: None)
    monkeypatch.setattr(split, "_release_between_parts", lambda: None)
    monkeypatch.setattr(health, "write_json", sent.append)
    event = remaster.ProgressEvent

    def restore(src, out, weights, *, progress, **_):
        for ev in (event(0, "preparing"), event(15, "detect", 1000, 1000), event(50, "ltx", 3, 6), event(85, "preparing"),
                   event(92.5, "remaster", 500, 1000)):
            progress(ev)
        out.write_bytes(b"x")
        return SimpleNamespace(frames=1000, to_dict=lambda: {})

    monkeypatch.setattr(remaster, "_remaster_once", restore)
    cfg = json.loads(json.dumps(remaster.asdict(remaster.RemasterConfig(ltx=True))))
    meta = {"identity": {"config": cfg, "threshold": None}, "parts": [[0, 1000]], "stride": 1, "fps": 30.0,
            "readable": "in.mp4", "cap_source": "in.mp4"}
    (tmp_path / "job.json").write_text(json.dumps(meta))
    split.run_parts(tmp_path, [0], tmp_path)
    assert [(m["done"], m.get("early", False)) for m in sent if "done" in m] == [(150, True), (500, True), (925, False)]


@pytest.mark.parametrize("was, now, same", [
    ("0.19.4", "0.19.4", True), ("0.19.4", "0.19.5", True), ("0.19.2", "0.20.0", True),
    ("0.19.1", "0.19.5", False), ("0.19.5", "0.19.4", False),
    ("0.0.0.dev0", "0.0.0.dev0", True), ("0.19.4.dev3", "0.19.5", False)])
def test_an_update_keeps_the_finished_parts(tmp_path, monkeypatch, was, now, same):
    import kukkiri
    import kukkiri.split as split

    monkeypatch.setattr(split, "OLDEST_PARTS_VERSION", "0.19.2")
    src = tmp_path / "src.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(kukkiri, "__version__", was)
    saved = _identity(src, RemasterConfig(), None, tmp_path)
    monkeypatch.setattr(kukkiri, "__version__", now)
    assert split._same_job(saved, _identity(src, RemasterConfig(), None, tmp_path)) is same
    assert not split._same_job(saved, _identity(src, RemasterConfig(codec="hevc"), None, tmp_path))
    old = {**saved, "config": {k: v for k, v in saved["config"].items() if k != "codec"}}
    assert not split._same_job(old, _identity(src, RemasterConfig(), None, tmp_path))


def test_a_job_with_other_ltx_weights_starts_over(tmp_path, monkeypatch):
    src = tmp_path / "src.mp4"
    src.write_bytes(b"x")
    monkeypatch.delenv("KUKKIRI_LTX_NVFP4", raising=False)
    plain = _identity(src, RemasterConfig(), None, tmp_path)
    assert "nvfp4" not in plain
    monkeypatch.setenv("KUKKIRI_LTX_NVFP4", "1")
    assert plain != _identity(src, RemasterConfig(), None, tmp_path)
