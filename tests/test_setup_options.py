import pytest

from kukkiri import cli


def _args(monkeypatch, argv):
    seen = {}
    monkeypatch.setattr(cli, "_restore", lambda a: seen.setdefault("args", a) and 0)
    monkeypatch.setattr(cli, "env_problem", lambda: None)
    with pytest.raises(SystemExit):
        cli.main(argv)
    return seen["args"]


def test_the_log_shows_every_option(monkeypatch):
    a = _args(monkeypatch, ["restore", "in.mp4", "-o", "/tmp/out.mp4", "--sensitivity", "high", "--ltx-strength", "0.9",
                            "--keep-fps", "--start", "1:00"])
    opts = cli._options(a).split()
    for o in ("keep-fps=on", "ltx-strength=0.9", "sensitivity=high", "start=1:00", "ltx-min-size=9", "max-1080p=off",
              "threshold=auto"):
        assert o in opts


def test_paths_are_left_out(monkeypatch):
    a = _args(monkeypatch, ["restore", "in.mp4", "-o", "/tmp/out.mp4", "--weights", "/some/folder"])
    assert "/" not in cli._options(a) and "weights" not in cli._options(a)


def test_add_mosaic_runs_the_restore_checks(monkeypatch):
    a = _args(monkeypatch, ["add-mosaic", "in.mp4", "-o", "/tmp/out.mp4"])
    assert a.full_frame is False and a.cmd == "add-mosaic"


def test_live_is_handed_to_the_restore_as_its_live_folder(monkeypatch, tmp_path, capsys):
    a = _args(monkeypatch, ["restore", "in.mp4", "--live", str(tmp_path / "live")])
    assert a.live == str(tmp_path / "live") and "live" not in cli._options(a)
    assert cli._live_problem(a) is None
    seen = {}

    def remaster(src, dst, weights, **kw):
        seen.update(kw)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_small_gpus", lambda args: False)
    monkeypatch.setattr(cli, "_fit_codec", lambda src, cfg: cfg)
    monkeypatch.setattr(cli, "_subtitle_source", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_input_line", lambda *a: "")
    monkeypatch.setattr(cli, "pick", lambda: cli.Device.CPU)
    monkeypatch.setenv("KUKKIRI_SPLIT", "0")
    a.model = "kiyo-v4"
    with pytest.raises(KeyboardInterrupt):
        cli._run_remaster(remaster, tmp_path / "in.mp4", tmp_path / "o.mp4", tmp_path, a)
    assert seen["live_dir"] == tmp_path / "live" and "index.m3u8" in capsys.readouterr().err
    seen.clear()
    plain = _args(monkeypatch, ["restore", "in.mp4"])
    plain.model = "kiyo-v4"
    with pytest.raises(KeyboardInterrupt):
        cli._run_remaster(remaster, tmp_path / "in.mp4", tmp_path / "o.mp4", tmp_path, plain)
    assert "live_dir" not in seen


def test_live_takes_one_video_into_a_folder(monkeypatch, tmp_path):
    assert "one video" in cli._live_problem(_args(monkeypatch, ["restore", "a.mp4", "b.mp4", "--live", "x"]))
    assert "one video" in cli._live_problem(_args(monkeypatch, ["restore", str(tmp_path), "--live", "x"]))
    (tmp_path / "f").write_text("")
    assert "not a folder" in cli._live_problem(_args(monkeypatch, ["restore", "a.mp4", "--live", str(tmp_path / "f")]))
    assert cli._live_problem(_args(monkeypatch, ["restore", "a.mp4", "--live", "x", "--start", "10"])) is None
    assert cli._live_problem(_args(monkeypatch, ["restore", "a.mp4"])) is None
