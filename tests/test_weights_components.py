import hashlib

import pytest

from kukkiri import weights as w

DET = "detectors/detector-x"
ONNX = "export_b32_fp16/rfdetr-seg-medium.h16.onnx"


def _row(local: str, data: bytes) -> tuple:
    return local, len(data), hashlib.sha256(data).hexdigest()


@pytest.fixture
def blobs(monkeypatch):
    blob = {
        "a-detector.safetensors": b"rootdet" * 13, "a-detector.json": b"{}" * 7, "a-restorer.safetensors": b"res" * 11,
        "a-detector-b32-fp16.onnx": b"rootonnx" * 9, "a-detector-restore.safetensors": b"r9det" * 17,
        "a-detector-restore.json": b"[1]" * 5, "a-detector-restore-b32-fp16.onnx": b"r9onnx" * 10,
        "detector-x-detector.safetensors": b"r10det" * 19, "detector-x-detector.json": b"[2]" * 6,
        "detector-x-rfdetr-seg-medium.h16.onnx": b"r10onnx" * 12,
    }
    table = {"detector.safetensors": _row("detector.safetensors", blob["a-detector.safetensors"]),
             "detector.json": _row("detector.json", blob["a-detector.json"]),
             "restorer.safetensors": _row("restorer.safetensors", blob["a-restorer.safetensors"]),
             "detector-b32-fp16.onnx": _row(ONNX, blob["a-detector-b32-fp16.onnx"]),
             "detector-restore.safetensors": _row("restore/detector.safetensors", blob["a-detector-restore.safetensors"]),
             "detector-restore.json": _row("restore/detector.json", blob["a-detector-restore.json"]),
             "detector-restore-b32-fp16.onnx": _row(f"restore/{ONNX}", blob["a-detector-restore-b32-fp16.onnx"])}
    monkeypatch.setitem(w.RELEASES, "a", ("seg_medium", table))
    a_files = {k: f"a/kiyo-a-{k}" for k in table}
    for v in ("b", "c"):
        monkeypatch.setitem(w.RELEASES, v, ("seg_medium", dict(table)))
        monkeypatch.setitem(w.PUBLISHED, v, dict(a_files))
    monkeypatch.setitem(w.RESTORE_DETECTORS, "x", {
        "detector-restore.safetensors": _row("detector.safetensors", blob["detector-x-detector.safetensors"]),
        "detector-restore.json": _row("detector.json", blob["detector-x-detector.json"]),
        "detector-restore-b32-fp16.onnx": _row(ONNX, blob["detector-x-rfdetr-seg-medium.h16.onnx"])})
    w.use_restore_detector("b", "x")
    w.use_restore_detector("c", "x")
    monkeypatch.setattr(w, "default_dir", lambda version=w.VERSION: w.Path("nowhere") / version)
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    fetched = []

    def fetch(url, part, size, log, **kw):
        fetched.append(url.split("/resolve/main/", 1)[-1])
        data = blob[url.rsplit("/kiyo-", 1)[1]]
        part.write_bytes(data)
        return hashlib.sha256(data), len(data)

    monkeypatch.setattr(w, "_fetch", fetch)
    return blob, fetched


def quiet(m):
    pass


def test_a_version_switched_to_a_component_lists_its_files_there(blobs):
    t = w.RELEASES["b"][1]
    assert t["detector-restore.safetensors"][0] == f"{DET}/detector.safetensors"
    assert t["detector-restore-b32-fp16.onnx"][0] == f"{DET}/{ONNX}" and t["restorer.safetensors"] == w.RELEASES["a"][1]["restorer.safetensors"]
    assert w.PUBLISHED["b"]["detector-restore.json"] == f"{DET}/kiyo-detector-x-detector.json"
    assert w.RELEASES["a"][1]["detector-restore.safetensors"][0] == "restore/detector.safetensors"
    assert w.is_component(f"{DET}/detector.safetensors") and w.is_component("shared/x/y") and not w.is_component("restore/x")


def test_upgrade_downloads_only_the_component_and_rollback_keeps_the_old_detector(tmp_path, blobs):
    blob, fetched = blobs
    root = tmp_path / "models"
    w.download(root / "a", version="a", log=quiet)
    del fetched[:]
    assert w.pending_bytes("b", root / "b") == sum(len(blob[k]) for k in blob if k.startswith("detector-x"))
    w.download(root / "b", version="b", log=quiet)
    assert sorted(fetched) == sorted(f"{DET}/kiyo-{k}" for k in blob if k.startswith("detector-x"))
    assert (root / DET / "detector.safetensors").read_bytes() == blob["detector-x-detector.safetensors"]
    assert not (root / "b" / "restore").exists() and w.missing(root / "b", "b") == [] and w.verify(root / "b", "b") == []
    assert w.restore_detector_dir(root / "b", "b") == root / DET
    assert w.restore_detector_dir(root / "a", "a") == root / "a" / "restore" and w.verify(root / "a", "a") == []
    del fetched[:]
    w.download(root / "c", version="c", log=quiet)
    assert not any(f.startswith(DET) for f in fetched) and w.restore_detector_dir(root / "c", "c") == root / DET


def test_fresh_install_and_one_folder_for_every_version(tmp_path, blobs):
    blob, fetched = blobs
    w.download(tmp_path / "b", version="b", log=quiet)
    assert len(fetched) == len(w.RELEASES["b"][1]) and w.missing(tmp_path / "b", "b") == []
    one = tmp_path / "mine"
    del fetched[:]
    w.download(one, version="b", log=quiet)
    assert (one / DET / "detector.safetensors").is_file() and w.restore_detector_dir(one, "b") == one / DET


def test_hand_downloaded_component_files_are_adopted_by_checksum(tmp_path, blobs):
    blob, fetched = blobs
    dest = tmp_path / "models" / "b"
    dest.mkdir(parents=True)
    (dest / "kiyo-detector-x-detector.safetensors").write_bytes(blob["detector-x-detector.safetensors"])
    w.download(dest, version="b", log=quiet)
    assert f"{DET}/kiyo-detector-x-detector.safetensors" not in fetched
    assert (tmp_path / "models" / DET / "detector.safetensors").read_bytes() == blob["detector-x-detector.safetensors"]


def test_a_users_own_file_in_the_component_folder_is_kept(tmp_path, blobs):
    blob, fetched = blobs
    root = tmp_path / "models"
    own = root / DET / "detector.json"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"mine")
    said = []
    w.download(root / "b", version="b", log=said.append)
    assert own.read_bytes() == b"mine" and any("kept" in m and "detector.json" in m for m in said)


def test_engines_are_kept_per_detector_folder(tmp_path, blobs):
    root = tmp_path / "models"
    w.download(root / "a", version="a", log=quiet)
    w.download(root / "b", version="b", log=quiet)
    for d in (root / "a" / "restore", root / DET):
        w._drop_stale_derived(d)
        (d / "export_b32_fp16" / "x.engine").write_bytes(b"e")
    assert w.restore_detector_dir(root / "a", "a") != w.restore_detector_dir(root / "b", "b")
    (root / DET / "detector.safetensors").write_bytes(b"other weights")
    w._drop_stale_derived(root / DET)
    assert not (root / DET / "export_b32_fp16").exists() and (root / "a" / "restore" / "export_b32_fp16" / "x.engine").is_file()


def test_an_incomplete_restore_bundle_is_missing_not_the_input_check_detector(tmp_path, blobs):
    root = tmp_path / "models"
    w.download(root / "a", version="a", log=quiet)
    for f in (root / "a" / "restore").glob("detector.*"):
        f.unlink()
    assert w.restore_detector_dir(root / "a", "a") == root / "a" / "restore"
    assert w.restore_detector_dir(root / "a") == root / "a"
    assert "detector" in w.missing(root / "a", "a")
    w.download(root / "b", version="b", log=quiet)
    (root / DET / "detector.safetensors").unlink()
    assert w.restore_detector_dir(root / "b", "b") == root / DET and "detector" in w.missing(root / "b", "b")


def test_a_training_output_still_restores_with_its_own_detector(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "detector.pth").write_bytes(b"ckpt")
    assert w.restore_detector_dir(out) == w.restore_detector_dir(out, "ltx-v1.2") == out


def test_the_shipped_versions_keep_their_restore_folder():
    assert "detector-restore.safetensors" not in w.RELEASES["v3"][1]
    for v in ("ltx-v1", "ltx-v1.1", "ltx-v1.2", "v4"):
        assert w.RELEASES[v][1]["detector-restore.safetensors"][0] == "restore/detector.safetensors"
    assert w.PUBLISHED["ltx-v1.2"] == w.PUBLISHED["ltx-v1.1"] and w.PUBLISHED["ltx-v1.2"] is not w.PUBLISHED["ltx-v1.1"]


def test_a_users_own_detector_in_the_component_folder_stops_the_download(tmp_path, blobs):
    blob, fetched = blobs
    root = tmp_path / "models"
    own = root / DET / "detector.pth"
    own.parent.mkdir(parents=True)
    own.write_bytes(b"my trained detector")
    with pytest.raises(RuntimeError, match="your own trained detector"):
        w.download(root / "b", version="b", log=quiet)
    assert own.read_bytes() == b"my trained detector" and not fetched


def test_a_version_without_a_restore_detector_ignores_an_empty_restore_folder(tmp_path):
    d = tmp_path / "v3"
    (d / "restore").mkdir(parents=True)
    (d / "detector.safetensors").write_bytes(b"x")
    assert w.restore_detector_dir(d, "v3") == w.restore_detector_dir(d) == d




def test_every_model_with_a_restore_detector_uses_the_default_one(monkeypatch):
    assert w.select_detector() == w.DEFAULT_DETECTOR == "v2" and w.DETECTOR_NAMES == ("v1", "v2")
    users = [v for v in w.RELEASES if "detector-restore.safetensors" in w._SHIPPED[v][0][1]]
    assert sorted(users) == sorted(["v4", "ltx-v1", "ltx-v1.1", "ltx-v1.2"])
    for v in users:
        t = w.RELEASES[v][1]
        assert t["detector-restore.safetensors"][0] == "detectors/detector-v2/detector.safetensors" and w.detector_name(v) == "v2"
        assert w.PUBLISHED[v]["detector-restore-b32-fp16.onnx"] == "detectors/detector-v2/kiyo-detector-v2-rfdetr-seg-medium.h16.onnx"
        same = {k: x for k, x in t.items() if not k.startswith("detector-restore")}
        assert same == {k: x for k, x in w._SHIPPED[v][0][1].items() if not k.startswith("detector-restore")}
    assert w.RELEASES["v3"] == w._SHIPPED["v3"][0] and w.detector_name("v3") is None
    assert w.PUBLISHED["ltx-v1.1"]["vae.safetensors"] == "ltx-v1/kiyo-ltx-v1-vae.safetensors"
    monkeypatch.setenv("KUKKIRI_DETECTOR", "v1")
    assert w.select_detector() == "v1" and w.RELEASES["v4"] == w._SHIPPED["v4"][0] and "v4" not in w.PUBLISHED
    assert w.detector_name("ltx-v1.2") == "v1"
    with pytest.raises(ValueError, match="unknown detector"):
        w.select_detector("v7")


def test_the_new_detector_is_fetched_once_for_every_model_and_v1_needs_nothing(tmp_path, monkeypatch):
    root = tmp_path / "models"
    files = {}
    for v in ("v4", "ltx-v1.2"):
        for name, (local, size, sha) in w.RELEASES[v][1].items():
            p = w.place(root / v, v, local)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as f:
                f.truncate(size)
            files[p] = p.stat().st_mtime_ns
        (root / v / "restore" / w.STAMP).write_text(w.RELEASES[v][1]["detector-restore.safetensors"][2] + "\n")
    assert w.pending_bytes("v4", root / "v4") == w.pending_bytes("ltx-v1.2", root / "ltx-v1.2") == 0
    w.select_detector("v2")
    v2 = sum(n for _, n, _ in w.RESTORE_DETECTORS["v2"].values())
    assert w.pending_bytes("v4", root / "v4") == w.pending_bytes("ltx-v1.2", root / "ltx-v1.2") == v2
    data = {k: b"z" * 10 for k in w.RESTORE_DETECTORS["v2"]}
    monkeypatch.setitem(w.RESTORE_DETECTORS, "v2", {k: (f, 10, hashlib.sha256(b"z" * 10).hexdigest())
                                                     for k, (f, _, _) in w.RESTORE_DETECTORS["v2"].items()})
    w.select_detector("v2")
    fetched = []

    def fetch(url, part, size, log, **kw):
        fetched.append(url)
        part.write_bytes(b"z" * 10)
        return hashlib.sha256(b"z" * 10), 10

    monkeypatch.setattr(w, "_fetch", fetch)
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(w, "_onnx_fits", lambda dest, version, local: True)
    w.download(root / "v4", version="v4", log=quiet)
    assert len(fetched) == len(data) and all("/detectors/detector-v2/kiyo-detector-v2-" in u for u in fetched)
    del fetched[:]
    w.download(root / "ltx-v1.2", version="ltx-v1.2", log=quiet)
    assert fetched == [] and w.missing(root / "ltx-v1.2", "ltx-v1.2") == []
    assert w.restore_detector_dir(root / "v4", "v4") == w.restore_detector_dir(root / "ltx-v1.2", "ltx-v1.2") == root / "detectors/detector-v2"
    assert all(p.stat().st_mtime_ns == t for p, t in files.items())
    w.select_detector("v1")
    assert w.pending_bytes("v4", root / "v4") == 0 and w.restore_detector_dir(root / "v4", "v4") == root / "v4" / "restore"


def test_the_detector_is_named_in_what_a_restore_was_made_with(monkeypatch):
    from kukkiri.mux import output_comment, settings_text
    from kukkiri.remaster import RemasterConfig, made_with

    w.select_detector("v2")
    meta = made_with(RemasterConfig(ltx=True, version="ltx-v1.2", ltx_strength=1.0, sensitivity="normal"))
    assert meta["detector"] == "v2" and settings_text(meta).startswith("kiyo-ltx-v1.2, detector v2, strength 1")
    assert "kiyo-ltx-v1.2, detector v2," in output_comment(meta)
    assert made_with(RemasterConfig(version="v3"))["detector"] is None
    assert settings_text({"model": "kiyo-v4", "sensitivity": "normal"}) == "kiyo-v4, sensitivity normal"


def test_the_cli_flag_picks_the_detector_for_the_run_and_its_workers(monkeypatch):
    from kukkiri import cli

    seen = []
    import sys

    monkeypatch.setattr(cli, "_check", lambda args: seen.append(sys.modules["kukkiri.weights"].detector_name("v4")) or 0)
    monkeypatch.setattr(cli, "env_problem", lambda: None)
    monkeypatch.setattr(cli, "use_discrete_amd_gpu", lambda: None)
    with pytest.raises(SystemExit):
        cli.main(["check", "--detector", "v1"])
    assert seen == ["v1"] and cli.os.environ["KUKKIRI_DETECTOR"] == "v1"
    with pytest.raises(SystemExit):
        cli.main(["check", "--detector", "v2"])
    assert seen[-1] == "v2"


def _install_v1(root, v):
    for name, (local, size, sha) in w.RELEASES[v][1].items():
        p = w.place(root / v, v, local)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            f.truncate(size)
    (root / v / "restore" / w.STAMP).write_text(w.RELEASES[v][1]["detector-restore.safetensors"][2] + "\n")


@pytest.mark.parametrize("own", ["trained", "fine-tuned"])
def test_a_users_own_restore_detector_wins_over_the_default(tmp_path, own):
    root, v = tmp_path / "models", "ltx-v1.2"
    _install_v1(root, v)
    r = root / v / "restore"
    if own == "trained":
        (r / w.STAMP).unlink()
        (r / "detector.safetensors").unlink()
        (r / "detector.pth").write_bytes(b"my checkpoint")
    else:
        (r / "detector.safetensors").write_bytes(b"fine-tuned")
        (r / w.STAMP).unlink()
    w.select_detector("v2")
    assert w.own_restore_detector(root / v, v) == r and w.restore_detector_dir(root / v, v) == r
    assert w.pending_bytes(v, root / v) == 0 and "detector" not in w.missing(root / v, v)
    from kukkiri.mux import settings_text
    from kukkiri.remaster import RemasterConfig, made_with

    meta = made_with(RemasterConfig(ltx=True, version=v), root / v)
    assert meta["detector"] == "own" and settings_text(meta).startswith("kiyo-ltx-v1.2, own detector,")


def test_the_shipped_restore_detector_is_not_taken_for_the_users_own(tmp_path):
    root, v = tmp_path / "models", "v4"
    _install_v1(root, v)
    w.select_detector("v2")
    assert w.own_restore_detector(root / v, v) is None and w.restore_detector_dir(root / v, v) == root / "detectors/detector-v2"
    w.select_detector("v1")
    assert w.own_restore_detector(root / v, v) is None and w.restore_detector_dir(root / v, v) == root / v / "restore"


def test_vr_names_no_restore_detector():
    from kukkiri.remaster import RemasterConfig, made_with

    w.select_detector("v2")
    assert made_with(RemasterConfig(version="v4", vr="sbs"))["detector"] is None
    assert made_with(RemasterConfig(version="v4"))["detector"] == "v2"


@pytest.mark.parametrize("given", ["v2", "V2", "detector-v2", " Detector-V2 "])
def test_detector_names_in_any_form(given):
    assert w.detector_key(given) == "v2" and w.select_detector(given) == "v2"


def test_an_unknown_detector_is_a_one_line_error_at_use_not_at_import(monkeypatch, capsys):
    import subprocess
    import sys

    from kukkiri import cli

    env = {**cli.os.environ, "KUKKIRI_DETECTOR": "v9"}
    r = subprocess.run([sys.executable, "-c", "import kukkiri.weights as w; print(w._DETECTOR[0])"], env=env,
                       capture_output=True, text=True, cwd=str(w.Path(cli.__file__).parent.parent))
    assert r.returncode == 0 and r.stdout.strip() == w.DEFAULT_DETECTOR
    monkeypatch.setattr(cli, "env_problem", lambda: None)
    monkeypatch.setattr(cli, "use_discrete_amd_gpu", lambda: None)
    monkeypatch.setenv("KUKKIRI_DETECTOR", "v9")
    with pytest.raises(SystemExit) as e:
        cli.main(["check"])
    err = capsys.readouterr().err
    assert e.value.code == 1 and err.count("\n") == 1 and "unknown detector 'v9'" in err and "KUKKIRI_DETECTOR" in err
    monkeypatch.delenv("KUKKIRI_DETECTOR")
    with pytest.raises(SystemExit) as e:
        cli.main(["check", "--detector", "nope"])
    assert e.value.code == 1 and "unknown detector 'nope'" in capsys.readouterr().err


def test_an_own_restore_detector_without_its_settings_is_missing_with_a_clear_error(tmp_path, monkeypatch):
    root, v = tmp_path / "models", "ltx-v1.2"
    _install_v1(root, v)
    r = root / v / "restore"
    (r / "detector.safetensors").write_bytes(b"fine-tuned")
    (r / w.STAMP).unlink()
    (r / "detector.json").unlink()
    w.select_detector("v2")
    assert w.own_restore_detector(root / v, v) == r and w.missing(root / v, v).count("detector") == 1
    from kukkiri import remaster

    cfg = remaster.RemasterConfig(version=v)
    monkeypatch.setattr(remaster, "_compile_cache_dir", lambda d: tmp_path)
    with pytest.raises(RuntimeError, match="has no detector.json next to it"):
        remaster._build_models(root / v, cfg, 0.35, 8)


def test_the_shipped_restore_detector_is_hashed_once(tmp_path, monkeypatch):
    root, v = tmp_path / "models", "v4"
    _install_v1(root, v)
    r = root / v / "restore"
    (r / w.STAMP).unlink()
    shipped = w.RELEASES[v][1]["detector-restore.safetensors"][2]
    hashed = []
    monkeypatch.setattr(w, "_sha256", lambda p: hashed.append(p) or shipped)
    w.select_detector("v2")
    for _ in range(3):
        assert w.own_restore_detector(root / v, v) is None
        w.pending_bytes(v, root / v)
        w.missing(root / v, v)
    assert hashed == [r / "detector.safetensors"] and (r / w.STAMP).read_text().strip() == shipped


def test_check_accepts_an_own_detector_install_and_still_reports_damage(tmp_path, blobs, monkeypatch):
    dest = tmp_path / "models" / "b"
    (dest / "restore").mkdir(parents=True)
    (dest / "restore" / "detector.pth").write_bytes(b"my checkpoint")
    monkeypatch.setattr(w, "_DETECTOR", ["v2"])
    w.download(dest, version="b", log=quiet)
    assert not (tmp_path / "models" / DET).exists()
    assert w.missing(dest, "b") == [] and w.verify(dest, "b") == []
    f = dest / "restorer.safetensors"
    f.write_bytes(b"x" * f.stat().st_size)
    assert len(w.verify(dest, "b")) == 1
