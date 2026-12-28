import importlib.machinery
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

from kukkiri import update

LAUNCHER = Path(__file__).parents[1] / "packaging" / "windows" / "kukkiri-gui.pyw"


def _launcher():
    loader = importlib.machinery.SourceFileLoader("kukkiri_launcher", str(LAUNCHER))
    spec = importlib.util.spec_from_file_location("kukkiri_launcher", LAUNCHER, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _api(v="0.14.1", fp="ab" * 8, digest="sha256:" + "c" * 64):
    return {"tag_name": f"v{v}", "body": "### Fixes\n- a fix", "html_url": f"https://example/v{v}",
            "assets": [{"name": f"kukkiri-{v}-py3-none-any.whl", "browser_download_url": "https://example/w.whl",
                        "digest": digest},
                       {"name": f"runtime-{v}-{fp}.txt", "browser_download_url": "https://example/r.txt"}]}


def _wheel(tmp: Path, v: str, gui: str = "OK = True\n") -> Path:
    w = tmp / f"kukkiri-{v}-py3-none-any.whl"
    with zipfile.ZipFile(w, "w") as z:
        z.writestr("kukkiri/__init__.py", f'__version__ = "{v}"\n')
        z.writestr("kukkiri/gui.py", gui)
        z.writestr(f"kukkiri-{v}.dist-info/METADATA", f"Version: {v}\n")
    return w


def _install(tmp: Path, installed="0.14.0", runtime="ab" * 8) -> Path:
    app = tmp / "app"
    site = update.site_packages(app)
    (site / "kukkiri").mkdir(parents=True)
    (site / "kukkiri" / "__init__.py").write_text(f'__version__ = "{installed}"\n')
    (site / f"kukkiri-{installed}.dist-info").mkdir()
    (app / update.RUNTIME_FILE).write_text(runtime)
    return app


def test_a_release_names_its_package_digest_and_runtime():
    rel = update.parse(_api())
    assert rel.version == "0.14.1" and rel.notes.startswith("### Fixes")
    assert rel.wheel_url and rel.wheel_sha256 == "c" * 64 and rel.runtime == "ab" * 8


def test_patches_count_and_a_test_build_comes_before_its_release():
    assert update.newer("0.14.1", "0.14.0") and update.newer("v1.0.0", "0.14.9")
    assert not update.newer("0.14.0", "0.14.0") and not update.newer("0.14.1", "0.0.0.dev0")
    assert update.newer("0.14.1", "0.14.1.dev3")
    assert not update.newer("0.14.1", "0.14.2.dev3") and update.newer("0.14.2", "0.14.2.dev3")
    assert not update.newer("0.14.1", "0.14.1.post1") and not update.newer("nightly", "0.14.0")


def test_code_update_only_on_the_same_runtime(tmp_path):
    app = _install(tmp_path)
    assert update.kind(update.parse(_api()), app) == "code"
    assert update.kind(update.parse(_api(fp="ef" * 8)), app) == "full"
    (app / update.RUNTIME_FILE).unlink()
    assert update.kind(update.parse(_api()), app) == "full"
    assert update.kind(update.parse(_api()), None) == "manual"


def test_a_staged_update_is_swapped_in_by_the_launcher(tmp_path):
    app = _install(tmp_path)
    wheel = _wheel(tmp_path, "0.14.1")
    rel = update.parse(_api(digest="sha256:" + update.sha256(wheel)))
    update.stage(wheel, rel, app, python=Path(sys.executable))
    site = update.site_packages(app)
    assert (site / update.STAGED / "__init__.py").exists() and not (app / "update-staging").exists()
    launcher = _launcher()
    assert (launcher.STAGED, launcher.OLD, launcher.MARKER, launcher.FAILED) == (
        update.STAGED, update.OLD, update.MARKER, update.FAILED)
    assert launcher.apply_update(site) == "0.14.1"
    assert '"0.14.1"' in (site / "kukkiri" / "__init__.py").read_text()
    assert [d.name for d in site.glob("kukkiri-*.dist-info")] == ["kukkiri-0.14.1.dist-info"]
    assert (site / update.OLD).exists() and (site / "kukkiri-dist-info.old").exists()
    update.finish(app, "0.14.1")
    assert not (site / update.OLD).exists() and not (site / update.MARKER).exists()


def test_a_wrong_checksum_changes_nothing(tmp_path):
    app = _install(tmp_path)
    wheel = _wheel(tmp_path, "0.14.1")
    with pytest.raises(update.UpdateError, match="checksum"):
        update.stage(wheel, update.parse(_api()), app, python=Path(sys.executable))
    assert not (update.site_packages(app) / update.STAGED).exists()


def test_a_version_that_does_not_import_is_not_staged(tmp_path):
    app = _install(tmp_path)
    wheel = _wheel(tmp_path, "0.14.1", gui="raise ImportError('broken build')\n")
    rel = update.parse(_api(digest="sha256:" + update.sha256(wheel)))
    with pytest.raises(update.UpdateError, match="does not start"):
        update.stage(wheel, rel, app, python=Path(sys.executable))
    assert not (update.site_packages(app) / update.STAGED).exists()


def test_the_launcher_rolls_back_and_remembers_a_failed_version(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    launcher = _launcher()
    (site / update.STAGED).mkdir()
    (site / update.STAGED / "__init__.py").write_text('__version__ = "0.14.1"\n')
    (site / update.MARKER).write_text(json.dumps({"version": "0.14.1", "dist_info": None, "state": "staged"}))
    assert launcher.apply_update(site) == "0.14.1"
    launcher.roll_back(site, "0.14.1")
    assert '"0.14.0"' in (site / "kukkiri" / "__init__.py").read_text()
    assert update.failed(app) == {"0.14.1"} and not (site / update.MARKER).exists()


def test_a_swap_stopped_halfway_is_recovered(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    (site / "kukkiri").rename(site / update.OLD)
    assert _launcher().apply_update(site) is None
    assert (site / "kukkiri" / "__init__.py").exists()


def test_the_runtime_fingerprint_ignores_line_endings(tmp_path):
    spec = importlib.util.spec_from_file_location("rfp", Path(__file__).parents[1] / "packaging" / "runtime_fingerprint.py")
    rfp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rfp)
    root = Path(__file__).parents[1]
    for name in rfp.FILES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((root / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    fp = rfp.fingerprint(root)
    assert len(fp) == 16 and rfp.fingerprint(tmp_path) == fp


def _staged(site: Path, v="0.14.1", with_info=True):
    (site / update.STAGED).mkdir()
    (site / update.STAGED / "__init__.py").write_text(f'__version__ = "{v}"\n')
    if with_info:
        (site / f"kukkiri-{v}.dist-info.new").mkdir()
    (site / update.MARKER).write_text(json.dumps({"version": v, "dist_info": f"kukkiri-{v}.dist-info" if with_info else None,
                                                  "state": "staged"}))


def test_a_rollback_brings_back_the_old_dist_info(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    assert [d.name for d in site.glob("kukkiri-*.dist-info")] == ["kukkiri-0.14.1.dist-info"]
    launcher.roll_back(site, "0.14.1")
    assert [d.name for d in site.glob("kukkiri-*.dist-info")] == ["kukkiri-0.14.0.dist-info"]
    assert not (site / launcher.OLD_INFO).exists()


def test_an_unconfirmed_version_gets_one_more_start_then_goes(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    assert launcher.apply_update(site) == "0.14.1"
    assert launcher.apply_update(site) is None
    assert '"0.14.0"' in (site / "kukkiri" / "__init__.py").read_text() and update.failed(app) == {"0.14.1"}


def test_a_confirmed_start_ends_the_trial(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    update.finish(app, "0.14.1")
    assert launcher.apply_update(site) is None and '"0.14.1"' in (site / "kukkiri" / "__init__.py").read_text()
    assert not (site / launcher.OLD_INFO).exists()


def test_a_failed_recovery_never_deletes_the_backup(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site, with_info=False)
    (site / "kukkiri").rename(site / update.OLD)
    launcher = _launcher()
    monkeypatch.setattr(launcher, "_rename", lambda src, dst, tries=20: False)
    assert launcher.apply_update(site) is None
    assert (site / update.OLD / "__init__.py").exists() and (site / update.STAGED).exists()


def test_the_constraints_file_parses():
    from pip._vendor.packaging.requirements import Requirement

    lines = (Path(__file__).parents[1] / "packaging" / "windows" / "constraints.txt").read_text().splitlines()
    reqs = [Requirement(line.strip()) for line in lines if line.strip() and not line.startswith("#")]
    assert len(reqs) > 50 and all(str(r.specifier).startswith("==") for r in reqs)


def test_a_crash_mid_swap_is_resumed(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    m = json.loads((site / update.MARKER).read_text())
    (site / update.MARKER).write_text(json.dumps({**m, "state": "swapping"}))
    (site / "kukkiri").rename(site / update.OLD)
    (site / update.STAGED).rename(site / "kukkiri")
    assert _launcher().apply_update(site) == "0.14.1"
    assert json.loads((site / update.MARKER).read_text())["state"] == "swapped" and (site / update.OLD).exists()


def test_another_window_neither_counts_a_try_nor_rolls_back(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    monkeypatch.setattr(launcher, "_others_running", lambda a, wait_s=15.0: True)
    for _ in range(4):
        assert launcher.apply_update(site, app) is None
    assert json.loads((site / update.MARKER).read_text())["tries"] == 1 and not update.failed(app)


def test_an_unfinished_rollback_is_resumed(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    real = launcher._rename
    monkeypatch.setattr(launcher, "_rename", lambda src, dst, tries=20: False)
    assert launcher.roll_back(site, "0.14.1") is False
    assert json.loads((site / update.MARKER).read_text())["state"] == "rolling_back" and not update.failed(app)
    monkeypatch.setattr(launcher, "_rename", real)
    assert launcher.apply_update(site) is None
    assert '"0.14.0"' in (site / "kukkiri" / "__init__.py").read_text() and update.failed(app) == {"0.14.1"}


def test_a_second_launcher_waits_for_the_first(tmp_path):
    launcher = _launcher()
    with launcher._InstallLock(tmp_path) as first:
        assert first.state == "held"
        with launcher._InstallLock(tmp_path, wait_s=0.5) as second:
            assert second.state == "busy"
    with launcher._InstallLock(tmp_path, wait_s=0.5) as later:
        assert later.state == "held"


def test_a_damaged_failed_list_does_not_stop_a_rollback(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    (site / update.FAILED).write_text('["0.13')
    assert launcher.roll_back(site, "0.14.1") is True and update.failed(app) == {"0.14.1"}


def test_a_locked_leftover_backup_keeps_the_update_staged(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    (site / update.OLD).mkdir()
    launcher = _launcher()
    monkeypatch.setattr(launcher.shutil, "rmtree", lambda *a, **k: None)
    assert launcher.apply_update(site) is None
    assert json.loads((site / update.MARKER).read_text())["state"] == "staged" and (site / update.STAGED).exists()


def test_a_resumed_rollback_keeps_the_restored_dist_info(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"
    (site / "kukkiri").rename(site / "kukkiri.failed")
    (site / update.OLD).rename(site / "kukkiri")
    for d in site.glob("kukkiri-*.dist-info"):
        __import__("shutil").rmtree(d)
    for d in (site / launcher.OLD_INFO).iterdir():
        d.rename(site / d.name)
    m = json.loads((site / update.MARKER).read_text())
    (site / update.MARKER).write_text(json.dumps({**m, "state": "rolling_back"}))
    assert launcher.apply_update(site) is None
    assert [d.name for d in site.glob("kukkiri-*.dist-info")] == ["kukkiri-0.14.0.dist-info"]


def test_no_locking_possible_means_a_normal_start_without_updates(tmp_path):
    launcher = _launcher()
    missing = tmp_path / "no-such-folder"
    with launcher._InstallLock(missing) as lock:
        assert lock.state == "unavailable"


def test_a_crash_while_confirming_never_rolls_back_to_a_partial_backup(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    launcher = _launcher()
    assert launcher.apply_update(site) == "0.14.1"

    def crash(*a, **k):
        raise SystemExit("killed while deleting the backup")

    monkeypatch.setattr(update.shutil, "rmtree", crash)
    with pytest.raises(SystemExit):
        update.finish(app, "0.14.1")
    monkeypatch.undo()
    for _ in range(launcher.TRIES + 1):
        assert launcher.apply_update(site) is None
    assert '"0.14.1"' in (site / "kukkiri" / "__init__.py").read_text()


def test_a_locked_marker_leaves_the_update_unconfirmed_for_now(tmp_path, monkeypatch):
    app = _install(tmp_path)
    site = update.site_packages(app)
    _staged(site)
    assert _launcher().apply_update(site) == "0.14.1"

    def locked(self, missing_ok=False):
        raise PermissionError("in use")

    monkeypatch.setattr(update.Path, "unlink", locked)
    update.finish(app, "0.14.1")
    monkeypatch.undo()
    assert json.loads((site / update.MARKER).read_text())["state"] == "swapped"
    update.finish(app, "0.14.1")
    assert not (site / update.MARKER).exists() and not (site / update.OLD).exists()


def test_a_rolled_back_package_is_removed_once_nothing_is_in_flight(tmp_path):
    app = _install(tmp_path)
    site = update.site_packages(app)
    (site / update.ROLLED_BACK).mkdir()
    (site / update.MARKER).write_text('{"state": "rolling_back", "version": "0.14.1"}')
    update.finish(app, "0.14.0")
    assert (site / update.ROLLED_BACK).exists()
    (site / update.MARKER).unlink()
    update.finish(app, "0.14.0")
    assert not (site / update.ROLLED_BACK).exists()


def test_the_launcher_waits_for_an_exiting_process_and_logs_who(tmp_path, monkeypatch):
    launcher = _launcher()
    monkeypatch.setenv("KUKKIRI_LOG_DIR", str(tmp_path / "logs"))
    app = tmp_path / "app"
    app.mkdir()
    calls = {"n": 0}

    class P:
        def __init__(self, pid, exe):
            self.info = {"pid": pid, "exe": exe}

    def procs(_attrs):
        calls["n"] += 1
        return [P(99, str(app / "python.exe"))] if calls["n"] <= 2 else []

    import types
    monkeypatch.setitem(__import__("sys").modules, "psutil", types.SimpleNamespace(process_iter=procs, Error=Exception))
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)
    assert launcher._others_running(app, 15.0) is False
    calls["n"] = -1000
    t = [0.0]
    monkeypatch.setattr(launcher.time, "time", lambda: t.__setitem__(0, t[0] + 1) or t[0])
    assert launcher._others_running(app, 15.0) is True
    log = (tmp_path / "logs" / "kukkiri-update.log").read_text()
    assert "launcher: another kukkiri process still running" in log and "99 python.exe" in log


def test_an_update_left_waiting_is_noticed(tmp_path):
    from kukkiri import update

    app = tmp_path / "app"
    site = update.site_packages(app)
    site.mkdir(parents=True)
    (site / update.MARKER).write_text(json.dumps({"version": "9.9.9", "state": "staged"}))
    assert update.waiting(app, "0.15.0") == "9.9.9"
    (site / update.MARKER).write_text(json.dumps({"version": "9.9.9", "state": "swapped"}))
    assert update.waiting(app, "0.15.0") is None


def test_a_process_with_a_bare_name_is_not_taken_for_kukkiri(tmp_path, monkeypatch):
    launcher = _launcher()
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.chdir(app)

    class P:
        info = {"pid": 156, "exe": "Registry"}

    import types
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(process_iter=lambda _a: [P()], Error=Exception))
    assert launcher._others_running(app, 15.0) is False


def test_a_test_build_offers_no_updates(tmp_path, monkeypatch):
    from kukkiri import update

    monkeypatch.setattr(update, "install_dir", lambda: tmp_path)
    assert not update.test_build()
    (tmp_path / update.TEST_BUILD).write_text("test build (rocm)")
    assert update.test_build()


def test_changes_drops_download_line_and_install():
    from kukkiri.update import changes
    for first in ("Windows: [download kukkiri-setup.exe](u)\n\n", ""):
        notes = f"{first}### Fixes\n\n- a fix\n\n## Install\n\nWindows: download and run [kukkiri-setup.exe](u).\n"
        assert changes(notes) == "### Fixes\n\n- a fix"
    assert changes(None) == "" and changes("### New\n\n- x") == "### New\n\n- x"


def test_changes_crlf_and_install_inside_an_entry():
    from kukkiri.update import changes
    crlf = "Windows: [download kukkiri-setup.exe](u)\r\n\r\n### Fixes\r\n\r\n- a fix\r\n\r\n## Install\r\n\r\nWindows: run it.\r\n"
    assert changes(crlf) == "### Fixes\n\n- a fix"
    inner = "### New\n\n```\n## Install\n```\n\n### Fixes\n\n- later fix\n\n## Install\n\nfooter\n"
    assert changes(inner) == "### New\n\n```\n## Install\n```\n\n### Fixes\n\n- later fix"


def _api_both(v="0.16.0", nvidia_fp="ab" * 8, amd_fp="cd" * 8, amd_files=True):
    api = _api(v, nvidia_fp)
    api["assets"].append({"name": f"kukkiri-setup-{v}.sha256", "browser_download_url": "https://example/n.sha256"})
    if amd_files:
        api["assets"] += [{"name": f"runtime-amd-{v}-{amd_fp}.txt", "browser_download_url": "https://example/a.txt"},
                          {"name": f"kukkiri-setup-amd-{v}.sha256", "browser_download_url": "https://example/a.sha256"}]
    return api


def test_the_amd_build_updates_from_its_own_files(tmp_path):
    nv, amd = update.parse(_api_both()), update.parse(_api_both(), amd=True)
    assert nv.runtime == "ab" * 8 and nv.setup_url.endswith("/windows/kukkiri-setup-0.16.0.exe")
    assert nv.setup_sha256 == "https://example/n.sha256"
    assert amd.runtime == "cd" * 8 and amd.setup_url.endswith("/windows/kukkiri-setup-amd-0.16.0.exe")
    assert amd.setup_sha256 == "https://example/a.sha256"
    app = _install(tmp_path, runtime="cd" * 8)
    assert update.kind(amd, app) == "code" and update.kind(nv, app) == "full"


def test_the_amd_build_is_not_offered_a_release_without_amd_files():
    assert update.parse(_api_both(amd_files=False), amd=True) is None
    assert update.parse(_api_both(amd_files=False)) is not None


def test_the_amd_build_is_known_by_its_marker(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setattr(update, "install_dir", lambda: app)
    assert not update.amd_build()
    (app / update.VARIANT_FILE).write_text("amd")
    assert update.amd_build()


def test_an_old_parser_ignores_the_amd_runtime_file():
    assert update._RUNTIME_ASSET.match("runtime-amd-0.16.0-" + "cd" * 8 + ".txt") is None


def _rel(v, body, **more):
    return {"tag_name": f"v{v}", "body": body + "\n\n## Install\n\nWindows: download", **more}


def test_notes_since_lists_every_missed_release_newest_first():
    rels = [_rel("0.19.6", "### Fixes\n\n- six"), _rel("0.19.5", "### New\n\n- five"), _rel("0.19.4", "### Fixes\n\n- four"),
            _rel("0.19.7", "- not out for this user", prerelease=True), {"tag_name": "nightly", "body": "x"}]
    text = update.notes_since(rels, "0.19.4", "0.19.6")
    assert text == "## 0.19.6\n\n### Fixes\n\n- six\n\n## 0.19.5\n\n### New\n\n- five"


def test_notes_since_is_none_for_one_release_or_a_bad_list():
    rels = [_rel("0.19.6", "- six"), _rel("0.19.5", "- five")]
    assert update.notes_since(rels, "0.19.5", "0.19.6") is None
    assert update.notes_since({"message": "rate limited"}, "0.19.4", "0.19.6") is None
    assert update.notes_since(rels, "0.0.0.dev0", "0.19.6") is None
