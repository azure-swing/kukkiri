import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui, weights

LTX, LTX11, V4 = "kiyo-ltx-v1", "kiyo-ltx-v1.1", "kiyo-v4"


def _ini(tmp_path):
    return str(tmp_path / "kukkiri.ini")


@pytest.fixture(autouse=True)
def _no_env(monkeypatch, tmp_path):
    monkeypatch.delenv("KUKKIRI_WEIGHTS", raising=False)
    monkeypatch.delenv("KUKKIRI_WEIGHTS_ROOT", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))


def _window(tmp_path, monkeypatch, **saved):
    from PySide6.QtWidgets import QApplication

    s = QtCore.QSettings(_ini(tmp_path), QtCore.QSettings.Format.IniFormat)
    for k, v in saved.items():
        s.setValue(k, v)
    s.sync()
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(_ini(tmp_path), QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    QApplication.instance() or QApplication([])
    return gui.MainWindow()


def _select(w, model):
    w.model.setCurrentIndex(w.model.findData(model))


def _browse(w, folder):
    w.weights.setText(str(folder))
    w._weights_edited()


def _click_clear(w, edit):
    from PySide6.QtWidgets import QApplication, QToolButton

    w.advanced_btn.setChecked(True)
    w.show()
    QApplication.processEvents()
    [b for b in edit.findChildren(QToolButton) if b.isVisible()][0].click()
    for _ in range(3):
        QApplication.processEvents()


def _fill(folder, version):
    for _published, (local, size, _sha) in weights.files(version).items():
        dest = weights.place(folder, version, local)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            f.truncate(size)


def _nothing_to_download(w, model):
    _select(w, model)
    return not gui.pending_bytes(gui.version_of(model), w._weights_dir())


def test_a_picked_folder_holds_every_model_in_its_own_subfolder(tmp_path, monkeypatch):
    w = _window(tmp_path, monkeypatch)
    (tmp_path / "models").mkdir()
    _select(w, LTX)
    _browse(w, tmp_path / "models")
    assert Path(w.weights.text()) == tmp_path / "models"
    assert w._weights_dir() == tmp_path / "models" / "ltx-v1"
    assert str(tmp_path / "models" / "ltx-v1") in w.weights_hint.text()
    _select(w, V4)
    assert w._weights_dir() == tmp_path / "models" / "v4"
    _browse(w, tmp_path / "models" / "v4")
    assert w._weights_dir() == tmp_path / "models" / "v4"


def test_a_picked_folder_with_model_files_is_one_folder_for_every_model(tmp_path, monkeypatch):
    w = _window(tmp_path, monkeypatch)
    mine = tmp_path / "my-models"
    mine.mkdir()
    (mine / "primary.pth").write_bytes(b"x")
    _browse(w, mine)
    for m in (LTX, V4):
        _select(w, m)
        assert w._weights_dir() == mine


@pytest.mark.parametrize("layout", ["plain", "model-named", "unplugged"])
def test_the_folder_picked_before_0_17_1_keeps_every_model_it_has(tmp_path, monkeypatch, layout):
    old = {"plain": tmp_path / "kukkiri", "model-named": tmp_path / "ms" / "v4", "unplugged": tmp_path / "ext"}[layout]
    if layout != "unplugged":
        for v in ("ltx-v1", "ltx-v1.1", "v4"):
            _fill(old, v)
    w = _window(tmp_path, monkeypatch, weights=str(old), model=V4)
    if layout == "unplugged":
        for v in ("ltx-v1", "v4"):
            _fill(old, v)
    for m in (LTX, V4) + ((LTX11,) if layout != "unplugged" else ()):
        assert _nothing_to_download(w, m), m
    w.close()
    assert _nothing_to_download(_window(tmp_path, monkeypatch), LTX)


def test_browsing_the_shown_old_model_folder_switches_to_the_layout(tmp_path, monkeypatch):
    ms = tmp_path / "ms"
    for v in ("ltx-v1", "v4"):
        _fill(ms / v, v)
    w = _window(tmp_path, monkeypatch, weights=str(ms / "ltx-v1"), model=LTX)
    monkeypatch.setattr(gui.QFileDialog, "getExistingDirectory", lambda *a, **k: str(ms / "ltx-v1"))
    from PySide6.QtWidgets import QPushButton

    [b for b in w.findChildren(QPushButton) if b.text() == "Browse"][0].click()
    assert Path(w.weights.text()) == ms
    for m in (LTX, V4):
        assert _nothing_to_download(w, m), m


def test_the_clear_buttons_go_back_to_the_defaults(tmp_path, monkeypatch):
    w = _window(tmp_path, monkeypatch)
    (tmp_path / "models").mkdir()
    _browse(w, tmp_path / "models")
    w.weights.setText("")
    assert w.settings.value("weights_root", "")
    _browse(w, tmp_path / "models")
    w._weights_edited()
    assert w.settings.value("weights_root", "")
    _click_clear(w, w.weights)
    assert not w.settings.value("weights_root", "") and w._weights_dir() == gui.default_dir(w._version())
    assert Path(w.weights.text()) == w._auto_root()
    w.outdir.setText(str(tmp_path / "out"))
    _click_clear(w, w.outdir)
    assert w.outdir.text() == "" and w.settings.value("outdir", "") == ""


def test_the_environment_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(tmp_path / "install"))
    w = _window(tmp_path, monkeypatch)
    _select(w, V4)
    assert w._weights_dir() == tmp_path / "install" / "v4"
    w.close()
    one = tmp_path / "ltx-v1"
    monkeypatch.setenv("KUKKIRI_WEIGHTS", str(one))
    w = _window(tmp_path, monkeypatch)
    _select(w, LTX)
    assert Path(w.weights.text()) == one and w._weights_dir() == one


def test_the_app_starts_on_the_newest_kiyo_ltx_and_it_needs_only_its_adapter(tmp_path, monkeypatch):
    new = "kiyo-ltx-v1.2"
    assert gui._default_model(False, [(0, "GPU", 24.0)], 0) == gui.APP_DEFAULT_MODEL == new
    assert gui._default_model(False, [], 0) == gui._default_model(True, [(0, "GPU", 24.0)], 0) == V4
    _fill(tmp_path / "cache" / "kukkiri" / "weights" / "ltx-v1.1", "ltx-v1.1")
    w = _window(tmp_path, monkeypatch)
    _select(w, new)
    assert gui.pending_bytes("ltx-v1.2", w._weights_dir()) == weights.RELEASES["ltx-v1.2"][1]["lora.safetensors"][1]
    assert _nothing_to_download(w, LTX11)
    w.close()
    assert _window(tmp_path, monkeypatch, model=LTX11).model.currentData() == LTX11
