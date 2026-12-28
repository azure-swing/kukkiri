import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from kukkiri import gui


def test_power_commands():
    assert gui.power_command("shutdown", "win32") == ["shutdown", "/s", "/f", "/t", "0"]
    assert gui.power_command("sleep", "win32") is None
    assert gui.power_command("shutdown", "linux") == ["systemctl", "poweroff"]
    assert gui.power_command("sleep", "linux") == ["systemctl", "suspend"]
    assert gui.power_command("sleep", "darwin") == ["pmset", "sleepnow"]


@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [])
    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    calls = []
    monkeypatch.setattr(w, "_when_done", lambda action: calls.append(action))
    w.calls = calls
    yield w
    w.close()
    del app


def test_it_starts_at_do_nothing_and_is_not_stored(window):
    assert window._when == "" and "Do nothing" in window.when_done.toolTip()
    window._when_actions["shutdown"].trigger()
    assert window._when == "shutdown" and "Shut down" in window.when_done.toolTip()
    assert window.when_done.property("armed") == "true"
    assert window.settings.value("when_done", None) is None


def test_only_a_queue_that_finished_by_itself_acts(window):
    window._set_when("shutdown")
    window.cancelled, window._ran = False, False
    window._next()
    window.cancelled, window._ran = True, True
    window._next()
    assert window.calls == []
    window.cancelled, window._ran = False, True
    window._next()
    assert window.calls == ["shutdown"]


def test_no_shut_down_on_a_mac():
    assert ("Shut down", "shutdown") in gui.WHEN_DONE or gui.MAC
    assert not (gui.MAC and any(v == "shutdown" for _, v in gui.WHEN_DONE))


def test_a_refused_power_command_is_reported(monkeypatch):
    import subprocess
    import types

    monkeypatch.setattr(gui, "power_command", lambda action: ["shutdown", "/s", "/t", "0"])
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=5, stdout="", stderr="Access is denied.(5)"))
    with pytest.raises(OSError, match="exited with 5: Access is denied"):
        gui._power("shutdown")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
    gui._power("shutdown")


def test_what_happened_is_in_the_saved_log(window, monkeypatch):
    monkeypatch.delattr(window, "_when_done")
    monkeypatch.setattr(gui, "WHEN_DONE_WAIT_S", 1)
    monkeypatch.setattr(gui, "_power", lambda action: (_ for _ in ()).throw(OSError("refused")))
    window._when_done("shutdown")
    saved = "\n".join(window._full_log)
    assert "when done: shutdown" in saved and "shutting down" in saved and "Could not do it: refused" in saved
