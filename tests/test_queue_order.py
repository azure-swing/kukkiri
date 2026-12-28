import os

import pytest

gui = pytest.importorskip("kukkiri.gui")


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.mp4").write_bytes(b"")
    w.add_files([str(tmp_path / f"{n}.mp4") for n in ("a", "b", "c")])
    yield w
    w.close()
    app.processEvents()


def names(w):
    return [j.src.stem for j in w.jobs], [w.table.item(r, 0).text()[0] for r in range(w.table.rowCount())]


def test_a_video_moves_up_and_down_the_queue(win):
    win.table.selectRow(2)
    win._move_selected(-1)
    assert names(win) == (["a", "c", "b"], ["a", "c", "b"])
    win._move_selected(-1)
    win._move_selected(-1)
    assert names(win) == (["c", "a", "b"], ["c", "a", "b"])
    win._move_selected(1)
    assert names(win) == (["a", "c", "b"], ["a", "c", "b"])
    assert {i.row() for i in win.table.selectedIndexes()} == {1}


def test_the_video_being_restored_keeps_its_place_in_the_bookkeeping(win):
    win.current = 0
    win.table.cellWidget(0, gui._PROGRESS).setValue(400)
    win.table.selectRow(0)
    win._move_selected(1)
    assert win.current == 1 and win.jobs[1].src.stem == "a"
    assert win.table.cellWidget(1, gui._PROGRESS).value() == 400 and win.table.cellWidget(0, gui._PROGRESS).value() <= 0


def test_the_list_is_back_after_a_restart(win, tmp_path):
    win.set_section(1, "1:00", "30")
    win.jobs[0].output = tmp_path / "a restored.mp4"
    win.jobs[0].output.write_bytes(b"")
    win._set(0, "Done", 100, "took 0:01:00")
    win._set(1, "Stopped", 0)
    (tmp_path / "a.mp4").unlink()
    (tmp_path / "c.mp4").unlink()
    again = gui.MainWindow()
    again.load_queue()
    assert [(j.src.stem, j.status) for j in again.jobs] == [("a", "Done"), ("b", "Stopped")]
    assert (again.jobs[1].start, again.jobs[1].duration) == ("1:00", "30")
    assert again.table.item(0, gui._ETA).text() == "took 0:01:00"
    again._remove_finished()
    assert [j.src.stem for j in again.jobs] == ["b"]
    again.close()


def test_a_relative_path_is_saved_whole(win, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    win.add_files(["a.mp4"])
    assert win.jobs[-1].src == tmp_path / "a.mp4"


def test_the_list_is_saved_when_a_status_changes_with_its_time(win, monkeypatch):
    win._set(0, "Restoring", 10, "5 min")
    saves = []
    monkeypatch.setattr(win, "_save_queue", lambda save=win._save_queue: (saves.append(1), save()))
    win._set(0, "Restoring", 11, "4 min")
    assert not saves
    win._set(0, "Done", 100, "took 0:01:00")
    assert saves and gui.json.loads(win.settings.value("queue"))[0]["eta"] == "took 0:01:00"


@pytest.mark.parametrize("kept", [True, False])
def test_a_failed_restore_whose_part_is_the_kept_video_is_not_deleted(win, tmp_path, kept, monkeypatch):
    monkeypatch.setattr(win, "_next", lambda: None)
    win.current, win.jobs[0].output = 0, tmp_path / "o.mp4"
    part = gui.partial_path(win.jobs[0].output)
    part.write_bytes(b"restored")
    where = part if kept else tmp_path / "o.unfinished.mp4"

    class Proc:
        def readAllStandardOutput(self):
            return f"RuntimeError: ffmpeg mux failed (1); the restored video is kept as {where}: no space\n".encode()

    win.proc, win._partial, win._done, win._began = Proc(), "", False, 0
    win._read()
    win._finished(1, None)
    win.current = None
    assert part.exists() == kept
    assert win.jobs[0].status.startswith("Failed")


def test_a_skipped_video_does_not_come_back(win):
    win._set(0, "Skipped: {reason}", 0, "", "", reason="nothing to restore")
    win._set(1, "Failed (exit {code}), see log", code=1)
    again = gui.MainWindow()
    again.load_queue()
    assert [(j.src.stem, j.status.split()[0]) for j in again.jobs] == [("b", "Failed"), ("c", "Waiting")]
    again.close()
