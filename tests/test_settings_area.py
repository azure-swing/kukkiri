import pytest

gui = pytest.importorskip("kukkiri.gui")


def test_advanced_scrolls_in_a_short_window_and_the_wheel_changes_no_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    area = w.findChild(gui.SettingsArea)
    w.resize(1040, 640)
    w.show()
    app.processEvents()
    assert not area.isVisible()
    w.advanced_btn.setChecked(True)
    app.processEvents()
    fields = area.widget()
    assert area.isVisible() and w.height() == 640
    assert fields.height() >= fields.minimumSizeHint().height() and fields.minimumSizeHint().width() <= area.viewport().width()
    assert area.verticalScrollBar().maximum() > 0
    before = w.ltx_strength.value()
    app.sendEvent(w.ltx_strength, QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                                              Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    assert w.ltx_strength.value() == before and area.verticalScrollBar().value() > 0
    w.close()


def test_gpu_time_offers_90_percent(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    w = gui.MainWindow()
    values = [w.gpu_time.itemData(i) for i in range(w.gpu_time.count())]
    assert values[0] == "" and "90" in values and values.index("90") < values.index("75")
