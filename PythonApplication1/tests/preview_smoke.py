"""Standalone Qt preview regression tests, no models or GPU required."""
import os
import sys
import tempfile
from pathlib import Path
from threading import Event, get_ident
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer, QThreadPool
from PySide6.QtTest import QTest
from ui import preview_loader
from ui.compare_widget import CompareSliderWidget
from ui.preview_360_widget import Preview360Widget


def until(test):
    deadline = monotonic() + 6
    while not test():
        assert monotonic() < deadline, "preview timeout"
        QTest.qWait(10)


app = QApplication([])
main_thread = get_ident()
gate = Event()
calls = []
original = preview_loader.decode_preview


def slow_decode(path, limit):
    assert get_ident() != main_thread
    calls.append(Path(path).name)
    if Path(path).name == "0.png":
        gate.wait(3)
    return original(path, limit)


preview_loader.decode_preview = slow_decode
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    backup = root / "backup"
    backup.mkdir()
    paths = []
    for i in range(72):
        path = root / f"{i}.png"
        Image.new("RGB", (80, 40), (i, 0, 0)).save(path)
        Image.new("RGB", (80, 40), (0, i, 0)).save(backup / path.name)
        paths.append(str(path))
    spin = Preview360Widget()
    compare = CompareSliderWidget()
    compare.load_results(str(backup), paths)
    spin.load_sequence(paths, 40)
    assert not calls
    spin.show()
    tick = []
    QTimer.singleShot(15, lambda: tick.append(True))
    until(lambda: tick and calls)
    assert calls == ["0.png"] and spin.canvas._pix is None
    for i in range(1, 51):
        spin.slider.setValue(i)
    gate.set()
    until(lambda: not spin.loader.busy)
    assert spin.canvas._displayed_idx == 50 and calls[1] == "50.png"
    assert spin.canvas._pix.width() == 40 and len(calls) == 7
    for i in range(15):
        spin.slider.setValue(i)
        until(lambda: not spin.loader.busy)
        assert len(spin.loader.cache) <= 12
    spin.play_btn.click()
    until(lambda: spin.slider.value() != 14)
    spin.hide()
    assert not spin._timer.isActive()
    until(lambda: not spin.loader.busy)
    calls.clear()
    gate.clear()
    compare.show()
    until(lambda: calls)
    compare.load_results(str(backup), paths[32:])
    gate.set()
    until(lambda: not compare.loader.busy)
    assert compare.canvas._before_pix.toImage().pixelColor(0, 0).green() == 32
    assert compare.canvas._after_pix.toImage().pixelColor(0, 0).red() == 32
    compare.frame_combo.setCurrentIndex(2)
    until(lambda: not compare.loader.busy)
    assert compare.canvas._after_pix.toImage().pixelColor(0, 0).red() == 34
    assert len(calls) == 6
    compare.load_results(str(backup), [str(root / "missing.jpg")])
    until(lambda: not compare.loader.busy)
    assert compare.canvas._before_pix is None and compare.canvas.toolTip()
    compare.close()
    gate.clear()
    calls.clear()
    spin.load_sequence(paths)
    spin.show()
    until(lambda: calls)
    spin.load_sequence([])
    gate.set()
    until(lambda: not spin.loader.busy)
    assert spin.canvas._pix is None and not spin.loader.cache
    gate.clear()
    calls.clear()
    spin.load_sequence(paths)
    until(lambda: calls)
    spin.close()
    spin.deleteLater()
    QTest.qWait(20)
    gate.set()
    until(lambda: not QThreadPool.globalInstance().activeThreadCount())
    QTest.qWait(20)
    print("PASS: delayed reads, 72 frames, scrub, cache, play, task switch, errors, clear and close")
