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
    until(lambda: tick and "0.png" in calls)
    assert spin.canvas._pix is None
    for i in range(1, 51):
        spin.slider.setValue(i)
    gate.set()
    until(lambda: not spin.loader.busy)
    assert spin.canvas._displayed_idx == 50 and "50.png" in calls
    assert spin.canvas._pix.width() == 40 and len(spin.loader.cache) == 72
    # Spinning rapidly past the last frame back to frame 0 hits the warm cache with zero disk reads.
    calls.clear()
    for i in list(range(51, 72)) + list(range(15)):
        spin.slider.setValue(i)
    assert not calls and spin.canvas._displayed_idx == 14
    assert len(spin.loader.cache) <= spin.loader.capacity
    # Sequences larger than capacity still stay strictly bounded.
    spin.load_sequence(paths + paths[:28], 40)
    until(lambda: not spin.loader.busy)
    assert len(spin.loader.cache) == spin.loader.capacity
    spin.slider.setValue(50)
    until(lambda: not spin.loader.busy)
    assert spin.canvas._displayed_idx == 50 and len(spin.loader.cache) <= spin.loader.capacity
    spin.load_sequence(paths, 40)
    until(lambda: not spin.loader.busy)
    spin.slider.setValue(14)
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
    compare.frame_dial.setCurrentIndex(2)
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

    # Verify EXIF-transposed original dimensions are preserved alongside downscaled previews.
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> 300x200 stored becomes 200x300 displayed.
    exif_path = root / "exif_rot.jpg"
    Image.new("RGB", (300, 200), (10, 20, 30)).save(exif_path, format="JPEG", exif=exif)
    qimg = original(exif_path, 150)
    assert (qimg.text("orig_w"), qimg.text("orig_h")) == ("200", "300")
    assert qimg.width() == 100 and qimg.height() == 150

    # Verify annotation tab scrubs off the main thread, skips intermediate frames,
    # and keeps full-resolution coordinates while displaying downscaled previews.
    import types
    from PySide6.QtCore import QObject, QSettings, Signal

    class _FakeTaskManager(QObject):
        restore_finished = Signal(int, str)
        task_added = Signal(int)
        task_changed = Signal(int)
        task_removed = Signal(int)
        queue_changed = Signal()

        def __init__(self, parent=None, **kwargs):
            super().__init__(parent)
            self.tasks = {}
            self.has_active_tasks = False
            self.running_count = 0

        def can_restore(self, task_id):
            return False

        def device_summary(self):
            return "GPU: serial"

    fake_mod = types.ModuleType("core.task_manager")
    fake_mod.BatchTaskManager = _FakeTaskManager
    sys.modules["core.task_manager"] = fake_mod
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for fmt in (QSettings.Format.IniFormat, QSettings.Format.NativeFormat):
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(fmt, scope, str(root))

    from ui.main_window import MainWindow

    hi_dir = root / "highres"
    hi_dir.mkdir()
    for i in range(40):
        Image.new("RGB", (2400, 1800), (i * 5, 40, 80)).save(hi_dir / f"{i}.jpg", format="JPEG")

    calls.clear()
    gate.clear()
    # Block only frame 0.jpg while scrubbing to frame 30.jpg.
    def slow_decode_hi(path, limit):
        assert get_ident() != main_thread
        name = Path(path).name
        calls.append(name)
        if name == "0.jpg":
            gate.wait(3)
        return original(path, limit)

    preview_loader.decode_preview = slow_decode_hi
    win = MainWindow()
    win.show()
    win._load_sequence_preview(str(hi_dir))
    until(lambda: calls == ["0.jpg"])
    assert win.prompt_canvas._loading
    for i in range(1, 31):
        win.frame_dial.setCurrentIndex(i)
    gate.set()
    until(lambda: not win.prompt_loader.busy)
    assert win.frame_dial.currentIndex() == 30
    assert calls[1] == "30.jpg"
    assert len(calls) == 8  # 0.jpg + 30.jpg + 6 prefetched neighbors (skipped 23+ intermediate frames)
    assert not win.prompt_canvas._loading
    assert (win.prompt_canvas._orig_w, win.prompt_canvas._orig_h) == (2400, 1800)
    assert win.prompt_canvas._pixmap.width() <= 1600
    assert win.prompt_canvas._pixmap.height() <= 1600
    rect = win.prompt_canvas._compute_draw_rect()
    cx, cy = win.prompt_canvas._widget_to_image(rect.center(), rect)
    assert abs(cx - 1200.0) < 10.0 and abs(cy - 900.0) < 10.0
    # Verify cached viewport rendering and zoomed-in clipped rendering both paint cleanly.
    assert not win.prompt_canvas.grab().isNull()
    assert win.prompt_canvas._scaled_pixmap is not None
    win.prompt_canvas.set_zoom(4.0)
    assert not win.prompt_canvas.grab().isNull()
    win.close()
    win.deleteLater()
    until(lambda: not QThreadPool.globalInstance().activeThreadCount())
    QTest.qWait(20)

    # Verify default-on optical-flow preview interpolation for 24-frame and 36-frame sequences.
    from ui.preview_360_widget import interpolation_factor, interpolate_pair
    import numpy as np

    assert interpolation_factor(24) == 3  # 24 -> 72
    assert interpolation_factor(36) == 2  # 36 -> 72
    assert interpolation_factor(30) == 2  # 30 -> 60
    assert interpolation_factor(48) == 1
    assert interpolation_factor(72) == 1

    # Verify moving object on white background is accurately positioned by optical flow.
    a = np.full((120, 120, 3), 255, dtype=np.uint8)
    b = np.full((120, 120, 3), 255, dtype=np.uint8)
    a[40:80, 20:50] = (40, 80, 160)
    b[40:80, 50:80] = (40, 80, 160)
    mids = interpolate_pair(a, b, factor=3)
    assert len(mids) == 2
    # White border remains pure white, and midpoint 1/3 shifts block to ~30..60.
    assert mids[0].pixelColor(5, 5).red() == 255
    assert mids[0].pixelColor(45, 60).blue() > 120

    preview_loader.decode_preview = original
    spin24 = Preview360Widget()
    spin24.show()
    spin24.load_sequence(paths[:24], 64)
    assert spin24._interp_factor == 3 and spin24._virtual_count == 72
    assert spin24.slider.maximum() == 71
    until(lambda: not spin24.loader.busy and not spin24.interp_busy and len(spin24._interp_cache) == 48)
    # Check both regular interpolated frame (v=1) and wrap-around seam interpolated frame (v=71 between 23->0).
    spin24.slider.setValue(1)
    assert spin24.canvas._displayed_idx == 1 and spin24.frame_label.text() == "1 / 24"
    spin24.slider.setValue(71)
    assert spin24.canvas._displayed_idx == 71 and spin24.frame_label.text() == "24 / 24"
    assert not spin24.canvas.grab().isNull()
    spin24.load_sequence(paths[:36], 64)
    assert spin24._interp_factor == 2 and spin24._virtual_count == 72
    until(lambda: not spin24.loader.busy and not spin24.interp_busy and len(spin24._interp_cache) == 36)
    spin24.load_sequence([])
    assert not spin24._interp_cache and spin24._virtual_count == 0
    spin24.close()
    spin24.deleteLater()
    until(lambda: not QThreadPool.globalInstance().activeThreadCount())
    QTest.qWait(20)
    print("PASS: delayed reads, 72 frames, scrub, cache, play, task switch, errors, clear, close, async annotation, and optical-flow interpolation")
