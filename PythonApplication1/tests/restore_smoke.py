"""Run standalone. Real worker, Qt manager, backup, preview and restore, fake inference."""
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PIL import Image
from PySide6.QtCore import QSettings, QStandardPaths, Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtTest import QTest
from PySide6.QtCore import QThreadPool

for module in ("torch", "cv2", "core.image_processor", "core.sam2_tracker", "core.vitmatte_refiner"):
    sys.modules[module] = MagicMock()
sys.modules["torch"].cuda.is_available.return_value = False
sys.modules["torch"].backends.mps.is_available.return_value = False
sys.modules["torch"].device.return_value = SimpleNamespace(type="cpu")
sys.modules["core.sam2_tracker"].SAM2SequenceTracker.return_value.track_sequence.return_value = {0: 1, 1: 1}
sys.modules["core.image_processor"].composite_white_background.side_effect = lambda **kw: 255 - kw["rgb"]
from ui.main_window import MainWindow
from ui.history_dialog import HistoryDialog
from config import ProcessConfig


def wait_for(condition):
    end = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < end, "timeout"
        QTest.qWait(10)


app = QApplication([])
with tempfile.TemporaryDirectory() as temp:
    for fmt in (QSettings.Format.IniFormat, QSettings.Format.NativeFormat):
        QSettings.setPath(fmt, QSettings.Scope.UserScope, temp)
    root = Path(temp).resolve() / "spin"
    root.mkdir()
    paths = [root / "1.jpg", root / "2.png"]
    for path in paths:
        Image.new("RGB", (40, 32), (20, 30, 40)).save(path)
    original = [p.read_bytes() for p in paths]
    def new_window():
        with patch.object(QStandardPaths, "writableLocation", return_value=temp):
            return MainWindow()
    window = new_window()
    window.show()
    window.input_dir_edit.setText(str(root))
    window._load_sequence_preview(str(root))
    manager = window._manager
    number = manager.submit(ProcessConfig(str(root), keep_original_size=True))
    task = manager.tasks[number]
    wait_for(lambda: not manager.has_active_tasks)
    assert task.status == "completed", list(task.logs)
    assert not hasattr(window, "restore_btn")
    dialog = HistoryDialog(manager, window)
    dialog.restoring.connect(window._clear_restoring_preview)
    assert dialog.single.isEnabled() and "spin" in dialog.details.toPlainText()
    window.task_view_btn.click()
    wait_for(lambda: window.preview_360_widget.canvas._pix is not None)
    wait_for(lambda: not window.preview_360_widget.loader.busy)
    with patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.No):
        dialog.single.click()
    assert all(p.read_bytes() != old for p, old in zip(paths, original))
    with patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.Yes):
        dialog.single.click()
    assert task.status == "restoring" and manager.has_active_tasks
    wait_for(lambda: task.status == "restored")
    wait_for(lambda: not dialog.busy)
    assert not dialog.single.isEnabled() and not window.task_view_btn.isEnabled()
    dialog.close()
    assert window.preview_360_widget.canvas._pix is None
    assert [p.read_bytes() for p in paths] == original
    assert all((Path(task.backup_dir) / p.name).exists() for p in paths)
    # Remove queue rows, then recreate the app window against the same journal.
    ids = []
    for name in ("product-a", "product-b", "product-c"):
        folder = root.parent / name / "spin"
        folder.mkdir(parents=True)
        for path, content in zip(paths, original):
            (folder / path.name).write_bytes(content)
        i = manager.submit(ProcessConfig(str(folder), keep_original_size=True))
        wait_for(lambda: not manager.has_active_tasks)
        ids.append(i)
        manager.remove(i)
    window.close()
    manager._poll_timer.stop()
    manager.history.db.close()
    window = new_window()
    window.show()
    manager = window._manager
    assert not manager.tasks
    dialog = HistoryDialog(manager, window, english=True)
    dialog.show()
    assert len(dialog.items) == 4 and dialog.visible_ids() == ids[::-1]
    assert "product-c" in dialog.details.toPlainText()
    dialog.select_all.click()
    assert dialog.checked() == ids[::-1]
    dialog.search.setText("product-b")
    assert dialog.checked() == [ids[1]]
    dialog.search.clear()
    changed = root.parent / "product-b" / "spin" / "1.jpg"
    changed.write_bytes(b"manual edit")
    with patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.Yes):
        dialog.batch.click()
    assert dialog.busy
    dialog.reject()
    assert dialog.isVisible()
    wait_for(lambda: not dialog.busy)
    assert len(dialog.failures) == 1 and dialog.visible_ids() == [ids[1]]
    assert changed.read_bytes() == b"manual edit"
    for name in ("product-a", "product-c"):
        assert [(root.parent / name / "spin" / p.name).read_bytes() for p in paths] == original
    assert not manager.tasks
    assert "还原失败" in manager.history.log(ids[1])
    dialog.close()
    window.close()
    manager.history.db.close()
    QThreadPool.globalInstance().waitForDone()
    print("PASS: single undo, restart, filter, batch undo with isolated failure, persistent logs")
