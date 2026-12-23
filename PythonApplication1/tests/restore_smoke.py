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
from PySide6.QtCore import QSettings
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
    window = MainWindow()
    window.show()
    window.input_dir_edit.setText(str(root))
    window._load_sequence_preview(str(root))
    manager = window._manager
    number = manager.submit(ProcessConfig(str(root), keep_original_size=True))
    task = manager.tasks[number]
    wait_for(lambda: not manager.has_active_tasks)
    assert task.status == "completed", list(task.logs)
    assert window.restore_btn.isEnabled()
    window.task_view_btn.click()
    wait_for(lambda: window.preview_360_widget.canvas._pix is not None)
    wait_for(lambda: not window.preview_360_widget.loader.busy)
    with patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.No):
        window.restore_btn.click()
    assert all(p.read_bytes() != old for p, old in zip(paths, original))
    with patch.object(QMessageBox, "exec", return_value=QMessageBox.StandardButton.Yes):
        window.restore_btn.click()
    assert task.status == "restoring" and manager.has_active_tasks
    wait_for(lambda: task.status == "restored")
    assert not window.restore_btn.isEnabled() and not window.task_view_btn.isEnabled()
    assert window.preview_360_widget.canvas._pix is None
    assert [p.read_bytes() for p in paths] == original
    assert all((Path(task.backup_dir) / p.name).exists() for p in paths)
    window.close()
    QThreadPool.globalInstance().waitForDone()
    print("PASS: worker, backup, preview, decline, confirm, byte-identical restore and invalidation")
