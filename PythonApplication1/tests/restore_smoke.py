"""Standalone smoke test for manual backup folder restoration (no SQLite)."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PIL import Image
from PySide6.QtWidgets import QApplication, QMessageBox

from ui.restore_dialog import RestoreDialog

app = QApplication([])
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp).resolve() / "spin"
    backup = root / "backup_original_20261223_000000"
    backup.mkdir(parents=True)
    orig_img = Image.new("RGB", (40, 32), (20, 30, 40))
    proc_img = Image.new("RGB", (40, 32), (255, 255, 255))
    for name in ("1.jpg", "2.png"):
        orig_img.save(backup / name)
        proc_img.save(root / name)
    orig_bytes = [(backup / n).read_bytes() for n in ("1.jpg", "2.png")]
    proc_bytes = [(root / n).read_bytes() for n in ("1.jpg", "2.png")]

    dialog = RestoreDialog(str(root))
    assert dialog.list_widget.count() == 1
    assert dialog.restore_btn.isEnabled()

    restored_dirs = []
    dialog.restored.connect(restored_dirs.append)

    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        dialog.restore_btn.click()
    assert [(root / n).read_bytes() for n in ("1.jpg", "2.png")] == proc_bytes
    assert backup.exists()

    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), \
         patch.object(QMessageBox, "information"):
        dialog.restore_btn.click()
    assert [(root / n).read_bytes() for n in ("1.jpg", "2.png")] == orig_bytes
    assert not backup.exists()
    assert restored_dirs == [str(root)]

    # Active folder guard blocks overwriting while a task uses the folder.
    backup.mkdir()
    for n in ("1.jpg", "2.png"):
        orig_img.save(backup / n)
    blocked = RestoreDialog(str(root), active_dirs=[str(root)])
    with patch.object(QMessageBox, "warning") as warn:
        blocked.restore_btn.click()
        assert warn.called
    assert backup.exists()
    print("PASS: manual backup listing, cancel, restore deletes backup, active-folder guard")
