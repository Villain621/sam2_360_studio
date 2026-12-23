"""Exercise queued Qt signal routing without running real models (optional dependencies)."""
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    import torch
    import cv2
    from PySide6.QtCore import QCoreApplication, QThread, Signal
    from core.task_manager import BatchTaskManager
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False

from config import ProcessConfig
from core.task_scheduler import GIB, GPUStats

if QT_AVAILABLE:
    class FakeWorker(QThread):
        log_signal = Signal(str)
        progress_signal = Signal(int, str)
        finished_signal = Signal(str, list)
        error_signal = Signal(str)
        cancelled_signal = Signal(str)
        instances = []

        def __init__(self, config, expected_files=None, device=None, parent=None):
            super().__init__(parent)
            self.config = config
            self.expected_files = expected_files
            self.release = Event()
            self.cancelled = False
            self.instances.append(self)

        def cancel(self):
            self.cancelled = True
            self.release.set()

        def run(self):
            self.log_signal.emit(self.config.input_dir)
            self.progress_signal.emit(50, "fake")
            self.release.wait(5)
            if self.cancelled:
                self.cancelled_signal.emit("cancel")
            else:
                self.finished_signal.emit("backup", [self.config.input_dir])


@unittest.skipUnless(QT_AVAILABLE, "Requires PySide6, torch and OpenCV (no CUDA/model needed).")
class QtManagerTests(unittest.TestCase):
    def setUp(self):
        self.app = QCoreApplication.instance() or QCoreApplication([])
        self.tmp = tempfile.TemporaryDirectory()
        FakeWorker.instances.clear()
        self.manager = BatchTaskManager(
            worker_factory=FakeWorker, device=torch.device("cuda", 0),
            stats_provider=lambda: GPUStats(24 * GIB, 24 * GIB),
        )

    def tearDown(self):
        self.manager.cancel_all(closing=True)
        # Explicitly let any fake worker go; remove all thread references safely.
        for worker in list(self.manager._workers.values()):
            worker.release.set()
        self._until(lambda: self.manager.running_count == 0)
        self.manager._poll_timer.stop()
        self.manager.deleteLater()
        self.app.processEvents()
        self.tmp.cleanup()

    def _until(self, predicate, seconds=3):
        limit = time.monotonic() + seconds
        while not predicate() and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(predicate())

    def _new(self, name):
        folder = Path(self.tmp.name) / name
        folder.mkdir()
        (folder / "frame.jpg").write_bytes(b"fake")
        return self.manager.submit(ProcessConfig(str(folder), model_id="sam2.1-hiera-tiny"))

    def test_two_workers_independent_progress_and_completion(self):
        one, two = self._new("one"), self._new("two")
        self.assertEqual(self.manager.running_count, 2)
        self._until(lambda: all(self.manager.tasks[i].progress == 50 for i in (one, two)))
        self.manager._workers[one].release.set()
        self._until(lambda: self.manager.tasks[one].status == "completed" and one not in self.manager._workers)
        self.assertEqual(self.manager.tasks[two].status, "running")
        self.assertTrue(self.manager.tasks[one].processed_paths[0].endswith("one"))
        self.manager.cancel(two)
        self._until(lambda: self.manager.tasks[two].status == "cancelled" and not self.manager.running_count)

    def test_queued_cancel_and_close(self):
        ids = [self._new(str(i)) for i in range(4)]
        self.assertEqual(self.manager.tasks[ids[3]].status, "queued")
        self.manager.cancel(ids[3])
        self.assertEqual(self.manager.tasks[ids[3]].status, "cancelled")
        self.manager.cancel_all(closing=True)
        self._until(lambda: self.manager.running_count == 0)
        self.assertTrue(all(self.manager.tasks[i].status == "cancelled" for i in ids))


if __name__ == "__main__":
    unittest.main()
