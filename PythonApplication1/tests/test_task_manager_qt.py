"""Exercise queued Qt signal routing and 3-stage pipeline handoff without real models (optional dependencies)."""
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


class _DummyPrepared:
    def __init__(self, backup_dir=""):
        self.backup_dir = backup_dir
        self.cleaned = False

    def cleanup(self):
        self.cleaned = True


if QT_AVAILABLE:
    class FakePrepWorker(QThread):
        log_signal = Signal(str)
        progress_signal = Signal(int, str)
        prepared_signal = Signal(object)
        error_signal = Signal(str)
        cancelled_signal = Signal(str)
        instances = []

        def __init__(self, config, expected_files=None, parent=None):
            super().__init__(parent)
            self.config = config
            self.expected_files = expected_files
            self.backup_dir = ""
            self.release = Event()
            self.cancelled = False
            self.prepared = _DummyPrepared("backup_prep")
            self.instances.append(self)

        def cancel(self):
            self.cancelled = True
            self.release.set()

        def run(self):
            self.progress_signal.emit(15, "fake prep")
            self.release.wait(5)
            if self.cancelled:
                self.prepared.cleanup()
                self.cancelled_signal.emit("prep cancel")
            else:
                self.prepared_signal.emit(self.prepared)

    class FakeWorker(QThread):
        log_signal = Signal(str)
        progress_signal = Signal(int, str)
        gpu_released_signal = Signal()
        finished_signal = Signal(str, list)
        error_signal = Signal(str)
        cancelled_signal = Signal(str)
        instances = []

        def __init__(self, config, expected_files=None, device=None, prepared=None, profile=None, parent=None):
            super().__init__(parent)
            self.config = config
            self.expected_files = expected_files
            self.prepared = prepared
            self.profile = profile
            self.gpu_release = Event()
            self.write_release = Event()
            self.cancelled = False
            self.instances.append(self)

        def cancel(self):
            self.cancelled = True
            self.gpu_release.set()
            self.write_release.set()

        def run(self):
            self.log_signal.emit(self.config.input_dir)
            self.progress_signal.emit(50, "fake gpu")
            self.gpu_release.wait(5)
            self.gpu_released_signal.emit()
            if not self.cancelled:
                self.write_release.wait(5)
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
        FakePrepWorker.instances.clear()
        self.manager = BatchTaskManager(
            worker_factory=FakeWorker,
            prep_worker_factory=FakePrepWorker,
            device=torch.device("cuda", 0),
            stats_provider=lambda: GPUStats(3 * GIB, 4 * GIB),
        )

    def tearDown(self):
        self.manager.cancel_all(closing=True)
        for worker in list(self.manager._prep_workers.values()):
            worker.release.set()
        for worker in list(self.manager._workers.values()):
            worker.gpu_release.set()
            worker.write_release.set()
        self._until(lambda: self.manager.running_count == 0)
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

    def test_three_stage_pipeline_overlap(self):
        one, two, three = self._new("one"), self._new("two"), self._new("three")
        self.assertEqual(self.manager.tasks[one].status, "running")
        self.assertEqual(self.manager.tasks[two].status, "preparing")
        self.assertEqual(self.manager.tasks[three].status, "queued")
        # Finish Stage 1 prep for Task 2 while Task 1 holds GPU
        self.manager._prep_workers[two].release.set()
        self._until(lambda: two in self.manager._ready_prepared)
        # Task 1 releases GPU before Stage 3 finishes -> Task 2 grabs GPU immediately & Task 3 starts prep
        self.manager._workers[one].gpu_release.set()
        self._until(lambda: self.manager.tasks[two].status == "running")
        self.assertEqual(self.manager.tasks[three].status, "preparing")
        self.assertIsNotNone(self.manager._workers[two].prepared)
        # Complete Task 1 Stage 3 write
        self.manager._workers[one].write_release.set()
        self._until(lambda: self.manager.tasks[one].status == "completed" and one not in self.manager._workers)

    def test_queued_and_preparing_cancel_and_close(self):
        ids = [self._new(str(i)) for i in range(4)]
        self.assertEqual(self.manager.tasks[ids[3]].status, "queued")
        self.manager.cancel(ids[3])
        self.assertEqual(self.manager.tasks[ids[3]].status, "cancelled")
        self.manager.cancel_all(closing=True)
        self._until(lambda: self.manager.running_count == 0)
        self.assertTrue(all(self.manager.tasks[i].status == "cancelled" for i in ids))


if __name__ == "__main__":
    unittest.main()
