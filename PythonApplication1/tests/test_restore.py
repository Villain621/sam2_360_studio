import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from config import ProcessConfig
from core.restore import Replacement, digest, restore_images
from core.task_scheduler import TaskQueue


class RestoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.backup = self.root / "产品_备份"
        self.backup.mkdir()
        self.files = []
        for name in ("01.jpg", "02.jpg"):
            (self.backup / name).write_bytes(b"original")
            (self.root / name).write_bytes(b"processed")
            self.files.append(Replacement(name, digest(self.backup / name), digest(self.root / name)))

    def run_restore(self):
        restore_images(self.root, self.backup, self.files)

    def test_partial_and_unrelated_files(self):
        self.files.pop()
        self.run_restore()
        self.assertEqual((self.root / "01.jpg").read_bytes(), b"original")
        self.assertEqual((self.root / "02.jpg").read_bytes(), b"processed")
        self.assertTrue((self.backup / "01.jpg").exists())

    def test_manual_edit_blocks_batch(self):
        (self.root / "02.jpg").write_bytes(b"hand edit")
        with self.assertRaises(ValueError):
            self.run_restore()
        self.assertEqual((self.root / "01.jpg").read_bytes(), b"processed")
        self.assertEqual((self.root / "02.jpg").read_bytes(), b"hand edit")

    def test_bad_or_missing_backup(self):
        path = self.backup / "02.jpg"
        path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            self.run_restore()
        path.unlink()
        with self.assertRaises(ValueError):
            self.run_restore()
        self.assertEqual((self.root / "01.jpg").read_bytes(), b"processed")

    def test_rollback(self):
        replace = os.replace
        def fail_second(src, dst):
            if dst.name == "02.jpg":
                raise PermissionError("locked")
            replace(src, dst)
        with patch("core.restore.os.replace", fail_second), self.assertRaises(PermissionError):
            self.run_restore()
        for entry in self.files:
            self.assertEqual((self.root / entry.name).read_bytes(), b"processed")
        self.assertFalse(list(self.root.glob(".sam2-restore-*")))

    def test_conflicting_tasks(self):
        queue = TaskQueue()
        config = ProcessConfig(str(self.root))
        first = queue.submit(config)
        first.backup_dir = str(self.backup)
        first.replacements = tuple(self.files)
        for status in ("completed", "cancelled", "failed"):
            first.status = status
            self.assertTrue(queue.can_restore(first.id))
        first.status = "restoring"
        with self.assertRaises(ValueError):
            queue.submit(config)
        self.assertFalse(queue.remove(first.id))
        first.status = "completed"
        next_task = queue.submit(config)
        self.assertFalse(queue.can_restore(first.id))
        queue.mark_started(next_task)
        next_task.status = "completed"
        self.assertFalse(queue.can_restore(first.id))
