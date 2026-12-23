import tempfile
import unittest
from pathlib import Path

from config import ProcessConfig
from core.history import History
from core.restore import Replacement
from core.task_scheduler import TaskQueue


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "产品" / "spin"
        self.folder.mkdir(parents=True)
        (self.folder / "1.png").write_bytes(b"image")
        self.db_path = self.root / "history.sqlite3"
        self.journal = History(self.db_path)
        self.addCleanup(self.journal.db.close)

    def record(self, status):
        task = TaskQueue().submit(ProcessConfig(str(self.folder)))
        task.id = self.journal.register(task)
        self.journal.started(task)
        task.status = status
        task.stage = "写入"
        task.backup_dir = str(self.folder / "bak")
        task.replacements = (Replacement("1.png", b"a"*32, b"b"*32),)
        task.logs.append("第一帧已保存")
        self.journal.save(task)
        return task

    def test_reopen_partial_task(self):
        for status in ("failed", "cancelled"):
            task = self.record(status)
            other = History(self.db_path)
            self.addCleanup(other.db.close)
            loaded = other.load(task.id)
            self.assertEqual(loaded.replacements, task.replacements)
            self.assertEqual(loaded.logs, task.logs)
            self.assertEqual(loaded.backup_dir, task.backup_dir)
            self.assertEqual(loaded.status, status)

    def test_stale_record_never_revived(self):
        old = self.record("completed")
        latest = self.record("completed")
        self.journal.save(old)
        self.assertGreater(latest.id, old.id)
        with self.assertRaises(ValueError):
            self.journal.load(old.id)
        latest.status = "restored"
        latest.results_valid = False
        self.journal.save(latest)
        with self.assertRaises(ValueError):
            self.journal.load(latest.id)
        self.assertEqual([r["id"] for r in self.journal.rows()], [latest.id, old.id])

    def test_no_writes_and_corrupt_manifest(self):
        task = self.record("failed")
        task.replacements = ()
        self.journal.save(task)
        with self.assertRaises(ValueError):
            self.journal.load(task.id)
        task.replacements = (Replacement("1.png", b"a"*32, b"b"*32),)*2
        self.journal.save(task)
        with self.assertRaises(ValueError):
            self.journal.load(task.id)
