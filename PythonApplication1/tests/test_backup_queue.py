import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from config import ProcessConfig
from core.file_manager import backup_name, create_timestamp_backup
from core.task_scheduler import GIB, GPUStats, TaskQueue, task_display_names


class BackupQueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = TaskQueue()

    def folder(self, path):
        folder = self.root / path
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "01.jpg").write_bytes(b"original")
        return folder

    def add(self, path):
        return self.queue.submit(ProcessConfig(str(self.folder(path))))

    def test_suffix_and_rerun(self):
        a = self.add("east/A/spin")
        b = self.add("west/A/spin")
        c = self.add("B/spin")
        d = self.add("other")
        self.assertEqual(task_display_names([a]), {a.id: "spin"})
        self.assertEqual(task_display_names([a, b, c, d]), {
            a.id: "east / A / spin", b.id: "west / A / spin",
            c.id: "B / spin", d.id: "other",
        })
        a.status = "completed"
        rerun = self.add("east/A/spin")
        self.assertEqual(task_display_names([a, rerun]), {a.id: "spin", rerun.id: "spin"})

    def test_templates(self):
        folder = self.folder("产品A/spin")
        now = datetime(2026, 12, 23, 9, 8, 7)
        self.assertEqual(backup_name(folder, now=now), "backup_original_20261223_090807")
        self.assertEqual(backup_name(folder, "{parent}_{folder}_{date}_{time}", now),
                         "产品A_spin_20261223_090807")
        self.assertEqual(backup_name(folder, "CON.txt"), "_CON.txt")
        self.assertLessEqual(len(backup_name(folder, "中"*255).encode()), 230)
        for invalid in ("..", "", "{bad}", "{folder.__class__}", "{parent"):
            with self.assertRaises(ValueError):
                self.queue.submit(ProcessConfig(str(folder), backup_template=invalid))

    def test_backup_never_overwrites_or_escapes(self):
        folder = self.folder("ITEM-10001/spin")
        src = folder / "01.jpg"
        template = "{parent}_backup"
        a = create_timestamp_backup(folder, [src], template)
        src.write_bytes(b"new")
        b = create_timestamp_backup(folder, [src], template)
        self.assertEqual(a.name, "ITEM-10001_backup")
        self.assertEqual(b.name, "ITEM-10001_backup_2")
        self.assertEqual((a / src.name).read_bytes(), b"original")
        self.assertEqual((b / src.name).read_bytes(), b"new")
        c = create_timestamp_backup(folder, [src], "../bad:name?")
        self.assertEqual(c.resolve().parent, folder.resolve())
        self.assertNotIn(":", c.name)

    def test_template_frozen(self):
        cfg = ProcessConfig(str(self.folder("A/spin")), backup_template="{parent}")
        task = self.queue.submit(cfg)
        cfg.backup_template = "changed"
        self.assertEqual(task.config.backup_template, "{parent}")

    def test_4gb_desktop_usage_and_next_task(self):
        a, b = self.add("A/spin"), self.add("B/spin")
        stats = GPUStats(2*GIB, 4*GIB)
        task, reason = self.queue.next_task([], "cuda", stats)
        self.assertIs(task, a)
        self.assertIn("独占", reason)
        self.queue.mark_started(a)
        self.assertIsNone(self.queue.next_task([a.id], "cuda", stats)[0])
        a.status = "completed"
        self.assertIs(self.queue.next_task([], "cuda", stats)[0], b)
