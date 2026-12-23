"""No CUDA, PyTorch or Qt required; run with python -m unittest discover -s tests -v."""
import tempfile
import unittest
from pathlib import Path

from config import KeyframePrompt, ProcessConfig
from core.task_scheduler import GIB, GPUStats, TaskQueue, capture_sequence, validate_sequence


class TaskQueueTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.queue = TaskQueue()
        self.folders = []
        for name in ("one", "two", "three", "four"):
            path = self.root / name
            path.mkdir()
            (path / "frame1.jpg").write_bytes(b"first")
            (path / "frame2.jpg").write_bytes(b"second")
            self.folders.append(path)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, index, model="tiny", **kwargs):
        cfg = ProcessConfig(str(self.folders[index]), model_id=f"facebook/sam2.1-hiera-{model}", **kwargs)
        return self.queue.submit(cfg)

    def test_snapshot_isolated(self):
        cfg = ProcessConfig(str(self.folders[0]), keyframe_prompts={0: KeyframePrompt([(1, 2)], [1])})
        task = self.queue.submit(cfg)
        cfg.keyframe_prompts[0].points.append((3, 4))
        cfg.target_width = 333
        self.assertEqual(task.config.keyframe_prompts[0].points, [(1, 2)])
        self.assertEqual(task.config.target_width, 1600)

    def test_same_directory_rejected_even_when_running(self):
        task = self.add(0)
        with self.assertRaises(ValueError):
            self.add(0)
        self.queue.mark_started(task)
        with self.assertRaises(ValueError):
            self.add(0)
        task.status = "completed"
        next_task = self.add(0)
        self.assertTrue(task.results_valid)
        self.queue.mark_started(next_task)
        self.assertFalse(task.results_valid)

    def test_file_change_before_start(self):
        before = capture_sequence(str(self.folders[0]))
        (self.folders[0] / "frame2.jpg").write_bytes(b"changed content")
        with self.assertRaises(RuntimeError):
            validate_sequence(str(self.folders[0]), before)
        with self.assertRaises(ValueError):
            self.queue.submit(ProcessConfig(str(self.folders[0])), expected=before)

    def test_24gb_can_admit_three_small_tasks(self):
        tasks = [self.add(i) for i in range(4)]
        running = []
        for i in range(3):
            # Simulate up to 4 GiB of actual allocation/reservation per job.
            stats = GPUStats((24 - 4*i)*GIB, 24*GIB, 4*i*GIB, 3*i*GIB)
            task, _ = self.queue.next_task(running, "cuda", stats)
            self.assertEqual(task.id, tasks[i].id)
            self.queue.mark_started(task)
            running.append(task.id)
        task, reason = self.queue.next_task(running, "cuda", GPUStats(12*GIB, 24*GIB, 12*GIB, 9*GIB))
        self.assertIsNone(task)
        self.assertIn("上限", reason)

    def test_large_tasks_wait_on_8gb(self):
        first = self.add(0, model="large")
        second = self.add(1, model="large")
        task, _ = self.queue.next_task([], "cuda", GPUStats(8*GIB, 8*GIB))
        self.assertEqual(task.id, first.id)
        self.queue.mark_started(first)
        task, _ = self.queue.next_task([first.id], "cuda", GPUStats(3*GIB, 8*GIB, 5*GIB, 4*GIB))
        self.assertIsNone(task)
        first.status = "completed"
        task, _ = self.queue.next_task([], "cuda", GPUStats(8*GIB, 8*GIB))
        self.assertEqual(task.id, second.id)

    def test_external_memory_usage_blocks_additional_job(self):
        first, second = self.add(0), self.add(1)
        self.queue.mark_started(first)
        task, _ = self.queue.next_task([first.id], "cuda", GPUStats(3*GIB, 16*GIB, 4*GIB, 3*GIB))
        self.assertIsNone(task)
        self.assertEqual(second.status, "queued")

    def test_oversize_is_exclusive(self):
        first, second = self.add(0, "large"), self.add(1, "large")
        task, reason = self.queue.next_task([], "cuda", GPUStats(4*GIB, 4*GIB))
        self.assertEqual(task.id, first.id)
        self.assertIn("独占", reason)
        self.queue.mark_started(task)
        task, _ = self.queue.next_task([first.id], "cuda", GPUStats(0, 4*GIB, 4*GIB, 3*GIB))
        self.assertIsNone(task)
        self.assertEqual(second.status, "queued")

    def test_oom_and_unknown_metrics_are_serial(self):
        first, second = self.add(0), self.add(1)
        self.queue.mark_started(first)
        self.assertIsNone(self.queue.next_task([first.id], "cuda", None)[0])
        self.queue.serial_after_oom = True
        self.assertIsNone(self.queue.next_task([first.id], "cuda", GPUStats(24*GIB, 24*GIB))[0])
        self.assertIsNone(self.queue.next_task([first.id], "cpu", None)[0])
        first.status = "failed"
        self.assertEqual(self.queue.next_task([], "cuda", None)[0].id, second.id)

    def test_cancelled_and_completed_skipped(self):
        first, second = self.add(0), self.add(1)
        first.status = "cancelled"
        self.assertEqual(self.queue.next_task([], "cpu", None)[0].id, second.id)
        self.assertTrue(self.queue.remove(first.id))
        self.assertFalse(self.queue.remove(second.id))


if __name__ == "__main__":
    unittest.main()
