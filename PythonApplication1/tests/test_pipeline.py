"""Unit & Qt integration tests for the 3-stage CPU/GPU pipeline (no real torch/CUDA required)."""
import importlib
import os
import sys
import tempfile
import time
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from config import KeyframePrompt, ProcessConfig
from core.task_scheduler import GIB, GPUStats


def _load_pipeline_modules():
    """Import pipeline modules with an isolated torch stub when real PyTorch is not installed."""
    injected = False
    empty_cache_calls = []
    try:
        import torch  # noqa: F401
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError)
        device_cls = torch.device
    except ModuleNotFoundError:
        injected = True
        fake_torch = types.ModuleType("torch")

        class _OutOfMemoryError(RuntimeError):
            pass

        class _Device:
            def __init__(self, device_type="cpu", index=None):
                self.type = device_type
                self.index = index

            def __str__(self):
                return self.type

        class _Cuda:
            OutOfMemoryError = _OutOfMemoryError

            @staticmethod
            def is_available():
                return False

            @staticmethod
            def current_device():
                return 0

            @staticmethod
            def device(_dev):
                return nullcontext()

            @staticmethod
            def empty_cache():
                empty_cache_calls.append(1)

            @staticmethod
            def get_device_capability():
                return (8, 9)

        class _InferenceMode:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

            def __call__(self, fn):
                return fn

        fake_torch.device = _Device
        fake_torch.cuda = _Cuda
        fake_torch.backends = types.SimpleNamespace()
        fake_torch.inference_mode = _InferenceMode
        fake_torch.autocast = lambda **kwargs: nullcontext()
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float16 = "float16"
        sys.modules["torch"] = fake_torch
        oom_cls = _OutOfMemoryError
        device_cls = _Device

    try:
        vitmatte_mod = importlib.import_module("core.vitmatte_refiner")
        sam2_mod = importlib.import_module("core.sam2_tracker")
        worker_mod = importlib.import_module("core.worker")
        manager_mod = importlib.import_module("core.task_manager")
        return vitmatte_mod, sam2_mod, worker_mod, manager_mod, oom_cls, device_cls, empty_cache_calls
    finally:
        if injected:
            sys.modules.pop("torch", None)


_VITMATTE, _SAM2, _WORKER, _MANAGER, _OOM_CLS, _DEVICE_CLS, _EMPTY_CACHE_CALLS = _load_pipeline_modules()


class _FakeAlphaTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = arr.astype(np.float32)

    def __getitem__(self, item):
        return _FakeAlphaTensor(self._arr[item])

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeInputTensor:
    def __init__(self, items):
        self.items = items

    def to(self, _device):
        return self


class _FakeViTMatteProcessor:
    def __call__(self, images, trimaps, return_tensors="pt"):
        if not isinstance(images, list):
            images = [images]
        if not isinstance(trimaps, list):
            trimaps = [trimaps]
        return {
            "images": _FakeInputTensor(images),
            "trimaps": _FakeInputTensor(trimaps),
        }


class _FakeViTMatteModel:
    def __init__(self, fail_batch_gt: int = 0):
        self.fail_batch_gt = fail_batch_gt
        self.batch_sizes_seen = []

    def __call__(self, **inputs):
        trimaps = inputs["trimaps"].items
        bsz = len(trimaps)
        self.batch_sizes_seen.append(bsz)
        if self.fail_batch_gt > 0 and bsz > self.fail_batch_gt:
            raise _OOM_CLS("CUDA out of memory during batched tile inference")
        # Return deterministic alpha matching the trimap intensity (0..1)
        alphas = np.stack([np.asarray(t, dtype=np.float32) / 255.0 for t in trimaps], axis=0)
        return types.SimpleNamespace(alphas=_FakeAlphaTensor(alphas[:, None, :, :]))


class ViTMattePipelineTests(unittest.TestCase):
    def _sample_scene(self, h=640, w=640):
        rgb = np.full((h, w, 3), 128, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[40:600, 40:600] = 255
        return rgb, mask

    def test_minibatch_matches_single_tile_and_batches_requests(self):
        rgb, mask = self._sample_scene()
        refiner_single = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cpu"))
        refiner_single.processor = _FakeViTMatteProcessor()
        refiner_single.model = _FakeViTMatteModel()
        alpha_1 = refiner_single.refine(rgb, mask, tile_size=256, tile_overlap=64, batch_size=1)

        refiner_batch = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cpu"))
        refiner_batch.processor = _FakeViTMatteProcessor()
        model_b = _FakeViTMatteModel()
        refiner_batch.model = model_b
        alpha_4 = refiner_batch.refine(rgb, mask, tile_size=256, tile_overlap=64, batch_size=4)

        self.assertIsNotNone(alpha_1)
        self.assertIsNotNone(alpha_4)
        self.assertTrue(any(b > 1 for b in model_b.batch_sizes_seen))
        self.assertTrue(all(b <= 4 for b in model_b.batch_sizes_seen))
        np.testing.assert_allclose(alpha_4, alpha_1, atol=1e-5)

    def test_oom_automatically_halves_batch_size_and_recovers(self):
        rgb, mask = self._sample_scene()
        refiner = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cuda", 0))
        refiner.processor = _FakeViTMatteProcessor()
        # Reject batch_size > 1 with OOM; refiner must back off 4 -> 2 -> 1 and finish cleanly.
        model = _FakeViTMatteModel(fail_batch_gt=1)
        refiner.model = model
        logs = []
        refiner.log = logs.append

        alpha = refiner.refine(rgb, mask, tile_size=256, tile_overlap=64, batch_size=4)
        self.assertIsNotNone(alpha)
        self.assertEqual(alpha.shape, (640, 640))
        self.assertIn(4, model.batch_sizes_seen)
        self.assertIn(2, model.batch_sizes_seen)
        self.assertIn(1, model.batch_sizes_seen)
        self.assertTrue(any("批大小自动降为" in msg for msg in logs))

    def test_cancel_mid_tile_loop_returns_none_early(self):
        rgb, mask = self._sample_scene()
        refiner = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cpu"))
        refiner.processor = _FakeViTMatteProcessor()
        model = _FakeViTMatteModel()
        refiner.model = model

        calls = [0]

        def _cancel_after_first():
            calls[0] += 1
            return calls[0] > 1

        alpha = refiner.refine(
            rgb, mask, tile_size=256, tile_overlap=64, batch_size=1, is_cancelled_cb=_cancel_after_first
        )
        self.assertIsNone(alpha)
        self.assertLessEqual(len(model.batch_sizes_seen), 1)

    def test_unload_model_clears_references(self):
        refiner = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cuda", 0))
        refiner.processor = _FakeViTMatteProcessor()
        refiner.model = _FakeViTMatteModel()
        before = len(_EMPTY_CACHE_CALLS)
        refiner.unload_model()
        self.assertIsNone(refiner.model)
        self.assertIsNone(refiner.processor)
        if _VITMATTE.torch is not None and not hasattr(_VITMATTE.torch, "__file__"):
            self.assertGreater(len(_EMPTY_CACHE_CALLS), before)

    def test_cutout_mask_anchors_vitmatte_trimap_to_definite_background(self):
        rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[32:224, 32:224] = 255
        cutout = np.zeros((256, 256), dtype=bool)
        cutout[96:160, 96:160] = True
        mask[cutout] = 0

        refiner = _VITMATTE.ViTMatteRefiner(model_id="fake-vitmatte", device=_DEVICE_CLS("cpu"))
        refiner.processor = _FakeViTMatteProcessor()
        refiner.model = _FakeViTMatteModel()
        # Use large dilation_radius so without cutout anchoring, the entire hole would become unknown (128 -> ~0.5).
        alpha_with_cutout = refiner.refine(
            rgb, mask, dilation_radius=36, erosion_radius=4, tile_size=256, tile_overlap=32, batch_size=1, cutout_mask=cutout
        )
        alpha_without_cutout = refiner.refine(
            rgb, mask, dilation_radius=36, erosion_radius=4, tile_size=256, tile_overlap=32, batch_size=1, cutout_mask=None
        )
        self.assertIsNotNone(alpha_with_cutout)
        self.assertIsNotNone(alpha_without_cutout)
        # Center of the interior cutout must be anchored to definite background 0.0 when cutout_mask is passed.
        self.assertLess(float(alpha_with_cutout[128, 128]), 0.01)
        # Without cutout_mask, large dilate turns the hole center into unknown (~0.5).
        self.assertGreater(float(alpha_without_cutout[128, 128]), 0.4)

    def test_refine_mask_binary_preserves_cutout_holes_and_secondary_components(self):
        from core.image_processor import refine_mask_binary

        mask = np.zeros((200, 200), dtype=bool)
        # Primary object: 160x160 = 25600 px
        mask[20:180, 20:180] = True
        # Explicit tiny cutout hole: 6x6 = 36 px (< 0.2% of 25600 -> normally filled!)
        cutout = np.zeros((200, 200), dtype=bool)
        cutout[80:86, 80:86] = True
        mask[cutout] = False
        # Unmarked tiny glare pinhole: 4x4 = 16 px -> should still be filled!
        mask[120:124, 120:124] = False
        # Secondary small foreground part: 10x10 = 100 px (< 0.5% of 25600 -> dropped unless preserve_components=True)
        mask[4:14, 4:14] = True

        refined_multi = refine_mask_binary(
            mask,
            fill_small_holes=True,
            cutout_mask=cutout,
            preserve_components=True,
        )
        # Explicit cutout stays 0; glare pinhole is filled; secondary part is kept.
        self.assertEqual(int(refined_multi[83, 83]), 0)
        self.assertEqual(int(refined_multi[122, 122]), 255)
        self.assertEqual(int(refined_multi[9, 9]), 255)

        refined_single = refine_mask_binary(
            mask,
            fill_small_holes=True,
            cutout_mask=None,
            preserve_components=False,
        )
        # Legacy single-object mode fills unmarked small holes and drops tiny detached noise.
        self.assertEqual(int(refined_single[83, 83]), 255)
        self.assertEqual(int(refined_single[122, 122]), 255)
        self.assertEqual(int(refined_single[9, 9]), 0)


class SAM2PrepareHandoffTests(unittest.TestCase):
    def test_prepare_stream_handoff_and_cleanup_on_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i in range(4):
                p = Path(tmp) / f"f{i:02d}.png"
                Image.new("RGB", (80, 60), (40 + i * 20, 80, 120)).save(p)
                paths.append(p)
            cfg = ProcessConfig(
                input_dir=tmp,
                keyframe_prompts={0: KeyframePrompt(box=(10.0, 10.0, 70.0, 50.0))},
                enable_bidirectional=True,
                infer_max_size=128,
            )
            stream = _SAM2.SAM2SequenceTracker.prepare_stream(paths, cfg)
            self.assertIsNotNone(stream)
            stream_dir = Path(stream.temp_dir.name)
            self.assertTrue(stream_dir.is_dir())
            # 4 base frames + 1 closed-loop frame
            self.assertEqual(len(list(stream_dir.glob("*.jpg"))), 5)

            tracker = _SAM2.SAM2SequenceTracker(device=_DEVICE_CLS("cpu"))
            tracker.load_model = lambda _cfg: None
            # Cancel immediately inside track_sequence -> must still clean up prepared temp_dir!
            masks = tracker.track_sequence(
                paths, cfg, is_cancelled_cb=lambda: True, prepared=stream
            )
            self.assertEqual(masks, {})
            self.assertFalse(stream_dir.exists())


class QtPipelineOrchestrationTests(unittest.TestCase):
    def setUp(self):
        from PySide6.QtCore import QCoreApplication, QThread, Signal

        self.app = QCoreApplication.instance() or QCoreApplication([])
        self.tmp = tempfile.TemporaryDirectory()
        self.QThread = QThread
        self.Signal = Signal

        class _PrepStub(QThread):
            log_signal = Signal(str)
            progress_signal = Signal(int, str)
            prepared_signal = Signal(object)
            error_signal = Signal(str)
            cancelled_signal = Signal(str)

            def __init__(self, config, expected_files=None, parent=None):
                super().__init__(parent)
                self.config = config
                self.expected_files = expected_files
                self.backup_dir = str(Path(config.input_dir) / "_bk")
                self.release = Event()
                self.cancelled = False
                self._temp_dir = tempfile.TemporaryDirectory(prefix="test_prep_stream_")
                stream = _SAM2.PreparedStream(
                    temp_dir=self._temp_dir,
                    active_prompts={},
                    min_k=0,
                    use_closed_loop=True,
                    base_ring=[0],
                    orig_shapes=[(32, 32)],
                    scales=[1.0],
                    frame_bounds=[(0, 0, 32, 32)],
                    roi_bounds=None,
                )
                self.prepared = _WORKER.PreparedTask(
                    image_paths=[e.path for e in (expected_files or ())],
                    backup_dir=Path(self.backup_dir),
                    originals={},
                    stream=stream,
                )

            def cancel(self):
                self.cancelled = True
                self.release.set()

            def run(self):
                self.progress_signal.emit(15, "预备帧流")
                self.release.wait(5)
                if self.cancelled:
                    self.prepared.cleanup()
                    self.cancelled_signal.emit("已取消")
                else:
                    self.prepared_signal.emit(self.prepared)

        class _GpuStub(QThread):
            log_signal = Signal(str)
            progress_signal = Signal(int, str)
            gpu_released_signal = Signal()
            finished_signal = Signal(str, list)
            error_signal = Signal(str)
            cancelled_signal = Signal(str)

            def __init__(self, config, expected_files=None, device=None, prepared=None, profile=None, parent=None):
                super().__init__(parent)
                self.config = config
                self.expected_files = expected_files
                self.prepared = prepared
                self.profile = profile
                self.backup_dir = str(prepared.backup_dir) if prepared is not None else "bk"
                self.replacements = []
                self.gpu_release = Event()
                self.write_release = Event()
                self.cancelled = False

            def cancel(self):
                self.cancelled = True
                self.gpu_release.set()
                self.write_release.set()

            def run(self):
                if self.prepared is not None:
                    self.prepared.cleanup()
                self.progress_signal.emit(60, "GPU 推理")
                self.gpu_release.wait(5)
                self.gpu_released_signal.emit()
                if not self.cancelled:
                    self.write_release.wait(5)
                if self.cancelled:
                    self.cancelled_signal.emit("cancelled")
                else:
                    self.finished_signal.emit(self.backup_dir, [self.config.input_dir])

        self.manager = _MANAGER.BatchTaskManager(
            worker_factory=_GpuStub,
            prep_worker_factory=_PrepStub,
            device=_DEVICE_CLS("cuda", 0),
            stats_provider=lambda: GPUStats(3 * GIB, 4 * GIB),
        )

    def tearDown(self):
        self.manager.cancel_all(closing=True)
        for w in list(self.manager._prep_workers.values()):
            w.release.set()
        for w in list(self.manager._workers.values()):
            w.gpu_release.set()
            w.write_release.set()
        self._until(lambda: self.manager.running_count == 0)
        self.manager.deleteLater()
        self.app.processEvents()
        self.tmp.cleanup()

    def _until(self, predicate, seconds=3.0):
        limit = time.monotonic() + seconds
        while not predicate() and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(predicate())

    def _submit(self, name):
        folder = Path(self.tmp.name) / name
        folder.mkdir()
        Image.new("RGB", (32, 32), (80, 90, 100)).save(folder / "01.jpg")
        return self.manager.submit(ProcessConfig(str(folder)))

    def test_4gb_profile_locked_without_poll_timer(self):
        self.assertEqual(self.manager.profile.tier, "low")
        self.assertEqual(self.manager.profile.vitmatte_batch_size, 2)
        self.assertFalse(self.manager.profile.keep_sam2_resident)
        self.assertFalse(hasattr(self.manager, "_poll_timer"))
        self.assertIn("4.0 GiB", self.manager.device_summary(english=False))

    def test_early_gpu_handoff_and_stage1_lookahead(self):
        t1, t2, t3 = self._submit("p1"), self._submit("p2"), self._submit("p3")
        self.assertEqual(self.manager.tasks[t1].status, "running")
        self.assertEqual(self.manager.tasks[t2].status, "preparing")
        self.assertEqual(self.manager.tasks[t3].status, "queued")

        # Complete Stage 1 for t2 while t1 still owns the GPU
        self.manager._prep_workers[t2].release.set()
        self._until(lambda: t2 in self.manager._ready_prepared)
        self.assertEqual(self.manager.tasks[t2].status, "preparing")

        # t1 releases GPU while still flushing Stage 3 writes -> t2 starts GPU immediately, t3 starts Stage 1 prep!
        self.manager._workers[t1].gpu_release.set()
        self._until(lambda: self.manager.tasks[t2].status == "running")
        self.assertEqual(self.manager.tasks[t3].status, "preparing")
        self.assertIsNotNone(self.manager._workers[t2].prepared)
        self.assertIn(t1, self.manager._workers)  # t1 still finishing Stage 3 write in parallel!

        # Finish all three
        self.manager._workers[t1].write_release.set()
        self._until(lambda: self.manager.tasks[t1].status == "completed")
        self.manager._prep_workers[t3].release.set()
        self._until(lambda: t3 in self.manager._ready_prepared)
        self.manager._workers[t2].gpu_release.set()
        self.manager._workers[t2].write_release.set()
        self._until(lambda: self.manager.tasks[t3].status == "running")
        self.manager._workers[t3].gpu_release.set()
        self.manager._workers[t3].write_release.set()
        self._until(lambda: self.manager.tasks[t3].status == "completed" and self.manager.running_count == 0)

    def test_cancel_ready_prepared_task_cleans_temp_dir(self):
        t1, t2 = self._submit("c1"), self._submit("c2")
        self.manager._prep_workers[t2].release.set()
        self._until(lambda: t2 in self.manager._ready_prepared)
        temp_path = Path(self.manager._ready_prepared[t2].stream.temp_dir.name)
        self.assertTrue(temp_path.is_dir())

        self.manager.cancel(t2)
        self.assertEqual(self.manager.tasks[t2].status, "cancelled")
        self.assertNotIn(t2, self.manager._ready_prepared)
        self.assertFalse(temp_path.exists())
        # Can immediately remove cancelled pre-prepared task
        self.assertTrue(self.manager.remove(t2))


if __name__ == "__main__":
    unittest.main()
