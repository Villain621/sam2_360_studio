"""Unit tests for 360-degree closed-loop SAM 2 tracking, circular ROI, and weighted fusion."""
import importlib
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _import_sam2_tracker():
    """Import core.sam2_tracker with a temporary torch stub when torch is not installed."""
    injected = False
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        injected = True
        fake_torch = types.ModuleType("torch")

        class _Device:
            def __init__(self, device_type="cpu", index=None):
                self.type = device_type
                self.index = index

            def __str__(self):
                return self.type

        class _Cuda:
            @staticmethod
            def is_available():
                return False

            @staticmethod
            def empty_cache():
                pass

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
        sys.modules["torch"] = fake_torch

    try:
        return importlib.import_module("core.sam2_tracker")
    finally:
        if injected:
            sys.modules.pop("torch", None)


sam2_tracker = _import_sam2_tracker()
from config import KeyframePrompt, ProcessConfig


class _FakeLogitTensor:
    def __init__(self, array: np.ndarray):
        self._array = array

    def squeeze(self):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakePredictor:
    """Records stream JPEGs, prompt injections, and pass directions, returning synthetic logits."""

    def __init__(self, fwd_fn, rev_fn):
        self.fwd_fn = fwd_fn
        self.rev_fn = rev_fn
        self.stream_files = []
        self.stream_pixels = []
        self.prompts = []
        self.passes = []
        self.reset_called = False

    def init_state(self, video_path: str, offload_video_to_cpu: bool = True):
        jpgs = sorted(Path(video_path).glob("*.jpg"))
        self.stream_files = [p.name for p in jpgs]
        self.stream_pixels = [np.array(Image.open(p), dtype=np.uint8) for p in jpgs]
        return {"n": len(jpgs)}

    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx: int,
        obj_id: int,
        points=None,
        labels=None,
        box=None,
        clear_old_points: bool = True,
    ):
        self.prompts.append((frame_idx, points, labels, box))

    def propagate_in_video(self, inference_state, start_frame_idx: int, reverse: bool = False):
        self.passes.append((start_frame_idx, reverse))
        n = inference_state["n"]
        indices = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
        fn = self.rev_fn if reverse else self.fwd_fn
        for idx in indices:
            h, w = self.stream_pixels[idx].shape[:2]
            logits = fn(idx, h, w)
            yield idx, [1], [_FakeLogitTensor(logits)]

    def reset_state(self, inference_state):
        self.reset_called = True


class ClosedLoopTrackerTests(unittest.TestCase):
    def test_circular_roi_interpolates_across_wrap_around(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(24):
                p = root / f"{i:02d}.png"
                Image.new("RGB", (400, 300), (i * 10, 0, 0)).save(p)
                paths.append(p)
            prompts = {
                5: KeyframePrompt(box=(80.0, 100.0, 160.0, 180.0)),   # center (120, 140)
                17: KeyframePrompt(box=(200.0, 100.0, 280.0, 180.0)), # center (240, 140)
            }
            bounds = sam2_tracker.SAM2SequenceTracker._build_roi_bounds(
                paths, prompts, margin_ratio=0.25
            )
            self.assertEqual(len(bounds), 24)
            centers_x = [(x1 + x2) * 0.5 for x1, _, x2, _ in bounds]
            self.assertAlmostEqual(centers_x[5], 120.0, delta=1.0)
            self.assertAlmostEqual(centers_x[11], 180.0, delta=1.0)
            self.assertAlmostEqual(centers_x[17], 240.0, delta=1.0)
            # Wrap-around arc 17 -> 23 -> 0 -> 5 has span 12:
            # frame 23 is 6/12 = halfway (180), frame 0 is 7/12 (170), frame 4 is 11/12 (130).
            self.assertAlmostEqual(centers_x[23], 180.0, delta=1.0)
            self.assertAlmostEqual(centers_x[0], 170.0, delta=1.0)
            self.assertAlmostEqual(centers_x[4], 130.0, delta=1.0)

    def test_circular_roi_respects_exif_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rot.jpg"
            exif = Image.Exif()
            exif[274] = 6  # 90 CW: stored 400x200 -> displayed 200x400
            Image.new("RGB", (400, 200), (50, 60, 70)).save(p, format="JPEG", exif=exif)
            prompts = {0: KeyframePrompt(box=(40.0, 250.0, 140.0, 350.0))}
            bounds = sam2_tracker.SAM2SequenceTracker._build_roi_bounds(
                [p], prompts, margin_ratio=0.1
            )
            x1, y1, x2, y2 = bounds[0]
            self.assertLessEqual(x2, 200)
            self.assertLessEqual(y2, 400)
            self.assertGreater(y2, 300)

    def test_fusion_weights(self):
        fw = sam2_tracker.SAM2SequenceTracker._fusion_weights
        # Prompt positions [0, 12, 24]
        self.assertEqual(fw(0, [0, 12, 24]), (1.0, 0.0))
        self.assertEqual(fw(12, [0, 12, 24]), (1.0, 0.0))
        w_f, w_r = fw(1, [0, 12, 24])
        self.assertAlmostEqual(w_f, 11.0 / 12.0)
        self.assertAlmostEqual(w_r, 1.0 / 12.0)
        self.assertEqual(fw(6, [0, 12, 24]), (0.5, 0.5))
        w_f, w_r = fw(23, [0, 12, 24])
        self.assertAlmostEqual(w_f, 1.0 / 12.0)
        self.assertAlmostEqual(w_r, 11.0 / 12.0)

    def test_closed_loop_single_keyframe_heals_last_frame_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(6):
                p = root / f"{i}.png"
                Image.new("RGB", (64, 64), (i * 40, 20, 20)).save(p)
                paths.append(p)

            # Forward drifts negative by stream_idx=5, while reverse from stream_idx=6 stays strongly positive.
            def fwd(idx, h, w):
                val = -4.0 if idx == 5 else 4.0
                return np.full((h, w), val, dtype=np.float32)

            def rev(idx, h, w):
                return np.full((h, w), 4.0, dtype=np.float32)

            tracker = sam2_tracker.SAM2SequenceTracker(device=sam2_tracker.torch.device("cpu"))
            predictor = _FakePredictor(fwd, rev)
            tracker.predictor = predictor
            tracker.load_model = lambda cfg: None

            cfg = ProcessConfig(
                input_dir=str(root),
                keyframe_prompts={0: KeyframePrompt(points=[(32.0, 32.0)], labels=[1])},
                enable_bidirectional=True,
                infer_max_size=64,
            )
            masks = tracker.track_sequence(paths, cfg)

            self.assertEqual(len(predictor.stream_files), 7)
            self.assertTrue(np.array_equal(predictor.stream_pixels[0], predictor.stream_pixels[6]))
            self.assertEqual([p[0] for p in predictor.prompts], [0, 6])
            self.assertEqual(predictor.passes, [(0, False), (6, True)])
            # Frame 5 gets 1/6 * (-4) + 5/6 * (+4) = +2.67 > 0 -> fully recovered!
            self.assertEqual(sorted(masks.keys()), [0, 1, 2, 3, 4, 5])
            self.assertTrue(masks[5].all())

    def test_closed_loop_non_zero_min_keyframe_covers_frame_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(6):
                p = root / f"{i}.png"
                Image.new("RGB", (48, 48), (i * 40, 10, 10)).save(p)
                paths.append(p)

            # Prompts at orig frames 2 and 5 -> stream order [2, 3, 4, 5, 0, 1, 2].
            # Orig frame 0 is at stream_idx = 4 (distance 1 from prompt at s=3, distance 2 from prompt at s=6).
            # Make forward positive (+6) and reverse mildly negative (-3) at s=4:
            # weighted = (2/3)*6 + (1/3)*(-3) = +3.0 > 0 -> frame 0 is True!
            def fwd(idx, h, w):
                val = 6.0 if idx == 4 else 2.0
                return np.full((h, w), val, dtype=np.float32)

            def rev(idx, h, w):
                val = -3.0 if idx == 4 else 2.0
                return np.full((h, w), val, dtype=np.float32)

            tracker = sam2_tracker.SAM2SequenceTracker(device=sam2_tracker.torch.device("cpu"))
            predictor = _FakePredictor(fwd, rev)
            tracker.predictor = predictor
            tracker.load_model = lambda cfg: None

            cfg = ProcessConfig(
                input_dir=str(root),
                keyframe_prompts={
                    2: KeyframePrompt(points=[(24.0, 24.0)], labels=[1]),
                    5: KeyframePrompt(points=[(24.0, 24.0)], labels=[1]),
                },
                enable_bidirectional=True,
                infer_max_size=48,
            )
            masks = tracker.track_sequence(paths, cfg)

            self.assertEqual([p[0] for p in predictor.prompts], [0, 3, 6])
            # Stream pixel 0 must correspond to orig frame 2 (red ~80), pixel 4 to orig frame 0 (red ~0).
            self.assertGreater(int(predictor.stream_pixels[0][24, 24, 0]), 60)
            self.assertLess(int(predictor.stream_pixels[4][24, 24, 0]), 20)
            self.assertEqual(sorted(masks.keys()), [0, 1, 2, 3, 4, 5])
            self.assertTrue(masks[0].all())

    def test_unidirectional_shifted_ring_and_single_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(4):
                p = root / f"{i}.png"
                Image.new("RGB", (32, 32), (i * 50, 0, 0)).save(p)
                paths.append(p)

            tracker = sam2_tracker.SAM2SequenceTracker(device=sam2_tracker.torch.device("cpu"))
            pred = _FakePredictor(
                lambda idx, h, w: np.full((h, w), 3.0, dtype=np.float32),
                lambda idx, h, w: np.full((h, w), -3.0, dtype=np.float32),
            )
            tracker.predictor = pred
            tracker.load_model = lambda cfg: None

            cfg = ProcessConfig(
                input_dir=str(root),
                keyframe_prompts={2: KeyframePrompt(points=[(16.0, 16.0)], labels=[1])},
                enable_bidirectional=False,
                infer_max_size=32,
            )
            masks = tracker.track_sequence(paths, cfg)
            self.assertEqual(len(pred.stream_files), 4)
            self.assertEqual(pred.passes, [(0, False)])
            self.assertEqual(sorted(masks.keys()), [0, 1, 2, 3])

            # Single-frame sequence should not append a duplicate loop frame.
            pred_single = _FakePredictor(
                lambda idx, h, w: np.full((h, w), 3.0, dtype=np.float32),
                lambda idx, h, w: np.full((h, w), 3.0, dtype=np.float32),
            )
            tracker.predictor = pred_single
            cfg_single = ProcessConfig(input_dir=str(root), enable_bidirectional=True, infer_max_size=32)
            masks_single = tracker.track_sequence(paths[:1], cfg_single)
            self.assertEqual(len(pred_single.stream_files), 1)
            self.assertEqual(pred_single.passes, [(0, False)])
            self.assertEqual(list(masks_single.keys()), [0])

    def test_multi_object_foreground_union_and_dummy_logit_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(6):
                p = root / f"{i}.png"
                Image.new("RGB", (64, 64), (i * 30, 20, 20)).save(p)
                paths.append(p)

            class _MultiObjPredictor(_FakePredictor):
                def __init__(self):
                    super().__init__(None, None)
                    self.obj_prompts = []

                def add_new_points_or_box(
                    self, inference_state, frame_idx, obj_id, points=None, labels=None, box=None, clear_old_points=True
                ):
                    self.obj_prompts.append((frame_idx, obj_id, points, labels, box))

                def propagate_in_video(self, inference_state, start_frame_idx, reverse=False):
                    self.passes.append((start_frame_idx, reverse))
                    n = inference_state["n"]
                    indices = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
                    for idx in indices:
                        h, w = self.stream_pixels[idx].shape[:2]
                        # obj_id=1 occupies left strip x < 20 on all frames
                        l1 = np.full((h, w), -5.0, dtype=np.float32)
                        l1[:, :20] = 5.0
                        # obj_id=2 is prompted only at stream_idx=3:
                        # SAM 2 forward pass emits dummy -1024 logits for idx < 3; reverse covers idx <= 3 cleanly.
                        if not reverse and idx < 3:
                            l2 = np.full((h, w), -1024.0, dtype=np.float32)
                        else:
                            l2 = np.full((h, w), -5.0, dtype=np.float32)
                            l2[:, 44:] = 5.0
                        yield idx, [1, 2], [_FakeLogitTensor(l1), _FakeLogitTensor(l2)]

            tracker = sam2_tracker.SAM2SequenceTracker(device=sam2_tracker.torch.device("cpu"))
            pred = _MultiObjPredictor()
            tracker.predictor = pred
            tracker.load_model = lambda cfg: None

            cfg = ProcessConfig(
                input_dir=str(root),
                object_prompts={
                    1: {0: KeyframePrompt(box=(0.0, 0.0, 20.0, 64.0))},
                    2: {3: KeyframePrompt(box=(44.0, 0.0, 64.0, 64.0))},
                },
                object_roles={1: "foreground", 2: "foreground"},
                enable_bidirectional=True,
                infer_max_size=64,
            )
            masks = tracker.track_sequence(paths, cfg)
            self.assertEqual(sorted(masks.keys()), [0, 1, 2, 3, 4, 5])
            # obj_id=1 closed-loop wraps at 0 and 6; obj_id=2 only registered at stream_idx=3.
            self.assertEqual([(f, o) for f, o, *_ in pred.obj_prompts], [(0, 1), (6, 1), (3, 2)])
            for i in range(6):
                # Both left (obj 1) and right (obj 2) objects present on every frame despite -1024 forward dummy logits!
                self.assertTrue(bool(masks[i][32, 10]), f"frame {i} missing obj 1")
                self.assertTrue(bool(masks[i][32, 54]), f"frame {i} missing obj 2")
                self.assertFalse(bool(masks[i][32, 32]), f"frame {i} center should stay background")

    def test_interior_cutout_reverse_extraction_and_cutout_masks_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for i in range(4):
                p = root / f"{i}.png"
                Image.new("RGB", (64, 64), (50, 50, 50)).save(p)
                paths.append(p)

            class _CutoutPredictor(_FakePredictor):
                def __init__(self):
                    super().__init__(None, None)

                def add_new_points_or_box(
                    self, inference_state, frame_idx, obj_id, points=None, labels=None, box=None, clear_old_points=True
                ):
                    self.prompts.append((frame_idx, obj_id))

                def propagate_in_video(self, inference_state, start_frame_idx, reverse=False):
                    n = inference_state["n"]
                    indices = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, n)
                    for idx in indices:
                        h, w = self.stream_pixels[idx].shape[:2]
                        fg = np.full((h, w), -5.0, dtype=np.float32)
                        fg[8:56, 8:56] = 5.0
                        cutout = np.full((h, w), -6.0, dtype=np.float32)
                        cutout[24:40, 24:40] = 6.0
                        yield idx, [1, 2], [_FakeLogitTensor(fg), _FakeLogitTensor(cutout)]

            tracker = sam2_tracker.SAM2SequenceTracker(device=sam2_tracker.torch.device("cpu"))
            tracker.predictor = _CutoutPredictor()
            tracker.load_model = lambda cfg: None

            cfg = ProcessConfig(
                input_dir=str(root),
                object_prompts={
                    1: {0: KeyframePrompt(box=(8.0, 8.0, 56.0, 56.0))},
                    2: {0: KeyframePrompt(box=(24.0, 24.0, 40.0, 40.0))},
                },
                object_roles={1: "foreground", 2: "cutout"},
                enable_bidirectional=True,
                infer_max_size=64,
            )
            cutout_out = {}
            masks = tracker.track_sequence(paths, cfg, cutout_masks_out=cutout_out)
            self.assertEqual(sorted(masks.keys()), [0, 1, 2, 3])
            self.assertEqual(sorted(cutout_out.keys()), [0, 1, 2, 3])
            for i in range(4):
                self.assertTrue(bool(masks[i][14, 14]))      # product ring kept
                self.assertFalse(bool(masks[i][32, 32]))     # interior cutout subtracted
                self.assertFalse(bool(masks[i][2, 2]))       # outer background remains False
                self.assertTrue(bool(cutout_out[i][32, 32])) # cutout mask reported downstream
                self.assertFalse(bool(cutout_out[i][14, 14]))

    def test_resolved_object_prompts_legacy_and_multi(self):
        legacy = ProcessConfig(
            input_dir=".",
            keyframe_prompts={0: KeyframePrompt(points=[(10.0, 10.0)], labels=[1])},
        )
        objs, roles = legacy.resolved_object_prompts(total_frames=4)
        self.assertEqual(list(objs.keys()), [1])
        self.assertEqual(roles, {1: "foreground"})

        multi = ProcessConfig(
            input_dir=".",
            object_prompts={
                1: {0: KeyframePrompt(box=(1.0, 1.0, 10.0, 10.0))},
                2: {2: KeyframePrompt(points=[(5.0, 5.0)], labels=[1])},
            },
            object_roles={1: "foreground", 2: "cutout"},
        )
        objs2, roles2 = multi.resolved_object_prompts(total_frames=4)
        self.assertEqual(sorted(objs2.keys()), [1, 2])
        self.assertEqual(roles2, {1: "foreground", 2: "cutout"})


if __name__ == "__main__":
    unittest.main()
