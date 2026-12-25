from dataclasses import dataclass
import shutil
import tempfile
from threading import Lock
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from config import KeyframePrompt, ProcessConfig
from core.file_manager import load_image_rgb


_MODEL_LOAD_LOCK = Lock()


@dataclass
class PreparedStream:
    """CPU-prepared temporary JPEG frame stream handed off from Stage 1 to GPU Stage 2."""
    temp_dir: tempfile.TemporaryDirectory
    active_prompts: Dict[int, KeyframePrompt]
    min_k: int
    use_closed_loop: bool
    base_ring: List[int]
    orig_shapes: List[Tuple[int, int]]
    scales: List[float]
    frame_bounds: List[Tuple[int, int, int, int]]
    roi_bounds: Optional[List[Tuple[int, int, int, int]]]
    object_prompts: Optional[Dict[int, Dict[int, KeyframePrompt]]] = None
    object_roles: Optional[Dict[int, str]] = None
    _cleaned: bool = False

    def cleanup(self) -> None:
        if not self._cleaned:
            self._cleaned = True
            try:
                self.temp_dir.cleanup()
            except Exception:
                pass


class SAM2SequenceTracker:
    """
    基于 SAM 2 Video Predictor 的 360° 序列物体追踪器。
    支持多关键帧 Bounding Box + 正/负点混合提示，以及正反向双向传播融合。
    """

    def __init__(self, log_callback: Optional[Callable[[str], None]] = None, device: Optional[torch.device] = None):
        self.log = log_callback or (lambda msg: None)
        self.device = device if device is not None else self._select_device()
        self.predictor = None
        self._loaded_signature: Optional[str] = None

    @staticmethod
    def _select_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _autocast_context(self):
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability()
            dtype = torch.bfloat16 if major >= 8 else torch.float16
            return torch.autocast(device_type="cuda", dtype=dtype)
        return nullcontext()

    def load_model(self, config: ProcessConfig) -> None:
        # Hydra model/config construction touches shared process state.
        # Inference remains independent and concurrent after initialisation.
        with _MODEL_LOAD_LOCK:
            self._load_model_locked(config)

    def unload_model(self) -> None:
        self.predictor = None
        self._loaded_signature = None
        if self.device.type == "cuda":
            # Release unused allocator cache, never allocated tensors from other jobs.
            try:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _load_model_locked(self, config: ProcessConfig) -> None:
        signature = f"{config.local_checkpoint}|{config.local_model_cfg}|{config.model_id}"
        if self.predictor is not None and self._loaded_signature == signature:
            return

        self.log(f"正在加载 SAM 2 模型 (设备: {self.device})...")
        if config.local_checkpoint:
            from sam2.build_sam import build_sam2_video_predictor

            if not config.local_model_cfg:
                raise ValueError("使用本地权重时必须指定对应的 SAM 2 模型配置文件 (.yaml)。")
            self.predictor = build_sam2_video_predictor(
                config_file=config.local_model_cfg,
                ckpt_path=config.local_checkpoint,
                device=self.device,
            )
            self.log(f"已加载本地权重: {config.local_checkpoint}")
        else:
            from sam2.sam2_video_predictor import SAM2VideoPredictor

            self.predictor = SAM2VideoPredictor.from_pretrained(
                config.model_id,
                device=self.device,
            )
            self.log(f"已加载 HuggingFace 模型: {config.model_id}")

        self._loaded_signature = signature

    @staticmethod
    def _prepare_jpeg_stream(
        image_paths: List[Path],
        temp_dir: Path,
        max_size: int,
        upscale_factor: float = 2.0,
        roi_bounds: Optional[List[Tuple[int, int, int, int]]] = None,
        stream_order: Optional[List[int]] = None,
        append_loop_frame: bool = False,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float], List[Tuple[int, int, int, int]]]:
        """
        将原图序列按环形推理顺序转为 SAM 2 所需的临时 JPEG 帧流 (00000.jpg...)，
        返回按原图帧索引排列的每帧原始尺寸、缩放比例与原图裁剪边界。
        """
        total = len(image_paths)
        order = stream_order if stream_order is not None else list(range(total))
        orig_shapes: List[Tuple[int, int]] = [(0, 0)] * total
        scales: List[float] = [1.0] * total
        frame_bounds: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * total

        for stream_idx, orig_idx in enumerate(order):
            if is_cancelled_cb and is_cancelled_cb():
                break
            path = image_paths[orig_idx]
            rgb = load_image_rgb(path)
            h, w = rgb.shape[:2]
            orig_shapes[orig_idx] = (h, w)

            if roi_bounds is not None:
                x1, y1, x2, y2 = roi_bounds[orig_idx]
                rgb = rgb[y1:y2, x1:x2]
                frame_bounds[orig_idx] = (x1, y1, x2, y2)
            else:
                frame_bounds[orig_idx] = (0, 0, w, h)

            roi_h, roi_w = rgb.shape[:2]
            longest = max(roi_h, roi_w)
            requested_scale = max(1.0, upscale_factor) if roi_bounds is not None else 1.0
            scale = requested_scale
            if max_size > 0:
                scale = min(scale, max_size / float(longest))
            scales[orig_idx] = scale

            if scale < 1.0:
                new_w = max(1, int(round(roi_w * scale)))
                new_h = max(1, int(round(roi_h * scale)))
                resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            elif scale > 1.0:
                new_w = max(1, int(round(roi_w * scale)))
                new_h = max(1, int(round(roi_h * scale)))
                resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            else:
                resized = rgb

            out_jpg = temp_dir / f"{stream_idx:05d}.jpg"
            Image.fromarray(resized, mode="RGB").save(out_jpg, quality=95)
            if progress_cb:
                progress_cb(stream_idx + 1, total)

        if (
            append_loop_frame
            and total >= 2
            and not (is_cancelled_cb and is_cancelled_cb())
            and (temp_dir / "00000.jpg").is_file()
        ):
            shutil.copy2(temp_dir / "00000.jpg", temp_dir / f"{total:05d}.jpg")

        return orig_shapes, scales, frame_bounds

    @staticmethod
    def _build_roi_bounds(
        image_paths: List[Path],
        prompts: Dict[int, KeyframePrompt],
        margin_ratio: float,
    ) -> Optional[List[Tuple[int, int, int, int]]]:
        """根据关键帧框选生成尺寸固定、中心沿 360° 闭环平滑插值移动的 ROI。"""
        if not any(kp.box is not None for kp in prompts.values()):
            return None

        shapes = []
        for path in image_paths:
            with Image.open(path) as image:
                w, h = image.size
                try:
                    orientation = image.getexif().get(274)
                except Exception:
                    orientation = None
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
                shapes.append((h, w))

        max_h = min(h for h, _ in shapes)
        max_w = min(w for _, w in shapes)
        anchors = {}
        roi_w = roi_h = 1.0
        for idx, kp in prompts.items():
            if not (0 <= idx < len(image_paths)) or (kp.box is None and not kp.points):
                continue
            xs = [point[0] for point in kp.points]
            ys = [point[1] for point in kp.points]
            if kp.box is not None:
                x1, y1, x2, y2 = kp.box
                xs.extend((x1, x2))
                ys.extend((y1, y2))
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            roi_w = max(roi_w, bw * (1.0 + 2.0 * margin_ratio))
            roi_h = max(roi_h, bh * (1.0 + 2.0 * margin_ratio))
            anchors[idx] = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

        roi_w = min(max_w, max(1, int(round(roi_w))))
        roi_h = min(max_h, max(1, int(round(roi_h))))
        key_indices = sorted(anchors)
        n = len(shapes)
        bounds = []
        for idx, (h, w) in enumerate(shapes):
            if len(key_indices) == 1:
                cx, cy = anchors[key_indices[0]]
            else:
                right_pos = next(
                    (pos for pos, key in enumerate(key_indices) if key >= idx), None
                )
                if right_pos is None:
                    left_idx, right_idx = key_indices[-1], key_indices[0]
                    span = (n - left_idx) + right_idx
                    dist = idx - left_idx
                elif right_pos == 0:
                    if idx == key_indices[0]:
                        left_idx = right_idx = key_indices[0]
                        span, dist = 1, 0
                    else:
                        left_idx, right_idx = key_indices[-1], key_indices[0]
                        span = (n - left_idx) + right_idx
                        dist = (n - left_idx) + idx
                else:
                    left_idx, right_idx = key_indices[right_pos - 1], key_indices[right_pos]
                    span = right_idx - left_idx
                    dist = idx - left_idx
                ratio = dist / float(max(1, span))
                left_center, right_center = anchors[left_idx], anchors[right_idx]
                cx = left_center[0] + (right_center[0] - left_center[0]) * ratio
                cy = left_center[1] + (right_center[1] - left_center[1]) * ratio

            x1 = int(round(cx - roi_w / 2))
            y1 = int(round(cy - roi_h / 2))
            x1 = min(max(0, x1), max(0, w - roi_w))
            y1 = min(max(0, y1), max(0, h - roi_h))
            bounds.append((x1, y1, x1 + roi_w, y1 + roi_h))
        return bounds

    @staticmethod
    def _fusion_weights(stream_idx: int, prompt_positions: List[int]) -> Tuple[float, float]:
        """按到前后相邻关键帧的步数计算正反向 Logits 融合权重，避免远端漂移污染关键帧附近。"""
        right_pos = next(
            (pos for pos, key in enumerate(prompt_positions) if key >= stream_idx), None
        )
        if right_pos is None or prompt_positions[right_pos] == stream_idx:
            return 1.0, 0.0
        if right_pos == 0:
            return 0.0, 1.0
        left_k = prompt_positions[right_pos - 1]
        right_k = prompt_positions[right_pos]
        d_fwd = float(stream_idx - left_k)
        d_rev = float(right_k - stream_idx)
        denom = d_fwd + d_rev
        return d_rev / denom, d_fwd / denom

    @staticmethod
    def _logits_to_fullres_mask(logits_2d: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
        """
        使用三次插值将连续 Logits 映射回原图分辨率，并在二值化前做极轻微
        零等值面平滑，消除关键帧及低分辨率上采样产生的阶梯锯齿（不引入羽化）。
        """
        if logits_2d.shape != (orig_h, orig_w):
            logits_full = cv2.resize(
                logits_2d.astype(np.float32),
                (orig_w, orig_h),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            logits_full = logits_2d.astype(np.float32)

        # 在连续置信度场上做 3x3 轻度平滑后再取 > 0 截断，轮廓光滑且保持硬边缘
        logits_smooth = cv2.GaussianBlur(logits_full, (3, 3), sigmaX=0.6, sigmaY=0.6)
        return logits_smooth > 0.0

    @staticmethod
    def _merge_prompts_for_roi(
        object_prompts: Dict[int, Dict[int, KeyframePrompt]],
    ) -> Dict[int, KeyframePrompt]:
        """将同帧内多个目标（含前景与镂空）的框与点合并为并集提示，用于构建覆盖全部目标的 360° 环形 ROI。"""
        merged: Dict[int, KeyframePrompt] = {}
        frame_indices = sorted({f_idx for f_map in object_prompts.values() for f_idx in f_map.keys()})
        for f_idx in frame_indices:
            xs: List[float] = []
            ys: List[float] = []
            pts: List[Tuple[float, float]] = []
            lbls: List[int] = []
            has_box = False
            for f_map in object_prompts.values():
                kp = f_map.get(f_idx)
                if kp is None or kp.is_empty():
                    continue
                if kp.box is not None:
                    has_box = True
                    x1, y1, x2, y2 = kp.box
                    xs.extend((x1, x2))
                    ys.extend((y1, y2))
                if kp.points:
                    pts.extend(kp.points)
                    lbls.extend(kp.labels)
                    xs.extend(pt[0] for pt in kp.points)
                    ys.extend(pt[1] for pt in kp.points)
            box = (min(xs), min(ys), max(xs), max(ys)) if has_box and xs and ys else None
            merged[f_idx] = KeyframePrompt(points=pts, labels=lbls, box=box)
        return merged

    @classmethod
    def _build_multi_object_roi_bounds(
        cls,
        image_paths: List[Path],
        object_prompts: Dict[int, Dict[int, KeyframePrompt]],
        margin_ratio: float,
    ) -> Optional[List[Tuple[int, int, int, int]]]:
        """
        多目标 360° 环形 ROI：先为每个目标独立做环形轨迹插值，再逐帧取全部目标的并集，
        避免不同目标标注在不同关键帧时互相被 ROI 裁切掉。
        """
        if len(object_prompts) <= 1:
            return cls._build_roi_bounds(
                image_paths, cls._merge_prompts_for_roi(object_prompts), margin_ratio
            )
        has_box = any(
            0 <= idx < len(image_paths) and kp.box is not None
            for f_map in object_prompts.values()
            for idx, kp in f_map.items()
        )
        if not has_box or not image_paths:
            return None

        shapes = []
        for path in image_paths:
            with Image.open(path) as image:
                w, h = image.size
                try:
                    orientation = image.getexif().get(274)
                except Exception:
                    orientation = None
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
                shapes.append((h, w))

        n = len(shapes)
        max_h = min(h for h, _ in shapes)
        max_w = min(w for _, w in shapes)

        # 为每个目标计算各帧的环形插值包围盒
        obj_tracks: List[List[Tuple[float, float, float, float]]] = []
        for f_map in object_prompts.values():
            anchors: Dict[int, Tuple[float, float]] = {}
            bw_max = bh_max = 1.0
            for idx, kp in f_map.items():
                if not (0 <= idx < n) or (kp.box is None and not kp.points):
                    continue
                xs = [pt[0] for pt in kp.points]
                ys = [pt[1] for pt in kp.points]
                if kp.box is not None:
                    x1, y1, x2, y2 = kp.box
                    xs.extend((x1, x2))
                    ys.extend((y1, y2))
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                bw_max = max(bw_max, max(1.0, x2 - x1))
                bh_max = max(bh_max, max(1.0, y2 - y1))
                anchors[idx] = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            if not anchors:
                continue
            key_indices = sorted(anchors)
            track: List[Tuple[float, float, float, float]] = []
            for idx in range(n):
                if len(key_indices) == 1:
                    cx, cy = anchors[key_indices[0]]
                else:
                    right_pos = next((pos for pos, key in enumerate(key_indices) if key >= idx), None)
                    if right_pos is None:
                        left_idx, right_idx = key_indices[-1], key_indices[0]
                        span = (n - left_idx) + right_idx
                        dist = idx - left_idx
                    elif right_pos == 0:
                        if idx == key_indices[0]:
                            left_idx = right_idx = key_indices[0]
                            span, dist = 1, 0
                        else:
                            left_idx, right_idx = key_indices[-1], key_indices[0]
                            span = (n - left_idx) + right_idx
                            dist = (n - left_idx) + idx
                    else:
                        left_idx, right_idx = key_indices[right_pos - 1], key_indices[right_pos]
                        span = right_idx - left_idx
                        dist = idx - left_idx
                    ratio = dist / float(max(1, span))
                    lc, rc = anchors[left_idx], anchors[right_idx]
                    cx = lc[0] + (rc[0] - lc[0]) * ratio
                    cy = lc[1] + (rc[1] - lc[1]) * ratio
                track.append((cx - bw_max * 0.5, cy - bh_max * 0.5, cx + bw_max * 0.5, cy + bh_max * 0.5))
            obj_tracks.append(track)

        if not obj_tracks:
            return None

        union_centers: List[Tuple[float, float]] = []
        roi_w = roi_h = 1.0
        for idx in range(n):
            ux1 = min(track[idx][0] for track in obj_tracks)
            uy1 = min(track[idx][1] for track in obj_tracks)
            ux2 = max(track[idx][2] for track in obj_tracks)
            uy2 = max(track[idx][3] for track in obj_tracks)
            roi_w = max(roi_w, max(1.0, ux2 - ux1) * (1.0 + 2.0 * margin_ratio))
            roi_h = max(roi_h, max(1.0, uy2 - uy1) * (1.0 + 2.0 * margin_ratio))
            union_centers.append(((ux1 + ux2) * 0.5, (uy1 + uy2) * 0.5))

        roi_w = min(max_w, max(1, int(round(roi_w))))
        roi_h = min(max_h, max(1, int(round(roi_h))))
        bounds: List[Tuple[int, int, int, int]] = []
        for idx, (h, w) in enumerate(shapes):
            cx, cy = union_centers[idx]
            x1 = int(round(cx - roi_w / 2))
            y1 = int(round(cy - roi_h / 2))
            x1 = min(max(0, x1), max(0, w - roi_w))
            y1 = min(max(0, y1), max(0, h - roi_h))
            bounds.append((x1, y1, x1 + roi_w, y1 + roi_h))
        return bounds

    @classmethod
    def prepare_stream(
        cls,
        image_paths: List[Path],
        config: ProcessConfig,
        log: Optional[Callable[[str], None]] = None,
        stage_progress_cb: Optional[Callable[[str, int, int], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
    ) -> Optional[PreparedStream]:
        """在 CPU/IO 阶段预构建 SAM 2 所需的环形 JPEG 帧流与多目标 ROI 元数据。"""
        emit = log or (lambda msg: None)
        total = len(image_paths)
        if total == 0 or (is_cancelled_cb and is_cancelled_cb()):
            return None

        temp_dir = tempfile.TemporaryDirectory(prefix="sam2_360_stream_")
        try:
            tmp_dir = Path(temp_dir.name)
            object_prompts, object_roles = config.resolved_object_prompts(total_frames=total)
            all_key_frames = sorted({f_idx for f_map in object_prompts.values() for f_idx in f_map.keys()})
            min_k = all_key_frames[0] if all_key_frames else 0
            use_closed_loop = config.enable_bidirectional and total >= 2
            base_ring = [(min_k + offset) % total for offset in range(total)]

            roi_prompts = cls._merge_prompts_for_roi(object_prompts)
            roi_bounds = cls._build_multi_object_roi_bounds(
                image_paths, object_prompts, config.roi_margin_ratio
            )
            if roi_bounds is not None:
                emit("已根据关键帧框选生成 360° 闭环插值 ROI，裁剪并放大后送入 SAM 2 推理。")
            emit(f"正在构建临时视频帧流 ({total} 帧, 推理长边上限: {config.infer_max_size}px)...")

            orig_shapes, scales, frame_bounds = cls._prepare_jpeg_stream(
                image_paths=image_paths,
                temp_dir=tmp_dir,
                max_size=config.infer_max_size,
                upscale_factor=config.roi_upscale_factor,
                roi_bounds=roi_bounds,
                stream_order=base_ring,
                append_loop_frame=use_closed_loop,
                is_cancelled_cb=is_cancelled_cb,
                progress_cb=(
                    lambda cur, tot: stage_progress_cb("构建推理帧流", cur, tot)
                    if stage_progress_cb else None
                ),
            )

            if is_cancelled_cb and is_cancelled_cb():
                temp_dir.cleanup()
                return None

            if not object_prompts:
                h0, w0 = orig_shapes[0]
                fallback = KeyframePrompt(points=[(w0 * 0.5, h0 * 0.5)], labels=[1])
                object_prompts = {1: {0: fallback}}
                object_roles = {1: "foreground"}
                roi_prompts = {0: fallback}
                emit("未检测到手动框选或标点，自动使用第 1 帧中心点作为前景 Prompt。")

            return PreparedStream(
                temp_dir=temp_dir,
                active_prompts=roi_prompts,
                min_k=min_k,
                use_closed_loop=use_closed_loop,
                base_ring=base_ring,
                orig_shapes=orig_shapes,
                scales=scales,
                frame_bounds=frame_bounds,
                roi_bounds=roi_bounds,
                object_prompts=object_prompts,
                object_roles=object_roles,
            )
        except Exception:
            temp_dir.cleanup()
            raise

    def track_sequence(
        self,
        image_paths: List[Path],
        config: ProcessConfig,
        stage_progress_cb: Optional[Callable[[str, int, int], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
        prepared: Optional[PreparedStream] = None,
        cutout_masks_out: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, np.ndarray]:
        """
        执行全序列多目标/内部镂空 SAM 2 360° 闭环双向追踪，返回 {frame_idx: binary_mask_bool (orig_h, orig_w)}。
        若提供了 cutout_masks_out，将同时写入每帧的显式镂空区域 bool 掩码供后处理保护。
        """
        stream = prepared
        try:
            self.load_model(config)
            if is_cancelled_cb and is_cancelled_cb():
                return {}
            total = len(image_paths)
            if total == 0:
                return {}

            if stream is None:
                stream = self.prepare_stream(
                    image_paths=image_paths,
                    config=config,
                    log=self.log,
                    stage_progress_cb=stage_progress_cb,
                    is_cancelled_cb=is_cancelled_cb,
                )
                if stream is None:
                    return {}
            else:
                self.log("已复用后台预备的视频帧流，直接进入 SAM 2 追踪。")

            tmp_dir = Path(stream.temp_dir.name)
            min_k = stream.min_k
            use_closed_loop = stream.use_closed_loop
            base_ring = stream.base_ring
            orig_shapes = stream.orig_shapes
            scales = stream.scales
            frame_bounds = stream.frame_bounds
            object_prompts = stream.object_prompts or {1: stream.active_prompts}
            object_roles = stream.object_roles or {oid: "foreground" for oid in object_prompts}

            stream_len = total + 1 if use_closed_loop else total

            logits_fwd: Dict[int, Dict[int, np.ndarray]] = {}
            logits_rev: Dict[int, Dict[int, np.ndarray]] = {}

            def _inject_prompt(
                inference_state,
                obj_id: int,
                role: str,
                stream_idx: int,
                orig_idx: int,
                kp: KeyframePrompt,
                log_it: bool = True,
            ):
                s = scales[orig_idx]
                pts_np = None
                lbls_np = None
                if kp.points:
                    roi_x1, roi_y1, _, _ = frame_bounds[orig_idx]
                    pts_np = np.array(
                        [[(x - roi_x1) * s, (y - roi_y1) * s] for (x, y) in kp.points],
                        dtype=np.float32,
                    )
                    lbls_np = np.array(kp.labels, dtype=np.int32)

                box_np = None
                if kp.box is not None:
                    x1, y1, x2, y2 = kp.box
                    roi_x1, roi_y1, _, _ = frame_bounds[orig_idx]
                    box_np = np.array(
                        [(x1 - roi_x1) * s, (y1 - roi_y1) * s,
                         (x2 - roi_x1) * s, (y2 - roi_y1) * s],
                        dtype=np.float32,
                    )

                self.predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=stream_idx,
                    obj_id=obj_id,
                    points=pts_np,
                    labels=lbls_np,
                    box=box_np,
                    clear_old_points=True,
                )
                if log_it:
                    desc = []
                    if box_np is not None:
                        desc.append("Bounding Box")
                    if pts_np is not None:
                        pos_n = int(np.sum(lbls_np == 1))
                        neg_n = int(np.sum(lbls_np == 0))
                        desc.append(f"前景点×{pos_n}, 背景点×{neg_n}")
                    role_tag = "镂空" if role == "cutout" else "前景"
                    self.log(f"已注册关键帧 第 {orig_idx + 1} 帧 [{role_tag}#{obj_id}] Prompt: {' + '.join(desc)}")

            with torch.inference_mode(), self._autocast_context():
                self.log("初始化 SAM 2 Video Predictor 记忆状态...")
                inference_state = self.predictor.init_state(
                    video_path=str(tmp_dir),
                    offload_video_to_cpu=config.offload_video_to_cpu,
                )

                # 1. 为每个目标分别注入关键帧 Prompt；若该目标在起点 min_k 有标注，则在闭合终点 total 同步注入
                obj_stream_positions: Dict[int, List[int]] = {}
                for obj_id in sorted(object_prompts.keys()):
                    role = object_roles.get(obj_id, "foreground")
                    f_map = object_prompts[obj_id]
                    positions: List[int] = []
                    for f_idx in sorted(f_map.keys()):
                        stream_idx = (f_idx - min_k) % total
                        _inject_prompt(inference_state, obj_id, role, stream_idx, f_idx, f_map[f_idx], log_it=True)
                        positions.append(stream_idx)
                    if use_closed_loop and min_k in f_map:
                        _inject_prompt(inference_state, obj_id, role, total, min_k, f_map[min_k], log_it=False)
                        positions.append(total)
                    obj_stream_positions[obj_id] = sorted(set(positions))

                # 2. 计算闭环双向传播计划与总步数
                fwd_steps = stream_len
                rev_steps = stream_len if use_closed_loop else 0
                total_steps = max(1, fwd_steps + rev_steps)
                done_steps = 0

                def _run_pass(
                    start_idx: int,
                    reverse: bool,
                    store: Dict[int, Dict[int, np.ndarray]],
                    tag: str,
                ):
                    nonlocal done_steps
                    for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                        inference_state,
                        start_frame_idx=start_idx,
                        reverse=reverse,
                    ):
                        if is_cancelled_cb and is_cancelled_cb():
                            return
                        if len(out_obj_ids) == 0:
                            continue

                        for slot_idx, raw_oid in enumerate(out_obj_ids):
                            oid = int(raw_oid)
                            # 以 float16 暂存流分辨率 Logits，兼顾精度与低内存占用
                            store.setdefault(oid, {})[out_frame_idx] = (
                                out_mask_logits[slot_idx].squeeze().float().cpu().numpy().astype(np.float16)
                            )
                        done_steps += 1
                        if stage_progress_cb:
                            stage_progress_cb(tag, min(done_steps, total_steps), total_steps)

                # 正向闭环传播：从起点关键帧沿 360° 绕回起点
                self.log(f"开始 360° 正向传播: 第 {min_k + 1} 帧绕行全序列（共 {len(object_prompts)} 个追踪目标）...")
                _run_pass(0, reverse=False, store=logits_fwd, tag="SAM 2 正向追踪")

                # 反向闭环传播：从闭合终点反向沿 360° 绕回起点，确保首尾接缝与非零关键帧目标双向覆盖
                if use_closed_loop and not (is_cancelled_cb and is_cancelled_cb()):
                    self.log(f"开始 360° 反向闭环传播: 从第 {min_k + 1} 帧反向回溯全序列...")
                    _run_pass(stream_len - 1, reverse=True, store=logits_rev, tag="SAM 2 反向追踪")

                self.predictor.reset_state(inference_state)
        finally:
            if stream is not None:
                stream.cleanup()

        if self.device.type == "cuda":
            try:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
            except Exception:
                torch.cuda.empty_cache()

        if is_cancelled_cb and is_cancelled_cb():
            return {}

        masks_orig_res: Dict[int, np.ndarray] = {}
        fg_ids = [oid for oid in sorted(object_prompts.keys()) if object_roles.get(oid, "foreground") != "cutout"]
        cutout_ids = [oid for oid in sorted(object_prompts.keys()) if object_roles.get(oid, "foreground") == "cutout"]

        def _fuse_object_logit(oid: int, stream_idx: int) -> Tuple[Optional[np.ndarray], bool]:
            pos_list = obj_stream_positions.get(oid) or [0]
            obj_min, obj_max = pos_list[0], pos_list[-1]
            fwd_map = logits_fwd.get(oid, {})
            rev_map = logits_rev.get(oid, {})
            has_f = stream_idx in fwd_map and stream_idx >= obj_min
            has_r = stream_idx in rev_map and stream_idx <= obj_max
            if has_f and has_r:
                w_fwd, w_rev = self._fusion_weights(stream_idx, pos_list)
                return (
                    w_fwd * fwd_map[stream_idx].astype(np.float32)
                    + w_rev * rev_map[stream_idx].astype(np.float32),
                    True,
                )
            if has_f:
                return fwd_map[stream_idx].astype(np.float32), False
            if has_r:
                return rev_map[stream_idx].astype(np.float32), False
            # 单向模式下若某目标首帧晚于 stream_idx，回退采用可用通道
            if stream_idx in fwd_map:
                return fwd_map[stream_idx].astype(np.float32), False
            if stream_idx in rev_map:
                return rev_map[stream_idx].astype(np.float32), False
            return None, False

        # 3. 逐目标融合正反向 Logits，再执行多前景并集与内部镂空反向扣除（连续 Logits 场布尔运算）
        fused_count = 0
        for stream_idx in range(total):
            fg_logits: List[np.ndarray] = []
            frame_fused = False
            for oid in fg_ids:
                logit, did_fuse = _fuse_object_logit(oid, stream_idx)
                if logit is not None:
                    fg_logits.append(logit)
                    frame_fused = frame_fused or did_fuse
            if not fg_logits:
                continue
            fg_combined = fg_logits[0] if len(fg_logits) == 1 else np.maximum.reduce(fg_logits)

            cutout_logits: List[np.ndarray] = []
            for oid in cutout_ids:
                logit, did_fuse = _fuse_object_logit(oid, stream_idx)
                if logit is not None:
                    cutout_logits.append(logit)
                    frame_fused = frame_fused or did_fuse

            orig_idx = base_ring[stream_idx]
            orig_h, orig_w = orig_shapes[orig_idx]
            roi_x1, roi_y1, roi_x2, roi_y2 = frame_bounds[orig_idx]

            if cutout_logits:
                cutout_combined = (
                    cutout_logits[0] if len(cutout_logits) == 1 else np.maximum.reduce(cutout_logits)
                )
                combined = np.minimum(fg_combined, -cutout_combined)
                if cutout_masks_out is not None:
                    cut_crop = self._logits_to_fullres_mask(
                        cutout_combined, roi_y2 - roi_y1, roi_x2 - roi_x1
                    )
                    full_cut = np.zeros((orig_h, orig_w), dtype=bool)
                    full_cut[roi_y1:roi_y2, roi_x1:roi_x2] = cut_crop
                    cutout_masks_out[orig_idx] = full_cut
            else:
                combined = fg_combined

            if frame_fused:
                fused_count += 1

            crop_mask = self._logits_to_fullres_mask(
                combined, roi_y2 - roi_y1, roi_x2 - roi_x1
            )
            full_mask = np.zeros((orig_h, orig_w), dtype=bool)
            full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = crop_mask
            masks_orig_res[orig_idx] = full_mask

        if fused_count > 0:
            extra = f"（前景×{len(fg_ids)}，镂空扣除×{len(cutout_ids)}）" if (len(fg_ids) > 1 or cutout_ids) else ""
            self.log(f"360° 闭环双向传播完成：共 {fused_count} 帧应用了按关键帧距离加权的正反向融合{extra}。")

        return masks_orig_res




