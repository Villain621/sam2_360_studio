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

    def _prepare_jpeg_stream(
        self,
        image_paths: List[Path],
        temp_dir: Path,
        max_size: int,
        upscale_factor: float = 2.0,
        roi_bounds: Optional[List[Tuple[int, int, int, int]]] = None,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[Tuple[int, int]], List[float], List[Tuple[int, int, int, int]]]:
        """
        将原图序列转为 SAM 2 所需的临时 JPEG 帧流 (00000.jpg...)，
        返回每帧原始尺寸、缩放比例与对应的原图裁剪边界。
        """
        orig_shapes: List[Tuple[int, int]] = []
        scales: List[float] = []
        frame_bounds: List[Tuple[int, int, int, int]] = []
        total = len(image_paths)

        for idx, path in enumerate(image_paths):
            if is_cancelled_cb and is_cancelled_cb():
                break
            rgb = load_image_rgb(path)
            h, w = rgb.shape[:2]
            orig_shapes.append((h, w))

            if roi_bounds is not None:
                x1, y1, x2, y2 = roi_bounds[idx]
                rgb = rgb[y1:y2, x1:x2]
                frame_bounds.append((x1, y1, x2, y2))
            else:
                frame_bounds.append((0, 0, w, h))

            roi_h, roi_w = rgb.shape[:2]
            longest = max(roi_h, roi_w)
            requested_scale = max(1.0, upscale_factor) if roi_bounds is not None else 1.0
            scale = requested_scale
            if max_size > 0:
                scale = min(scale, max_size / float(longest))
            scales.append(scale)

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

            out_jpg = temp_dir / f"{idx:05d}.jpg"
            Image.fromarray(resized, mode="RGB").save(out_jpg, quality=95)
            if progress_cb:
                progress_cb(idx + 1, total)

        return orig_shapes, scales, frame_bounds

    @staticmethod
    def _build_roi_bounds(
        image_paths: List[Path],
        prompts: Dict[int, KeyframePrompt],
        margin_ratio: float,
    ) -> Optional[List[Tuple[int, int, int, int]]]:
        """根据关键帧框选生成尺寸固定、中心随关键帧插值移动的 ROI。"""
        if not any(kp.box is not None for kp in prompts.values()):
            return None

        shapes = []
        for path in image_paths:
            with Image.open(path) as image:
                shapes.append((image.height, image.width))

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
        bounds = []
        for idx, (h, w) in enumerate(shapes):
            if idx <= key_indices[0]:
                cx, cy = anchors[key_indices[0]]
            elif idx >= key_indices[-1]:
                cx, cy = anchors[key_indices[-1]]
            else:
                right_pos = next(pos for pos, key in enumerate(key_indices) if key >= idx)
                left_idx, right_idx = key_indices[right_pos - 1], key_indices[right_pos]
                ratio = (idx - left_idx) / (right_idx - left_idx)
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

    def track_sequence(
        self,
        image_paths: List[Path],
        config: ProcessConfig,
        stage_progress_cb: Optional[Callable[[str, int, int], None]] = None,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
    ) -> Dict[int, np.ndarray]:
        """
        执行全序列多关键帧 SAM 2 双向追踪，返回 {frame_idx: binary_mask_bool (orig_h, orig_w)}。
        """
        self.load_model(config)
        if is_cancelled_cb and is_cancelled_cb():
            return {}
        total = len(image_paths)
        if total == 0:
            return {}

        masks_orig_res: Dict[int, np.ndarray] = {}

        with tempfile.TemporaryDirectory(prefix="sam2_360_stream_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            active_prompts: Dict[int, KeyframePrompt] = {
                idx: kp
                for idx, kp in config.keyframe_prompts.items()
                if 0 <= idx < total and not kp.is_empty()
            }
            roi_bounds = self._build_roi_bounds(
                image_paths, active_prompts, config.roi_margin_ratio
            )
            if roi_bounds is not None:
                self.log("已根据关键帧框选生成插值 ROI，裁剪并放大后送入 SAM 2 推理。")
            self.log(f"正在构建临时视频帧流 ({total} 帧, 推理长边上限: {config.infer_max_size}px)...")

            orig_shapes, scales, frame_bounds = self._prepare_jpeg_stream(
                image_paths=image_paths,
                temp_dir=tmp_dir,
                max_size=config.infer_max_size,
                upscale_factor=config.roi_upscale_factor,
                roi_bounds=roi_bounds,
                is_cancelled_cb=is_cancelled_cb,
                progress_cb=(
                    lambda cur, tot: stage_progress_cb("构建推理帧流", cur, tot)
                    if stage_progress_cb else None
                ),
            )

            if is_cancelled_cb and is_cancelled_cb():
                return {}

            # 整理有效关键帧 Prompt
            if not active_prompts:
                # 若未作任何标注，自动使用第 1 帧中心点作为保底前景 Prompt
                h0, w0 = orig_shapes[0]
                active_prompts[0] = KeyframePrompt(
                    points=[(w0 * 0.5, h0 * 0.5)],
                    labels=[1],
                )
                self.log("未检测到手动框选或标点，自动使用第 1 帧中心点作为前景 Prompt。")

            sorted_keys = sorted(active_prompts.keys())
            min_k = sorted_keys[0]
            max_k = sorted_keys[-1]

            logits_fwd: Dict[int, np.ndarray] = {}
            logits_rev: Dict[int, np.ndarray] = {}

            with torch.inference_mode(), self._autocast_context():
                self.log("初始化 SAM 2 Video Predictor 记忆状态...")
                inference_state = self.predictor.init_state(
                    video_path=str(tmp_dir),
                    offload_video_to_cpu=config.offload_video_to_cpu,
                )

                # 1. 注入所有关键帧的 Bounding Box 与正/负点提示
                for f_idx in sorted_keys:
                    kp = active_prompts[f_idx]
                    s = scales[f_idx]

                    pts_np = None
                    lbls_np = None
                    if kp.points:
                        roi_x1, roi_y1, _, _ = frame_bounds[f_idx]
                        pts_np = np.array(
                            [[(x - roi_x1) * s, (y - roi_y1) * s] for (x, y) in kp.points],
                            dtype=np.float32,
                        )
                        lbls_np = np.array(kp.labels, dtype=np.int32)

                    box_np = None
                    if kp.box is not None:
                        x1, y1, x2, y2 = kp.box
                        roi_x1, roi_y1, _, _ = frame_bounds[f_idx]
                        box_np = np.array(
                            [(x1 - roi_x1) * s, (y1 - roi_y1) * s,
                             (x2 - roi_x1) * s, (y2 - roi_y1) * s],
                            dtype=np.float32,
                        )

                    self.predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=f_idx,
                        obj_id=1,
                        points=pts_np,
                        labels=lbls_np,
                        box=box_np,
                        clear_old_points=True,
                    )
                    desc = []
                    if box_np is not None:
                        desc.append("Bounding Box")
                    if pts_np is not None:
                        pos_n = int(np.sum(lbls_np == 1))
                        neg_n = int(np.sum(lbls_np == 0))
                        desc.append(f"前景点×{pos_n}, 背景点×{neg_n}")
                    self.log(f"已注册关键帧 第 {f_idx + 1} 帧 Prompt: {' + '.join(desc)}")

                # 2. 计算双向传播计划与总步数（用于平滑推进进度条）
                run_reverse = (config.enable_bidirectional and len(sorted_keys) >= 2) or (min_k > 0)
                fwd_steps = total - min_k
                rev_steps = (max_k + 1) if run_reverse else 0
                total_steps = max(1, fwd_steps + rev_steps)
                done_steps = 0

                def _run_pass(start_idx: int, reverse: bool, store: Dict[int, np.ndarray], tag: str):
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

                        # 以 float16 暂存流分辨率 Logits，兼顾精度与低内存占用
                        store[out_frame_idx] = (
                            out_mask_logits[0].squeeze().float().cpu().numpy().astype(np.float16)
                        )
                        done_steps += 1
                        if stage_progress_cb:
                            stage_progress_cb(tag, min(done_steps, total_steps), total_steps)

                # 正向传播：从最早关键帧 -> 序列末尾
                self.log(f"开始正向传播: 第 {min_k + 1} 帧 -> 第 {total} 帧...")
                _run_pass(min_k, reverse=False, store=logits_fwd, tag="SAM 2 正向追踪")

                # 反向传播：从最晚关键帧 -> 第 1 帧（形成双向记忆与重叠区融合）
                if run_reverse and not (is_cancelled_cb and is_cancelled_cb()):
                    self.log(f"开始反向传播: 第 {max_k + 1} 帧 -> 第 1 帧...")
                    _run_pass(max_k, reverse=True, store=logits_rev, tag="SAM 2 反向追踪")

                self.predictor.reset_state(inference_state)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        if is_cancelled_cb and is_cancelled_cb():
            return {}

        # 3. 融合正反向 Logits 并高精度还原至原图分辨率
        fused_count = 0
        for idx in range(total):
            has_f = idx in logits_fwd
            has_r = idx in logits_rev
            if has_f and has_r:
                combined = 0.5 * (logits_fwd[idx].astype(np.float32) + logits_rev[idx].astype(np.float32))
                fused_count += 1
            elif has_f:
                combined = logits_fwd[idx].astype(np.float32)
            elif has_r:
                combined = logits_rev[idx].astype(np.float32)
            else:
                continue

            orig_h, orig_w = orig_shapes[idx]
            roi_x1, roi_y1, roi_x2, roi_y2 = frame_bounds[idx]
            crop_mask = self._logits_to_fullres_mask(
                combined, roi_y2 - roi_y1, roi_x2 - roi_x1
            )
            full_mask = np.zeros((orig_h, orig_w), dtype=bool)
            full_mask[roi_y1:roi_y2, roi_x1:roi_x2] = crop_mask
            masks_orig_res[idx] = full_mask

        if fused_count > 0:
            self.log(f"双向传播完成：其中 {fused_count} 帧应用了正反向 Logits 双向融合。")

        return masks_orig_res




