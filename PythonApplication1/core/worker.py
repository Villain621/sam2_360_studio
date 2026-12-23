from pathlib import Path
from typing import Dict, List
import numpy as np
import cv2
import torch
from PySide6.QtCore import QThread, Signal
from config import ProcessConfig
from core.file_manager import (
   create_timestamp_backup,
   load_image_rgb,
   save_image_rgb,
   scan_image_sequence,
)
from core.image_processor import (
   apply_global_crop_transform,
   composite_white_background,
   compute_global_crop_transform,
   refine_mask_binary,
)
from core.sam2_tracker import SAM2SequenceTracker
from core.vitmatte_refiner import ViTMatteRefiner
from core.task_scheduler import validate_sequence
from core.restore import Replacement, digest

class BatchProcessWorker(QThread):
   """后台批处理工作线程：负责备份、SAM 2 追踪、全局裁剪计算及覆盖写出。"""
   log_signal = Signal(str)
   progress_signal = Signal(int, str)          # (0-100 百分比, 当前阶段描述)
   finished_signal = Signal(str, list)         # (backup_dir_str, processed_paths_str_list)
   error_signal = Signal(str)
   stopped_signal = Signal()
   cancelled_signal = Signal(str)
   def __init__(self, config: ProcessConfig, tracker: SAM2SequenceTracker = None, parent=None, *, expected_files=None, device=None):
       super().__init__(parent)
       self.config = config
       self.tracker = tracker
       self.backup_dir = ""
       self.replacements = []
       self.expected_files = expected_files
       self.device = device
       self._cancelled = False
   def cancel(self):
       self._cancelled = True
       self.log_signal.emit("收到中止请求，正在安全停止...")
   def run(self):
       backup_dir = None
       matte_refiner = None
       try:
           if self._cancelled:
               self.cancelled_signal.emit("任务已取消（原图未被修改）。")
               return
           if self.expected_files is not None:
               validate_sequence(self.config.input_dir, self.expected_files)
               image_paths = [entry.path for entry in self.expected_files]
           else:
               image_paths = scan_image_sequence(self.config.input_dir)
           if self.tracker is None:
               self.tracker = SAM2SequenceTracker(device=self.device)
           self.tracker.log = self.log_signal.emit
           total = len(image_paths)
           if total == 0:
               raise RuntimeError("选定目录中未找到支持的图片文件。")
           self.log_signal.emit(f"共扫描到 {total} 张序列图片，开始执行批处理管线...")
           # 1. 原图无损备份（在覆写前强制完成）
           self.progress_signal.emit(3, "正在无损备份原图...")
           backup_dir = create_timestamp_backup(self.config.input_dir, image_paths, self.config.backup_template)
           self.backup_dir = str(backup_dir)
           originals = {}
           for path in image_paths:
               if self._cancelled:
                   self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                   return
               originals[path.name] = digest(backup_dir / path.name)
           self.log_signal.emit(f"原图已无损备份至: {backup_dir}")
           if self._cancelled:
               self.cancelled_signal.emit("任务已取消（原图未被修改）。")
               return
           # 2. Pass 1: SAM 2 Video Predictor 全序列追踪 (进度占比: 5% -> 65%)
           def _on_track_progress(stage_name: str, cur: int, tot: int):
               ratio = cur / max(1, tot)
               if stage_name == "构建推理帧流":
                   pct = 5 + int(ratio * 15)
               else:
                   pct = 20 + int(ratio * 45)
               self.progress_signal.emit(pct, f"{stage_name} ({cur}/{tot})")
           raw_masks: Dict[int, np.ndarray] = self.tracker.track_sequence(
               image_paths=image_paths,
               config=self.config,
               stage_progress_cb=_on_track_progress,
               is_cancelled_cb=lambda: self._cancelled,
           )
           if self._cancelled:
               self.cancelled_signal.emit("任务已取消（原图未被修改）。")
               return
           self.tracker.unload_model()
           # 3. 掩码微清理与全局边界框计算 (进度占比: 65% -> 72%)
           self.progress_signal.emit(66, "正在优化掩码并计算全局边界框...")
           refined_masks: Dict[int, np.ndarray] = {}
           matte_refiner = ViTMatteRefiner(
               model_id=self.config.vitmatte_model_id,
               device=self.tracker.device,
               log=self.log_signal.emit,
           )
           for idx in range(total):
               if self._cancelled:
                   self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                   return
               if idx not in raw_masks:
                   raise RuntimeError(f"第 {idx + 1} 帧 ({image_paths[idx].name}) 缺失追踪掩码。")
               refined_masks[idx] = refine_mask_binary(
                   raw_masks[idx], fill_small_holes=self.config.fill_small_holes
               )
           del raw_masks
           global_transform = None
           if not self.config.keep_original_size:
               bbox_masks = refined_masks
               if self.config.vitmatte_dilation_radius > 0:
                   radius = int(self.config.vitmatte_dilation_radius)
                   kernel = cv2.getStructuringElement(
                       cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
                   )
                   bbox_masks = {
                       idx: cv2.dilate(mask, kernel)
                       for idx, mask in refined_masks.items()
                   }
               global_transform = compute_global_crop_transform(
                   masks_u8=bbox_masks,
                   target_width=self.config.target_width,
                   target_height=self.config.target_height,
                   margin_ratio=self.config.margin_ratio,
               )
               del bbox_masks
               self.log_signal.emit(
                   f"全局并集边界框: X=[{global_transform.global_xmin}, {global_transform.global_xmax}], "
                   f"Y=[{global_transform.global_ymin}, {global_transform.global_ymax}], "
                   f"统一缩放系数: {global_transform.scale:.4f}"
               )
           else:
               self.log_signal.emit("模式: 仅替换纯白背景，保持原图尺寸不裁剪。")
           self.log_signal.emit("开始合成纯白背景并覆盖输出...")
           processed_paths: List[str] = []
           matte_available = True
           for idx, img_path in enumerate(image_paths):
               if self._cancelled:
                   self.cancelled_signal.emit(
                       f"任务中途取消。已备份的完整原图位于: {backup_dir}"
                   )
                   return
               rgb = load_image_rgb(img_path)
               alpha = None
               if matte_available:
                   try:
                       alpha = matte_refiner.refine(
                           rgb=rgb,
                           mask_u8=refined_masks[idx],
                           dilation_radius=self.config.vitmatte_dilation_radius,
                           erosion_radius=self.config.vitmatte_erosion_radius,
                           context_margin=self.config.vitmatte_context_margin,
                           tile_size=self.config.vitmatte_tile_size,
                           tile_overlap=self.config.vitmatte_tile_overlap,
                       )
                   except Exception as exc:
                       if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
                           raise RuntimeError(f"GPU 显存不足: {exc}") from exc
                       matte_available = False
                       self.log_signal.emit(
                           f"警告: 第 {idx + 1} 帧 ViTMatte 精修失败，后续帧将使用 SAM 掩码: {exc}"
                       )
               composited = composite_white_background(
                   rgb=rgb,
                   mask_u8=refined_masks[idx],
                   alpha=alpha,
                   enable_subtle_aa=self.config.enable_subtle_aa,
                   aa_sigma=self.config.aa_sigma,
                   bg_color=self.config.bg_color,
               )
               if global_transform is not None:
                   final_img = apply_global_crop_transform(
                       rgb=composited,
                       transform=global_transform,
                       bg_color=self.config.bg_color,
                   )
               else:
                   final_img = composited
               if self._cancelled:
                   self.cancelled_signal.emit(f"任务中途取消。已备份的完整原图位于: {backup_dir}")
                   return
               output = save_image_rgb(final_img, img_path, jpeg_quality=self.config.jpeg_quality)
               self.replacements.append(Replacement(img_path.name, originals[img_path.name], output))
               processed_paths.append(str(img_path))
               pct = 72 + int(((idx + 1) / total) * 28)
               self.progress_signal.emit(pct, f"边缘精修、合成并写入 ({idx + 1}/{total})")
           self.progress_signal.emit(100, "全部处理完成！")
           self.log_signal.emit(f"批处理成功！共覆写 {total} 张图片，原始备份位于: {backup_dir}")
           self.finished_signal.emit(str(backup_dir), processed_paths)
       except Exception as exc:
           backup_info = f"；原图备份位于: {backup_dir}" if backup_dir else ""
           self.error_signal.emit(f"处理失败: {exc}{backup_info}")
       finally:
           if matte_refiner is not None:
               matte_refiner.model = None
               matte_refiner.processor = None
           if self.tracker is not None:
               self.tracker.unload_model()
           self.stopped_signal.emit()




