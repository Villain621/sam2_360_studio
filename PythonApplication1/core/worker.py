from dataclasses import dataclass
from pathlib import Path
import queue
import threading
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
from PySide6.QtCore import QThread, Signal

from config import ProcessConfig
from core.file_manager import (
    ensure_prb_backup,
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
from core.restore import Replacement
from core.sam2_tracker import PreparedStream, SAM2SequenceTracker
from core.task_scheduler import VRAMProfile, validate_sequence
from core.vitmatte_refiner import ViTMatteRefiner


@dataclass
class PreparedTask:
    """Stage 1 CPU/IO preparation bundle passed to Stage 2 GPU inference."""
    image_paths: List[Path]
    backup_dir: Path
    originals: Dict[str, Any]
    stream: PreparedStream

    def cleanup(self) -> None:
        self.stream.cleanup()


def prepare_task_sequence(
    config: ProcessConfig,
    expected_files,
    log_cb: Callable[[str], None],
    progress_cb: Callable[[int, str], None],
    is_cancelled_cb: Callable[[], bool],
    backup_created_cb: Optional[Callable[[Path], None]] = None,
) -> Optional[PreparedTask]:
    """
    Stage 1 (CPU/IO): 校验序列快照、自动检测或创建 .prb 无损备份并构建环形 JPEG 推理帧流。
    """
    if is_cancelled_cb():
        return None

    if expected_files is not None:
        validate_sequence(config.input_dir, expected_files)
        image_paths = [entry.path for entry in expected_files]
    else:
        image_paths = scan_image_sequence(config.input_dir)

    total = len(image_paths)
    if total == 0:
        raise RuntimeError("选定目录中未找到支持的图片文件。")

    log_cb(f"共扫描到 {total} 张序列图片，开始准备任务数据...")
    progress_cb(3, "正在检测/创建 .prb 原图备份...")
    backup_result = ensure_prb_backup(
        config.input_dir,
        image_paths,
        config.backup_template,
        is_cancelled_cb=is_cancelled_cb,
    )
    if backup_result is None or is_cancelled_cb():
        return None
    backup_dir, originals, reused = backup_result
    if backup_created_cb is not None:
        backup_created_cb(backup_dir)
    if reused:
        log_cb(f"检测到已有原图备份 {backup_dir.name}（SHA256 校验一致），自动复用，无需重复备份。")
    else:
        log_cb(f"原图已无损打包备份至: {backup_dir}")

    if is_cancelled_cb():
        return None

    def _on_stream_progress(stage_name: str, cur: int, tot: int):
        ratio = cur / max(1, tot)
        pct = 5 + int(ratio * 15)
        progress_cb(pct, f"{stage_name} ({cur}/{tot})")

    stream = SAM2SequenceTracker.prepare_stream(
        image_paths=image_paths,
        config=config,
        log=log_cb,
        stage_progress_cb=_on_stream_progress,
        is_cancelled_cb=is_cancelled_cb,
    )
    if stream is None or is_cancelled_cb():
        if stream is not None:
            stream.cleanup()
        return None

    return PreparedTask(
        image_paths=image_paths,
        backup_dir=backup_dir,
        originals=originals,
        stream=stream,
    )


class PrepWorker(QThread):
    """流水线 Stage 1 后台预备线程（纯 CPU/IO，与当前 GPU 推理并行执行）。"""
    log_signal = Signal(str)
    progress_signal = Signal(int, str)
    prepared_signal = Signal(object)   # PreparedTask
    error_signal = Signal(str)
    cancelled_signal = Signal(str)

    def __init__(self, config: ProcessConfig, *, expected_files=None, parent=None):
        super().__init__(parent)
        self.config = config
        self.expected_files = expected_files
        self.backup_dir = ""
        self._cancelled = False

    def cancel(self):
        self._cancelled = True
        self.log_signal.emit("收到中止请求，正在停止后台预备...")

    def run(self):
        prepared: Optional[PreparedTask] = None
        try:
            prepared = prepare_task_sequence(
                config=self.config,
                expected_files=self.expected_files,
                log_cb=self.log_signal.emit,
                progress_cb=self.progress_signal.emit,
                is_cancelled_cb=lambda: self._cancelled,
                backup_created_cb=lambda d: setattr(self, "backup_dir", str(d)),
            )
            if self._cancelled or prepared is None:
                if prepared is not None:
                    prepared.cleanup()
                self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                return
            self.progress_signal.emit(20, "预备完成，等待进入 GPU 推理…")
            self.log_signal.emit("后台预备完成（原图备份与推理帧流已就绪），等待 GPU 槽位。")
            self.prepared_signal.emit(prepared)
        except Exception as exc:
            if prepared is not None:
                prepared.cleanup()
            backup_info = f"；原图备份位于: {self.backup_dir}" if self.backup_dir else ""
            self.error_signal.emit(f"预备失败: {exc}{backup_info}")


class BatchProcessWorker(QThread):
    """后台批处理工作线程：负责 Stage 2 GPU 推理（SAM 2 + ViTMatte）与 Stage 3 异步合成写出。"""
    log_signal = Signal(str)
    progress_signal = Signal(int, str)          # (0-100 百分比, 当前阶段描述)
    gpu_released_signal = Signal()              # GPU 推理完成且释放显存后立刻发出，允许下个任务提前上卡
    finished_signal = Signal(str, list)         # (backup_dir_str, processed_paths_str_list)
    error_signal = Signal(str)
    stopped_signal = Signal()
    cancelled_signal = Signal(str)

    def __init__(
        self,
        config: ProcessConfig,
        tracker: SAM2SequenceTracker = None,
        parent=None,
        *,
        expected_files=None,
        device=None,
        prepared: Optional[PreparedTask] = None,
        profile: Optional[VRAMProfile] = None,
        matte_refiner: Optional[ViTMatteRefiner] = None,
    ):
        super().__init__(parent)
        self.config = config
        self.tracker = tracker
        self.matte_refiner = matte_refiner
        self._owns_tracker = tracker is None
        self._owns_refiner = matte_refiner is None
        self.backup_dir = str(prepared.backup_dir) if prepared is not None else ""
        self.replacements: List[Replacement] = []
        self.expected_files = expected_files
        self.device = device
        self.prepared = prepared
        default_dev = device.type if device is not None else "cpu"
        self.profile = profile if profile is not None else VRAMProfile.from_device(default_dev)
        self._cancelled = False
        self._gpu_released = False

    def cancel(self):
        self._cancelled = True
        self.log_signal.emit("收到中止请求，正在安全停止...")

    def _emit_gpu_released(self):
        if not self._gpu_released:
            self._gpu_released = True
            self.gpu_released_signal.emit()

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return "out of memory" in str(exc).lower()

    def run(self):
        backup_dir: Optional[Path] = None
        prepared = self.prepared
        self.prepared = None
        matte_refiner = self.matte_refiner
        oom_hit = False

        try:
            if self._cancelled:
                if prepared is not None:
                    prepared.cleanup()
                self._emit_gpu_released()
                self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                return

            # 1. Stage 1：若未经过 PrepWorker 预备，则在当前线程直接完成备份与帧流构建
            if prepared is None:
                prepared = prepare_task_sequence(
                    config=self.config,
                    expected_files=self.expected_files,
                    log_cb=self.log_signal.emit,
                    progress_cb=self.progress_signal.emit,
                    is_cancelled_cb=lambda: self._cancelled,
                    backup_created_cb=lambda d: setattr(self, "backup_dir", str(d)),
                )
                if self._cancelled or prepared is None:
                    if prepared is not None:
                        prepared.cleanup()
                    self._emit_gpu_released()
                    self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                    return

            image_paths = prepared.image_paths
            backup_dir = prepared.backup_dir
            self.backup_dir = str(backup_dir)
            originals = prepared.originals
            total = len(image_paths)

            if self.tracker is None:
                self.tracker = SAM2SequenceTracker(device=self.device)
            self.tracker.log = self.log_signal.emit

            # 2. Stage 2A: SAM 2 Video Predictor 全序列闭环追踪 (进度占比: 20% -> 65%)
            def _on_track_progress(stage_name: str, cur: int, tot: int):
                ratio = cur / max(1, tot)
                if stage_name == "构建推理帧流":
                    pct = 5 + int(ratio * 15)
                else:
                    pct = 20 + int(ratio * 45)
                self.progress_signal.emit(pct, f"{stage_name} ({cur}/{tot})")

            cutout_masks: Dict[int, np.ndarray] = {}
            raw_masks: Dict[int, np.ndarray] = self.tracker.track_sequence(
                image_paths=image_paths,
                config=self.config,
                stage_progress_cb=_on_track_progress,
                is_cancelled_cb=lambda: self._cancelled,
                prepared=prepared.stream,
                cutout_masks_out=cutout_masks,
            )
            prepared = None  # stream 已由 track_sequence 接管并清理

            if self._cancelled:
                if not self.profile.keep_sam2_resident or self._owns_tracker:
                    self.tracker.unload_model()
                self._emit_gpu_released()
                self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                return

            if not self.profile.keep_sam2_resident:
                self.tracker.unload_model()

            # 3. Stage 2B: 掩码微清理与全局边界框计算 (进度占比: 65% -> 72%)
            self.progress_signal.emit(66, "正在优化掩码并计算全局边界框...")
            _, resolved_roles = self.config.resolved_object_prompts(total_frames=total)
            preserve_components = sum(1 for role in resolved_roles.values() if role != "cutout") > 1
            refined_masks: Dict[int, np.ndarray] = {}
            for idx in range(total):
                if self._cancelled:
                    self._emit_gpu_released()
                    self.cancelled_signal.emit("任务已取消（原图未被修改）。")
                    return
                if idx not in raw_masks:
                    raise RuntimeError(f"第 {idx + 1} 帧 ({image_paths[idx].name}) 缺失追踪掩码。")
                refined_masks[idx] = refine_mask_binary(
                    raw_masks[idx],
                    fill_small_holes=self.config.fill_small_holes,
                    cutout_mask=cutout_masks.get(idx),
                    preserve_components=preserve_components,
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

            # 4. Stage 2C (GPU ViTMatte 精修) 与 Stage 3 (CPU 合成/裁剪/覆写) 双缓冲重叠执行
            if matte_refiner is None:
                matte_refiner = ViTMatteRefiner(
                    model_id=self.config.vitmatte_model_id,
                    device=self.tracker.device,
                    log=self.log_signal.emit,
                )
            else:
                matte_refiner.log = self.log_signal.emit
                if matte_refiner.model_id != self.config.vitmatte_model_id:
                    matte_refiner.unload_model()
                    matte_refiner.model_id = self.config.vitmatte_model_id

            self.log_signal.emit(
                f"开始边缘精修并异步合成输出（切片批大小: {self.profile.vitmatte_batch_size}）..."
            )

            prefetch_queue: queue.Queue = queue.Queue(maxsize=2)
            write_queue: queue.Queue = queue.Queue(maxsize=max(1, int(self.profile.write_queue_size)))
            prefetch_stop = threading.Event()
            writer_error: List[BaseException] = []
            processed_paths: List[str] = []

            def _prefetch_loop():
                try:
                    for idx, img_path in enumerate(image_paths):
                        if prefetch_stop.is_set() or self._cancelled:
                            break
                        rgb = load_image_rgb(img_path)
                        item = ("frame", idx, img_path, rgb)
                        while not prefetch_stop.is_set() and not self._cancelled:
                            try:
                                prefetch_queue.put(item, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                except BaseException as exc:
                    while not prefetch_stop.is_set():
                        try:
                            prefetch_queue.put(("error", exc), timeout=0.1)
                            break
                        except queue.Full:
                            continue
                finally:
                    while True:
                        try:
                            prefetch_queue.put(("done",), timeout=0.1)
                            break
                        except queue.Full:
                            if prefetch_stop.is_set() or self._cancelled:
                                break

            def _writer_loop():
                try:
                    while True:
                        if self._cancelled:
                            break
                        try:
                            item = write_queue.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        idx, img_path, rgb, mask_u8, alpha = item
                        composited = composite_white_background(
                            rgb=rgb,
                            mask_u8=mask_u8,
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
                            break
                        output = save_image_rgb(final_img, img_path, jpeg_quality=self.config.jpeg_quality)
                        self.replacements.append(Replacement(img_path.name, originals[img_path.name], output))
                        processed_paths.append(str(img_path))
                        pct = 72 + int(((idx + 1) / total) * 28)
                        self.progress_signal.emit(pct, f"边缘精修、合成并写入 ({idx + 1}/{total})")
                except BaseException as exc:
                    writer_error.append(exc)

            prefetch_thread = threading.Thread(target=_prefetch_loop, name="pipeline-prefetch", daemon=True)
            writer_thread = threading.Thread(target=_writer_loop, name="pipeline-writer", daemon=True)
            prefetch_thread.start()
            writer_thread.start()

            matte_available = True
            gpu_loop_error: Optional[BaseException] = None
            try:
                while True:
                    if writer_error:
                        raise writer_error[0]
                    if self._cancelled:
                        break
                    try:
                        packet = prefetch_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    kind = packet[0]
                    if kind == "done":
                        break
                    if kind == "error":
                        raise packet[1]

                    _, idx, img_path, rgb = packet
                    mask_u8 = refined_masks.pop(idx)
                    cutout_mask = cutout_masks.pop(idx, None)
                    alpha = None
                    if matte_available:
                        try:
                            alpha = matte_refiner.refine(
                                rgb=rgb,
                                mask_u8=mask_u8,
                                dilation_radius=self.config.vitmatte_dilation_radius,
                                erosion_radius=self.config.vitmatte_erosion_radius,
                                context_margin=self.config.vitmatte_context_margin,
                                tile_size=self.config.vitmatte_tile_size,
                                tile_overlap=self.config.vitmatte_tile_overlap,
                                batch_size=self.profile.vitmatte_batch_size,
                                is_cancelled_cb=lambda: self._cancelled,
                                cutout_mask=cutout_mask,
                            )
                            if self._cancelled:
                                break
                        except Exception as exc:
                            if self._is_oom(exc):
                                oom_hit = True
                                raise RuntimeError(f"GPU 显存不足: {exc}") from exc
                            matte_available = False
                            self.log_signal.emit(
                                f"警告: 第 {idx + 1} 帧 ViTMatte 精修失败，后续帧将使用 SAM 掩码: {exc}"
                            )

                    out_item = (idx, img_path, rgb, mask_u8, alpha)
                    while not self._cancelled and not writer_error:
                        try:
                            write_queue.put(out_item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                gpu_loop_error = exc
            finally:
                prefetch_stop.set()
                # GPU 推理结束后立即按显存档位释放模型并通知调度器，让下一个任务与 Stage 3 落盘重叠
                if matte_refiner is not None and (
                    oom_hit or not self.profile.keep_vitmatte_resident or self._owns_refiner
                ):
                    matte_refiner.unload_model()
                if self.tracker is not None and (
                    oom_hit or not self.profile.keep_sam2_resident or self._owns_tracker
                ):
                    self.tracker.unload_model()
                self._emit_gpu_released()

                # 通知写盘线程结束并等待剩余帧安全落盘
                if not self._cancelled and gpu_loop_error is None:
                    while writer_thread.is_alive() and not self._cancelled and not writer_error:
                        try:
                            write_queue.put(None, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                else:
                    try:
                        write_queue.put_nowait(None)
                    except queue.Full:
                        pass

                writer_thread.join()
                prefetch_thread.join(timeout=2.0)

            if gpu_loop_error is not None:
                raise gpu_loop_error
            if writer_error:
                raise writer_error[0]

            if self._cancelled:
                self.cancelled_signal.emit(
                    f"任务中途取消。已备份的完整原图位于: {backup_dir}"
                )
                return

            self.progress_signal.emit(100, "全部处理完成！")
            self.log_signal.emit(f"批处理成功！共覆写 {total} 张图片，原始备份位于: {backup_dir}")
            self.finished_signal.emit(str(backup_dir), processed_paths)
        except Exception as exc:
            if self._is_oom(exc):
                oom_hit = True
            backup_info = f"；原图备份位于: {backup_dir}" if backup_dir else ""
            self.error_signal.emit(f"处理失败: {exc}{backup_info}")
        finally:
            if prepared is not None:
                prepared.cleanup()
            if not self._gpu_released:
                if matte_refiner is not None and (
                    oom_hit or not self.profile.keep_vitmatte_resident or self._owns_refiner
                ):
                    matte_refiner.unload_model()
                if self.tracker is not None and (
                    oom_hit or not self.profile.keep_sam2_resident or self._owns_tracker
                ):
                    self.tracker.unload_model()
                self._emit_gpu_released()
            self.stopped_signal.emit()
