"""Qt 3-stage pipeline orchestration (Stage 1 CPU prep, Stage 2 single-GPU inference, Stage 3 async write)."""
from __future__ import annotations

from datetime import datetime
import inspect
from typing import Dict, Optional, Set

import torch
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from config import ProcessConfig
from core.restore import restore_images
from core.sam2_tracker import SAM2SequenceTracker
from core.task_scheduler import ACTIVE, GPUStats, TaskQueue, VRAMProfile
from core.vitmatte_refiner import ViTMatteRefiner
from core.worker import BatchProcessWorker, PrepWorker, PreparedTask


class RestoreWorker(QThread):
    def __init__(self, task, parent, *, remove_backup: bool = False):
        super().__init__(parent)
        self.task_id = task.id
        self.previous = task.status, task.stage, task.progress, task.error
        self.args = task.directory, task.backup_dir, task.replacements
        self.remove_backup = remove_backup
        self.error = ""

    def run(self):
        try:
            restore_images(*self.args, remove_backup=self.remove_backup)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class BatchTaskManager(QObject):
    restore_finished = Signal(int, str)
    task_changed = Signal(int)
    task_added = Signal(int)
    task_removed = Signal(int)
    queue_changed = Signal()

    def __init__(
        self,
        parent=None,
        worker_factory=BatchProcessWorker,
        prep_worker_factory=PrepWorker,
        device=None,
        stats_provider=None,
        profile: Optional[VRAMProfile] = None,
    ):
        super().__init__(parent)
        self.queue = TaskQueue()
        self.worker_factory = worker_factory
        self.prep_worker_factory = prep_worker_factory
        self._prep_workers: Dict[int, PrepWorker] = {}
        self._ready_prepared: Dict[int, PreparedTask] = {}
        self._workers: Dict[int, BatchProcessWorker] = {}
        self._gpu_busy: Set[int] = set()
        self._restores: Dict[int, RestoreWorker] = {}
        self._resident_tracker: Optional[SAM2SequenceTracker] = None
        self._resident_refiner: Optional[ViTMatteRefiner] = None
        self.device = device or self._select_device()
        self._stats_provider = stats_provider or self._gpu_stats
        self.profile: VRAMProfile = profile if profile is not None else self._detect_profile()
        self._closing = False

    @staticmethod
    def _select_device():
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _gpu_stats(self):
        if self.device.type != "cuda":
            return None
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            return GPUStats(
                free,
                total,
                torch.cuda.memory_reserved(self.device),
                torch.cuda.memory_allocated(self.device),
            )
        except Exception:
            return None

    def _detect_profile(self) -> VRAMProfile:
        """启动时探测一次硬件显存容量，锁定整个会话的流水线档位（不再定时轮询 CUDA）。"""
        if self.device.type != "cuda":
            return VRAMProfile.from_device(self.device.type)
        stats = self._stats_provider()
        if stats is not None and stats.total > 0:
            return VRAMProfile.from_device("cuda", stats.total, stats.free)
        try:
            props = torch.cuda.get_device_properties(self.device)
            return VRAMProfile.from_device("cuda", int(props.total_memory), 0)
        except Exception:
            return VRAMProfile.from_device("cuda", 0, 0)

    def _release_resident_models(self) -> None:
        if self._resident_refiner is not None:
            try:
                self._resident_refiner.unload_model()
            except Exception:
                pass
            self._resident_refiner = None
        if self._resident_tracker is not None:
            try:
                self._resident_tracker.unload_model()
            except Exception:
                pass
            self._resident_tracker = None

    @property
    def tasks(self):
        return self.queue.tasks

    @property
    def has_active_tasks(self):
        return bool(
            self._workers
            or self._prep_workers
            or self._ready_prepared
            or self._restores
            or self.queue.active()
        )

    @property
    def running_count(self):
        return len(self._workers) + len(self._prep_workers)

    def device_summary(self, english: bool = False) -> str:
        return self.profile.summary(english=english)

    def submit(self, config: ProcessConfig, expected=None):
        if self._closing:
            raise RuntimeError("程序正在中止所有任务。")
        task = self.queue.submit(config, expected)
        self._log(task.id, f"提交任务：{task.directory}；{len(task.files)} 张图片")
        self.task_added.emit(task.id)
        self.dispatch()
        return task.id

    def _log(self, task_id, message):
        task = self.tasks.get(task_id)
        if task is not None:
            task.logs.append(f"[{datetime.now():%H:%M:%S}] {message}")

    def _notify(self, task_id):
        self.task_changed.emit(task_id)
        self.queue_changed.emit()

    def _build_gpu_worker(self, task, prepared: Optional[PreparedTask]):
        tracker = None
        refiner = None
        if not self.queue.serial_after_oom:
            if self.profile.keep_sam2_resident:
                if self._resident_tracker is None:
                    self._resident_tracker = SAM2SequenceTracker(device=self.device)
                tracker = self._resident_tracker
            if self.profile.keep_vitmatte_resident:
                if self._resident_refiner is None:
                    self._resident_refiner = ViTMatteRefiner(
                        model_id=task.config.vitmatte_model_id,
                        device=self.device,
                    )
                refiner = self._resident_refiner

        kwargs = {
            "expected_files": task.files,
            "device": self.device,
            "parent": self,
        }
        if self.worker_factory is BatchProcessWorker:
            kwargs["prepared"] = prepared
            kwargs["profile"] = self.profile
            kwargs["tracker"] = tracker
            kwargs["matte_refiner"] = refiner
            return self.worker_factory(task.config, **kwargs)

        try:
            params = inspect.signature(self.worker_factory).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_kw or "prepared" in params:
                kwargs["prepared"] = prepared
            elif prepared is not None:
                prepared.cleanup()
            if has_var_kw or "profile" in params:
                kwargs["profile"] = self.profile
            if has_var_kw or "tracker" in params:
                kwargs["tracker"] = tracker
            if has_var_kw or "matte_refiner" in params:
                kwargs["matte_refiner"] = refiner
        except (TypeError, ValueError):
            if prepared is not None:
                prepared.cleanup()
        return self.worker_factory(task.config, **kwargs)

    def _start_gpu_task(self, task) -> None:
        prepared = self._ready_prepared.pop(task.id, None)
        self.queue.mark_started(task)
        if prepared is not None:
            task.stage = "预备就绪，正在进入 GPU 推理…"
            task.progress = max(task.progress, 20)
            task.backup_dir = str(prepared.backup_dir) or task.backup_dir
        try:
            worker = self._build_gpu_worker(task, prepared)
            self._workers[task.id] = worker
            self._gpu_busy.add(task.id)
            worker.log_signal.connect(self._on_log, Qt.ConnectionType.QueuedConnection)
            worker.progress_signal.connect(self._on_progress, Qt.ConnectionType.QueuedConnection)
            if hasattr(worker, "gpu_released_signal"):
                worker.gpu_released_signal.connect(
                    self._on_gpu_released, Qt.ConnectionType.QueuedConnection
                )
            worker.finished_signal.connect(self._on_success, Qt.ConnectionType.QueuedConnection)
            worker.error_signal.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
            worker.cancelled_signal.connect(self._on_cancelled, Qt.ConnectionType.QueuedConnection)
            worker.finished.connect(self._on_thread_finished, Qt.ConnectionType.QueuedConnection)
            worker.start()
        except Exception as exc:
            if prepared is not None:
                prepared.cleanup()
            self._workers.pop(task.id, None)
            self._gpu_busy.discard(task.id)
            task.status, task.stage, task.error = "failed", "启动失败", str(exc)
            self._log(task.id, str(exc))
        for record in self.tasks.values():
            if record.directory_key == task.directory_key:
                self.task_changed.emit(record.id)
        self.queue_changed.emit()

    def _start_prep_task(self, task) -> None:
        if self.prep_worker_factory is None:
            return
        self.queue.mark_preparing(task)
        try:
            worker = self.prep_worker_factory(task.config, expected_files=task.files, parent=self)
            self._prep_workers[task.id] = worker
            worker.log_signal.connect(self._on_prep_log, Qt.ConnectionType.QueuedConnection)
            worker.progress_signal.connect(self._on_prep_progress, Qt.ConnectionType.QueuedConnection)
            worker.prepared_signal.connect(self._on_prep_ready, Qt.ConnectionType.QueuedConnection)
            worker.error_signal.connect(self._on_prep_error, Qt.ConnectionType.QueuedConnection)
            worker.cancelled_signal.connect(self._on_prep_cancelled, Qt.ConnectionType.QueuedConnection)
            worker.finished.connect(self._on_prep_thread_finished, Qt.ConnectionType.QueuedConnection)
            worker.start()
        except Exception as exc:
            self._prep_workers.pop(task.id, None)
            task.status, task.stage, task.error = "failed", "预备启动失败", str(exc)
            self._log(task.id, str(exc))
        self._notify(task.id)

    @Slot()
    def dispatch(self):
        if self._closing:
            return

        # 1. Stage 2: 尝试为独占 GPU 槽位分配下一个就绪或排队的任务
        wait_reason = ""
        while True:
            task, reason = self.queue.next_gpu_task(
                self._gpu_busy,
                self._ready_prepared.keys(),
                gpu_slots=self.profile.gpu_slots,
            )
            if task is None:
                wait_reason = reason
                break
            self._start_gpu_task(task)

        # 2. Stage 1: 当 GPU 正在工作时，提前在 CPU/IO 预备下一个排队任务（最多 lookahead 个）
        if self._gpu_busy and self.profile.prep_slots > 0 and self.prep_worker_factory is not None:
            while True:
                prep_task = self.queue.next_prep_task(
                    self._prep_workers.keys(),
                    self._ready_prepared.keys(),
                    max_lookahead=self.profile.prep_slots,
                )
                if prep_task is None:
                    break
                self._start_prep_task(prep_task)

        # 3. 更新仍在排队的任务的等待原因文案
        if wait_reason:
            for pending in self.tasks.values():
                if pending.status == "queued" and pending.stage != wait_reason:
                    pending.stage = wait_reason
                    self._notify(pending.id)

    def cancel(self, task_id):
        task = self.tasks.get(task_id)
        if task is None:
            return
        if task.status == "queued":
            task.status, task.stage = "cancelled", "排队任务已取消"
            self._log(task_id, task.stage)
        elif task.status == "preparing":
            prepared = self._ready_prepared.pop(task_id, None)
            if prepared is not None:
                prepared.cleanup()
                task.status, task.stage = "cancelled", "已取消"
                self._log(task_id, "预备任务已取消（原图未被修改）。")
            elif task_id in self._prep_workers:
                task.status, task.stage = "cancelling", "正在停止后台预备"
                self._prep_workers[task_id].cancel()
            else:
                task.status, task.stage = "cancelled", "已取消"
                self._log(task_id, "预备任务已取消（原图未被修改）。")
        elif task.status == "running":
            worker = self._workers.get(task_id)
            if worker is not None:
                task.status, task.stage = "cancelling", "正在安全停止"
                worker.cancel()
            else:
                task.status, task.stage = "cancelled", "已取消"
        else:
            return
        self._notify(task_id)
        self.dispatch()

    def cancel_all(self, closing=False):
        self._closing = self._closing or closing
        # 优先取消排队任务，防止释放槽位时被重新派发
        for task in list(self.tasks.values()):
            if task.status == "queued":
                task.status, task.stage = "cancelled", "排队任务已取消"
                self._log(task.id, task.stage)
                self._notify(task.id)
        for task in list(self.tasks.values()):
            if task.status in {"preparing", "running"}:
                self.cancel(task.id)
        # 兜底清理任何残留的预备临时目录
        for task_id, prepared in list(self._ready_prepared.items()):
            prepared.cleanup()
            self._ready_prepared.pop(task_id, None)
        if closing and not self._gpu_busy:
            self._release_resident_models()

    def can_restore(self, task_id):
        return (
            not self._closing
            and task_id not in self._workers
            and task_id not in self._prep_workers
            and task_id not in self._ready_prepared
            and self.queue.can_restore(task_id)
        )

    def restore(self, task_id, *, remove_backup: bool = False):
        if not self.can_restore(task_id):
            raise ValueError("任务已变化或目录仍在使用，暂时不能还原")
        task = self.tasks[task_id]
        worker = RestoreWorker(task, self, remove_backup=remove_backup)
        self._restores[task_id] = worker
        task.status, task.stage, task.error = "restoring", "正在校验并还原原图…", ""
        worker.finished.connect(self._restore_done, Qt.ConnectionType.QueuedConnection)
        try:
            worker.start()
        except Exception:
            self._restores.pop(task_id)
            task.status, task.stage, task.progress, task.error = worker.previous
            worker.deleteLater()
            raise
        self._notify(task_id)

    @Slot()
    def _restore_done(self):
        worker = self.sender()
        task = self.tasks[worker.task_id]
        self._restores.pop(task.id)
        if worker.error:
            task.status, task.stage, task.progress, task.error = worker.previous
            self._log(task.id, "还原失败：" + worker.error)
        else:
            task.status, task.stage = "restored", f"已还原 {len(task.replacements)} 张原图"
            task.results_valid = False
            task.progress = 100
            if worker.remove_backup:
                self._log(task.id, task.stage + "，已清理原备份目录")
            else:
                self._log(task.id, task.stage + "，备份保留于 " + task.backup_dir)
        worker.deleteLater()
        self._notify(task.id)
        self.restore_finished.emit(task.id, worker.error)

    def remove(self, task_id):
        if (
            task_id in self._workers
            or task_id in self._prep_workers
            or task_id in self._ready_prepared
            or task_id in self._restores
        ):
            return False
        if self.queue.remove(task_id):
            self.task_removed.emit(task_id)
            self.queue_changed.emit()
            return True
        return False

    def _sender_task(self):
        worker = self.sender()
        return next((self.tasks[i] for i, w in self._workers.items() if w is worker), None)

    def _sender_prep_task(self):
        worker = self.sender()
        return next((self.tasks[i] for i, w in self._prep_workers.items() if w is worker), None)

    # --- Stage 1 PrepWorker 槽函数 ---

    @Slot(str)
    def _on_prep_log(self, message):
        task = self._sender_prep_task()
        if task:
            self._log(task.id, message)
            self.task_changed.emit(task.id)

    @Slot(int, str)
    def _on_prep_progress(self, pct, stage):
        task = self._sender_prep_task()
        if task:
            task.progress = max(task.progress, min(20, pct))
            if task.status != "cancelling":
                task.stage = stage
            self.task_changed.emit(task.id)

    @Slot(object)
    def _on_prep_ready(self, prepared):
        task = self._sender_prep_task()
        if task is None or self._closing or task.status not in {"preparing", "queued"}:
            if prepared is not None:
                prepared.cleanup()
            if task is not None and task.status == "cancelling":
                task.status, task.stage = "cancelled", "已取消"
                self._log(task.id, "任务已取消（原图未被修改）。")
                self._notify(task.id)
            return
        self._ready_prepared[task.id] = prepared
        task.backup_dir = str(prepared.backup_dir) or task.backup_dir
        task.progress = max(task.progress, 20)
        task.stage = "预备完成，等待 GPU 槽位"
        self._notify(task.id)
        self.dispatch()

    @Slot(str)
    def _on_prep_error(self, message):
        task = self._sender_prep_task()
        if task:
            task.status, task.stage, task.error = "failed", "预备失败", message
            self._log(task.id, message)
            self._notify(task.id)

    @Slot(str)
    def _on_prep_cancelled(self, message):
        task = self._sender_prep_task()
        if task:
            task.status, task.stage = "cancelled", "已取消"
            self._log(task.id, message)
            self._notify(task.id)

    @Slot()
    def _on_prep_thread_finished(self):
        task = self._sender_prep_task()
        if not task:
            return
        worker = self._prep_workers.pop(task.id)
        task.backup_dir = getattr(worker, "backup_dir", "") or task.backup_dir
        if (
            task.status in {"preparing", "cancelling"}
            and task.id not in self._ready_prepared
            and task.id not in self._workers
        ):
            if task.status == "cancelling":
                task.status, task.stage = "cancelled", "已取消"
            else:
                task.status, task.stage = "failed", "预备线程异常退出"
                self._log(task.id, task.stage)
        worker.deleteLater()
        self._notify(task.id)
        self.dispatch()

    # --- Stage 2 & 3 BatchProcessWorker 槽函数 ---

    @Slot(str)
    def _on_log(self, message):
        task = self._sender_task()
        if task:
            self._log(task.id, message)
            self.task_changed.emit(task.id)

    @Slot(int, str)
    def _on_progress(self, pct, stage):
        task = self._sender_task()
        if task:
            task.progress = max(task.progress, min(100, pct))
            if task.status != "cancelling":
                task.stage = stage
            self.task_changed.emit(task.id)

    @Slot()
    def _on_gpu_released(self):
        task = self._sender_task()
        if task is None:
            return
        if task.id in self._gpu_busy:
            self._gpu_busy.discard(task.id)
            if self._closing:
                self._release_resident_models()
            else:
                self.dispatch()

    @Slot(str, list)
    def _on_success(self, backup, paths):
        task = self._sender_task()
        if task:
            task.status, task.stage, task.progress = "completed", "处理完成", 100
            task.backup_dir, task.processed_paths = backup, paths
            self._notify(task.id)

    @Slot(str)
    def _on_error(self, message):
        task = self._sender_task()
        if task:
            task.status, task.stage, task.error = "failed", "处理失败", message
            self._log(task.id, message)
            if "out of memory" in message.lower() or "显存不足" in message:
                self.queue.serial_after_oom = True
                # OOM 保护：降级为最小切片且不常驻显存，避免后续任务再次爆显存
                self.profile = VRAMProfile(
                    device_type=self.profile.device_type,
                    total_bytes=self.profile.total_bytes,
                    free_bytes=self.profile.free_bytes,
                    tier="low",
                    gpu_slots=1,
                    prep_slots=self.profile.prep_slots,
                    vitmatte_batch_size=1,
                    keep_sam2_resident=False,
                    keep_vitmatte_resident=False,
                    write_queue_size=self.profile.write_queue_size,
                )
                self._log(task.id, "触发显存保护：后续任务将关闭模型常驻并降至单切片模式。")
            self._notify(task.id)

    @Slot(str)
    def _on_cancelled(self, message):
        task = self._sender_task()
        if task:
            task.status, task.stage = "cancelled", "已取消"
            self._log(task.id, message)
            self._notify(task.id)

    @Slot()
    def _on_thread_finished(self):
        task = self._sender_task()
        if not task:
            return
        worker = self._workers.pop(task.id)
        self._gpu_busy.discard(task.id)
        task.replacements = tuple(getattr(worker, "replacements", ()))
        task.backup_dir = getattr(worker, "backup_dir", "") or task.backup_dir
        if task.status in ACTIVE:
            task.status, task.stage = "failed", "工作线程异常退出"
            self._log(task.id, task.stage)
        worker.deleteLater()
        if (self._closing or self.queue.serial_after_oom) and not self._gpu_busy:
            self._release_resident_models()
        self._notify(task.id)
        self.dispatch()
