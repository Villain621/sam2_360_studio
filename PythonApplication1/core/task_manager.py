"""Qt task orchestration. Every worker owns an independent predictor/state."""
from __future__ import annotations

from datetime import datetime

import torch
from PySide6.QtCore import QThread, QObject, QTimer, Qt, Signal, Slot

from config import ProcessConfig
from core.task_scheduler import ACTIVE, GPUStats, GIB, TaskQueue
from core.worker import BatchProcessWorker
from core.restore import restore_images
from core.history import History


class RestoreWorker(QThread):
    def __init__(self, task, parent):
        super().__init__(parent)
        self.task_id = task.id
        self.previous = task.status, task.stage, task.progress, task.error
        self.args = task.directory, task.backup_dir, task.replacements
        self.error = ""

    def run(self):
        try:
            restore_images(*self.args)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class BatchTaskManager(QObject):
    restore_finished = Signal(int, str)
    history_changed = Signal()
    history_error = Signal(str)
    task_changed = Signal(int)
    task_added = Signal(int)
    task_removed = Signal(int)
    queue_changed = Signal()

    def __init__(self, parent=None, worker_factory=BatchProcessWorker, device=None, stats_provider=None, history_path=":memory:"):
        super().__init__(parent)
        self.queue = TaskQueue()
        self.history = History(history_path)
        self.queue.next_id = self.history.db.execute("SELECT COALESCE(MAX(id),0)+1 FROM tasks").fetchone()[0]
        self._historic = set()
        self.worker_factory = worker_factory
        self._workers = {}
        self._restores = {}
        self.device = device or self._select_device()
        self._stats_provider = stats_provider or self._gpu_stats
        self._closing = False
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1500)
        self._poll_timer.timeout.connect(self.dispatch)
        self._poll_timer.start()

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
            return GPUStats(free, total, torch.cuda.memory_reserved(self.device), torch.cuda.memory_allocated(self.device))
        except Exception:
            # No guess at concurrent capacity if telemetry fails.
            return None

    @property
    def tasks(self):
        return self.queue.tasks

    @property
    def has_active_tasks(self):
        return bool(self._workers or self.queue.active())

    @property
    def running_count(self):
        return len(self._workers)

    def device_summary(self):
        if self.device.type == "cuda":
            stats = self._stats_provider()
            if stats:
                return f"GPU: {stats.free / GIB:.1f}/{stats.total / GIB:.1f} GiB free"
            return "GPU: serial"
        return f"{self.device.type.upper()}: serial"

    def submit(self, config: ProcessConfig, expected=None):
        if self._closing:
            raise RuntimeError("程序正在中止所有任务。")
        task = self.queue.submit(config, expected)
        # Assign the persistent ID before publishing the task to Qt.
        self.tasks.pop(task.id)
        task.id = self.history.register(task)
        self.queue.next_id = task.id + 1
        self.tasks[task.id] = task
        self._log(task.id, f"提交任务：{task.directory}；{len(task.files)} 张图片")
        self.task_added.emit(task.id)
        self.dispatch()
        return task.id

    def _log(self, task_id, message):
        task = self.tasks.get(task_id)
        if task is not None:
            task.logs.append(f"[{datetime.now():%H:%M:%S}] {message}")

    def _record(self, task):
        try:
            self.history.save(task)
        except Exception as exc:
            self._log(task.id, f"历史记录保存失败：{exc}")
            self.history_error.emit(str(exc))
        self.history_changed.emit()

    def _notify(self, task_id):
        self.task_changed.emit(task_id)
        self.queue_changed.emit()

    @Slot()
    def dispatch(self):
        if self._closing:
            return
        while True:
            task, reason = self.queue.next_task(self._workers.keys(), self.device.type, self._stats_provider())
            if task is None:
                pending = next((t for t in self.tasks.values() if t.status == "queued"), None)
                if pending is not None and pending.stage != reason:
                    pending.stage = reason
                    self._notify(pending.id)
                break
            try:
                self.history.started(task)
            except Exception as exc:
                task.status, task.stage, task.error = "failed", "任务日志不可写", str(exc)
                self._record(task)
                self._notify(task.id)
                continue
            self.queue.mark_started(task)
            self.history_changed.emit()
            if reason:
                self._log(task.id, reason)
            try:
                worker = self.worker_factory(task.config, expected_files=task.files, device=self.device, parent=self)
                self._workers[task.id] = worker
                worker.log_signal.connect(self._on_log, Qt.ConnectionType.QueuedConnection)
                worker.progress_signal.connect(self._on_progress, Qt.ConnectionType.QueuedConnection)
                worker.finished_signal.connect(self._on_success, Qt.ConnectionType.QueuedConnection)
                worker.error_signal.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
                worker.cancelled_signal.connect(self._on_cancelled, Qt.ConnectionType.QueuedConnection)
                worker.finished.connect(self._on_thread_finished, Qt.ConnectionType.QueuedConnection)
                worker.start()
            except Exception as exc:
                self._workers.pop(task.id, None)
                task.status, task.stage, task.error = "failed", "启动失败", str(exc)
                self._log(task.id, str(exc))
                self._record(task)
            # Also refresh older results which may now be superseded.
            for record in self.tasks.values():
                if record.directory_key == task.directory_key:
                    self.task_changed.emit(record.id)
            self.queue_changed.emit()

    def cancel(self, task_id):
        task = self.tasks.get(task_id)
        if task is None:
            return
        if task.status == "queued":
            task.status, task.stage = "cancelled", "排队任务已取消"
            self._log(task_id, task.stage)
            self._record(task)
        elif task.status == "running":
            task.status, task.stage = "cancelling", "正在安全停止"
            self._workers[task_id].cancel()
        else:
            return
        self._notify(task_id)
        self.dispatch()

    def cancel_all(self, closing=False):
        self._closing = self._closing or closing
        # Cancel every queued task before stopping running tasks.
        for task in list(self.tasks.values()):
            if task.status == "queued":
                task.status, task.stage = "cancelled", "排队任务已取消"
                self._log(task.id, task.stage)
                self._record(task)
                self._notify(task.id)
        for task in list(self.tasks.values()):
            if task.status == "running":
                self.cancel(task.id)

    def can_restore(self, task_id):
        return not self._closing and task_id not in self._workers and self.queue.can_restore(task_id)

    def restore_history(self, task_id):
        record = self.history.load(task_id)
        if task_id not in self.tasks:
            self._historic.add(task_id)
            self.tasks[task_id] = record
        try:
            self.restore(task_id)
        except Exception:
            self._forget_historic(task_id)
            raise

    def _forget_historic(self, task_id):
        if task_id in self._historic and task_id not in self._restores:
            self._historic.remove(task_id)
            self.tasks.pop(task_id, None)

    def restore(self, task_id):
        if not self.can_restore(task_id):
            raise ValueError("任务已变化或目录仍在使用，暂时不能还原")
        task = self.tasks[task_id]
        worker = RestoreWorker(task, self)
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
            self._log(task.id, task.stage + "，备份保留于 " + task.backup_dir)
        worker.deleteLater()
        self._record(task)
        self._notify(task.id)
        self.restore_finished.emit(task.id, worker.error)
        self._forget_historic(task.id)

    def remove(self, task_id):
        if task_id in self._workers:
            return
        if self.queue.remove(task_id):
            self.task_removed.emit(task_id)
            self.queue_changed.emit()

    def _sender_task(self):
        worker = self.sender()
        return next((self.tasks[i] for i, w in self._workers.items() if w is worker), None)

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
                self._log(task.id, "触发显存保护：后续任务仅单任务运行，不会自动重复覆盖原图。")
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
        task.replacements = tuple(getattr(worker, "replacements", ()))
        task.backup_dir = getattr(worker, "backup_dir", "") or task.backup_dir
        if task.status in ACTIVE:
            task.status, task.stage = "failed", "工作线程异常退出"
            self._log(task.id, task.stage)
        worker.deleteLater()
        self._record(task)
        self._notify(task.id)
        self.dispatch()
