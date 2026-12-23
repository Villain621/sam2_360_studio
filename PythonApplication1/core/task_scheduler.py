"""Pure-Python task snapshots and conservative resource admission policy."""
from __future__ import annotations

import copy
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from config import ProcessConfig
from core.restore import Replacement
from core.file_manager import backup_name, scan_image_sequence

GIB = 1024 ** 3
ACTIVE = {"queued", "running", "cancelling", "restoring"}
TERMINAL = {"completed", "cancelled", "failed", "restored"}


@dataclass(frozen=True)
class FileSnapshot:
    path: Path
    size: int
    mtime_ns: int

    @classmethod
    def capture(cls, path: Path) -> "FileSnapshot":
        path = Path(os.path.abspath(path))
        stat = path.stat()
        return cls(path, stat.st_size, stat.st_mtime_ns)


def capture_sequence(folder: str) -> Tuple[FileSnapshot, ...]:
    return tuple(FileSnapshot.capture(path) for path in scan_image_sequence(folder))


def validate_sequence(folder: str, expected: Tuple[FileSnapshot, ...]) -> None:
    if capture_sequence(folder) != expected:
        raise RuntimeError("图片序列自提交/标注后已发生变化，请重新加载、确认标注并提交。")


def estimate_gpu_bytes(config: ProcessConfig, frame_count: int) -> int:
    """Admission estimate, not a measured guarantee; deliberately conservative."""
    model_name = (Path(config.local_checkpoint).name if config.local_checkpoint else config.model_id).lower()
    if "tiny" in model_name:
        base = 3.5
    elif "small" in model_name:
        base = 4.0
    elif "base" in model_name:
        base = 5.0
    else:
        base = 6.0
    # Inference state, temporal masks and per-frame video tensors.
    per_frame_mib = 6 if config.offload_video_to_cpu else 22
    high_res = max(0.0, (config.infer_max_size - 1536) / 1536.0) * 1.5
    large_tiles = max(0.0, (config.vitmatte_tile_size / 512.0) ** 2 - 1) * 1.0
    return int((base + high_res + large_tiles) * GIB + frame_count * per_frame_mib * 1024 ** 2)


@dataclass
class TaskRecord:
    id: int
    config: ProcessConfig
    files: Tuple[FileSnapshot, ...]
    gpu_bytes: int
    status: str = "queued"
    stage: str = "等待调度"
    progress: int = 0
    backup_dir: str = ""
    processed_paths: List[str] = field(default_factory=list)
    logs: Deque[str] = field(default_factory=lambda: deque(maxlen=1000))
    error: str = ""
    results_valid: bool = True
    replacements: Tuple[Replacement, ...] = ()

    @property
    def directory(self) -> str:
        return self.config.input_dir

    @property
    def name(self) -> str:
        return Path(self.directory).name or self.directory

    @property
    def directory_key(self) -> str:
        return os.path.normcase(os.path.realpath(self.directory))


@dataclass(frozen=True)
class GPUStats:
    free: int
    total: int
    reserved: int = 0
    allocated: int = 0

    @property
    def capacity(self) -> int:
        # Other processes and non-Torch CUDA allocations are excluded.
        return min(self.total, self.free + self.reserved)

    @property
    def headroom(self) -> int:
        return max(1 * GIB, int(self.total * 0.12))


def task_display_names(tasks):
    """Shortest unique suffix per distinct path. Task IDs distinguish reruns."""
    paths = {task.id: Path(task.directory) for task in tasks}
    parts = {path: path.parts for path in set(paths.values())}
    counts = {}
    for components in parts.values():
        for depth in range(1, len(components) + 1):
            key = tuple(c.casefold() for c in components[-depth:])
            counts[key] = counts.get(key, 0) + 1
    names = {}
    for task_id, path in paths.items():
        components = parts[path]
        for depth in range(1, len(components) + 1):
            suffix = components[-depth:]
            if counts[tuple(c.casefold() for c in suffix)] == 1:
                break
        names[task_id] = " / ".join(suffix)
    return names


class TaskQueue:
    def __init__(self):
        self.tasks: Dict[int, TaskRecord] = {}
        self.next_id = 1
        self.serial_after_oom = False

    def submit(self, config: ProcessConfig, expected: Optional[Tuple[FileSnapshot, ...]] = None) -> TaskRecord:
        snapshot = copy.deepcopy(config)
        snapshot.input_dir = os.path.realpath(snapshot.input_dir)
        backup_name(snapshot.input_dir, snapshot.backup_template)
        files = capture_sequence(snapshot.input_dir)
        if not files:
            raise ValueError("输入目录中没有可处理的图片。")
        if expected is not None and files != expected:
            raise ValueError("图片序列已改变，请重新加载目录并检查关键帧标注。")
        key = os.path.normcase(snapshot.input_dir)
        if any(t.directory_key == key and t.status in ACTIVE for t in self.tasks.values()):
            raise ValueError("该目录已有排队或运行中的任务，不能同时覆盖相同文件。")
        task = TaskRecord(self.next_id, snapshot, files, estimate_gpu_bytes(snapshot, len(files)))
        self.tasks[task.id] = task
        self.next_id += 1
        return task

    def active(self) -> List[TaskRecord]:
        return [t for t in self.tasks.values() if t.status in ACTIVE]

    def next_task(self, running_ids, device_type: str, stats: Optional[GPUStats]) -> Tuple[Optional[TaskRecord], str]:
        """FIFO admission. No worker/Qt dependencies; running includes threads still exiting."""
        pending = next((t for t in self.tasks.values() if t.status == "queued"), None)
        if pending is None:
            return None, ""
        running = [self.tasks[i] for i in running_ids if i in self.tasks]
        if device_type != "cuda":
            return (pending, "") if not running else (None, "等待 CPU / MPS 工作槽")
        if stats is None:
            return (pending, "显存监测不可用，使用串行模式") if not running else (None, "显存保护：等待当前 GPU 任务结束")
        if self.serial_after_oom and running:
            return None, "显存保护：等待当前 GPU 任务结束"
        if len(running) >= 3:
            return None, "已达到自动并发上限（3）"
        reservation = sum(t.gpu_bytes for t in running)
        committed = max(reservation, stats.allocated)
        need = pending.gpu_bytes
        if committed + need + stats.headroom <= stats.capacity:
            return pending, "显存保护：使用串行模式" if self.serial_after_oom else ""
        # Estimates gate concurrency only. Never indefinitely queue the first
        # worker over a prediction, even when desktop apps use part of a 4 GiB GPU.
        if not running:
            return pending, "估算超出可用预算，本程序独占 GPU 运行一个任务，仍可能显存不足"
        return None, "等待当前 GPU 任务结束或显存释放"

    def mark_started(self, task: TaskRecord) -> None:
        # Older results in the same directory reference mutable output paths.
        for previous in self.tasks.values():
            if previous.id != task.id and previous.directory_key == task.directory_key:
                previous.results_valid = False
        task.status = "running"
        task.stage = "正在启动"

    def can_restore(self, task_id):
        task = self.tasks.get(task_id)
        return bool(task and task.status in {"completed", "failed", "cancelled"}
                    and task.results_valid and task.backup_dir and task.replacements
                    and not any(t.directory_key == task.directory_key for t in self.active()))

    def remove(self, task_id: int) -> bool:
        task = self.tasks.get(task_id)
        if task is None or task.status not in TERMINAL:
            return False
        del self.tasks[task_id]
        return True
