"""Pure-Python task snapshots, startup VRAM profiling, and pipeline scheduling."""
from __future__ import annotations

import copy
import os
import string
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from config import DEFAULT_PRODUCT_NAME_TEMPLATE, ProcessConfig
from core.restore import Replacement
from core.file_manager import backup_name, scan_image_sequence

GIB = 1024 ** 3
ACTIVE = {"queued", "preparing", "running", "cancelling", "restoring"}
TERMINAL = {"completed", "cancelled", "failed", "restored"}


@dataclass(frozen=True)
class VRAMProfile:
    """Startup hardware profile locking GPU residency, tile batch size, and pipeline slots."""
    device_type: str
    total_bytes: int = 0
    free_bytes: int = 0
    tier: str = "cpu"                # "cpu" | "low" (<=6G) | "medium" (6-14G) | "high" (>=14G)
    gpu_slots: int = 1
    prep_slots: int = 1
    vitmatte_batch_size: int = 1
    keep_sam2_resident: bool = False
    keep_vitmatte_resident: bool = False
    write_queue_size: int = 4

    @classmethod
    def from_device(cls, device_type: str, total_bytes: int = 0, free_bytes: int = 0) -> "VRAMProfile":
        dtype = (device_type or "cpu").lower()
        if dtype != "cuda" or total_bytes <= 0:
            return cls(
                device_type=dtype,
                total_bytes=max(0, int(total_bytes)),
                free_bytes=max(0, int(free_bytes)),
                tier="cpu" if dtype == "cpu" else "low",
                gpu_slots=1,
                prep_slots=1,
                vitmatte_batch_size=1,
                keep_sam2_resident=False,
                keep_vitmatte_resident=False,
            )
        total_gib = total_bytes / float(GIB)
        if total_gib <= 6.5:
            return cls(
                device_type="cuda",
                total_bytes=int(total_bytes),
                free_bytes=int(free_bytes),
                tier="low",
                gpu_slots=1,
                prep_slots=1,
                vitmatte_batch_size=2,
                keep_sam2_resident=False,
                keep_vitmatte_resident=False,
            )
        if total_gib < 14.5:
            return cls(
                device_type="cuda",
                total_bytes=int(total_bytes),
                free_bytes=int(free_bytes),
                tier="medium",
                gpu_slots=1,
                prep_slots=1,
                vitmatte_batch_size=4,
                keep_sam2_resident=True,
                keep_vitmatte_resident=False,
            )
        return cls(
            device_type="cuda",
            total_bytes=int(total_bytes),
            free_bytes=int(free_bytes),
            tier="high",
            gpu_slots=1,
            prep_slots=1,
            vitmatte_batch_size=8,
            keep_sam2_resident=True,
            keep_vitmatte_resident=True,
        )

    def summary(self, english: bool = False) -> str:
        if self.device_type != "cuda":
            label = self.device_type.upper()
            return f"{label}: pipeline" if english else f"{label} 流水线模式"
        if self.total_bytes <= 0:
            return "GPU: pipeline" if english else "GPU 流水线模式"
        gib = self.total_bytes / float(GIB)
        if english:
            tier_en = {"low": "Low VRAM", "medium": "Balanced", "high": "Resident"}.get(self.tier, "Pipeline")
            return f"GPU: {gib:.1f} GiB ({tier_en} · tile×{self.vitmatte_batch_size})"
        tier_zh = {"low": "低显存流水线", "medium": "中显存流水线", "high": "大显存常驻流水线"}.get(self.tier, "流水线")
        return f"显卡 {gib:.1f} GiB（{tier_zh} · 切片×{self.vitmatte_batch_size}）"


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


PRODUCT_NAME_FIELDS = frozenset({"id", "auto", "folder", "parent", "grandparent", "path"})


def format_product_name(
    template: str,
    task_id: int,
    directory: str,
    auto_name: str = "",
) -> str:
    """Format a task queue Product display label from a user-defined template."""
    raw = template if template is not None else DEFAULT_PRODUCT_NAME_TEMPLATE
    if not raw or not raw.strip():
        raise ValueError("显示模板不能为空。")
    try:
        parsed = list(string.Formatter().parse(raw))
    except ValueError as exc:
        raise ValueError("花括号格式不正确，请检查占位符。") from exc
    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if field_name not in PRODUCT_NAME_FIELDS or format_spec or conversion:
            raise ValueError(
                "仅支持占位符：{id}、{auto}、{folder}、{parent}、{grandparent}、{path}。"
            )
    path = Path(directory)
    folder = path.name or str(path)
    parent = path.parent.name or folder
    grandparent = path.parent.parent.name or parent
    rendered = raw.format(
        id=task_id,
        auto=auto_name or folder,
        folder=folder,
        parent=parent,
        grandparent=grandparent,
        path=str(path),
    ).strip()
    if not rendered:
        raise ValueError("模板渲染结果不能为空。")
    return rendered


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

    def next_prep_task(self, preparing_ids, ready_ids, max_lookahead: int = 1) -> Optional[TaskRecord]:
        """Pick the earliest queued task to pre-prepare on CPU/IO while GPU is busy."""
        in_prep_or_ready = len(set(preparing_ids) | set(ready_ids))
        if in_prep_or_ready >= max_lookahead:
            return None
        return next((t for t in self.tasks.values() if t.status == "queued"), None)

    def next_gpu_task(self, gpu_busy_ids, ready_ids, gpu_slots: int = 1) -> Tuple[Optional[TaskRecord], str]:
        """FIFO single-GPU-slot admission. Prefers already-prepared tasks in FIFO order."""
        if len(list(gpu_busy_ids)) >= max(1, gpu_slots):
            return None, "等待当前 GPU 推理完成"
        ready_set = set(ready_ids)
        # Preserve strict FIFO: if the oldest non-started task is already prepared, launch it;
        # if it is currently preparing on CPU, wait briefly so we don't reorder behind it.
        for task in self.tasks.values():
            if task.id in ready_set and task.status in {"queued", "preparing"}:
                return task, ""
            if task.status == "preparing":
                return None, "正在后台预备当前任务…"
            if task.status == "queued":
                return task, ""
        return None, ""

    def next_task(self, running_ids, device_type: str, stats: Optional[GPUStats]) -> Tuple[Optional[TaskRecord], str]:
        """Legacy FIFO admission kept for compatibility; single-GPU pipeline uses next_gpu_task."""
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
        if not running:
            return pending, "估算超出可用预算，本程序独占 GPU 运行一个任务，仍可能显存不足"
        return None, "等待当前 GPU 任务结束或显存释放"

    def mark_preparing(self, task: TaskRecord) -> None:
        task.status = "preparing"
        task.stage = "正在后台预备…"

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
