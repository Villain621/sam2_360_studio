"""Restore only the images actually replaced by a particular worker."""
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.digest()


@dataclass(frozen=True)
class Replacement:
    name: str
    original: bytes
    output: bytes


def _verify(path, expected):
    if (path.is_symlink() or not path.is_file() or path.resolve() != path
            or digest(path) != expected):
        raise ValueError(f"文件缺失、已修改或路径异常，停止还原：{path}")


def restore_images(directory, backup_dir, replacements):
    root, backup = Path(directory), Path(backup_dir)
    if (not replacements or not root.is_absolute() or root.resolve() != root
            or backup.parent != root or backup.resolve() != backup or not backup.is_dir()):
        raise ValueError("备份目录无效或没有可还原的图片")
    work = Path(tempfile.mkdtemp(prefix=".sam2-restore-", dir=root))
    keep = False
    committed = []
    try:
        # Stage both versions before touching any output. A full disk or
        # an incomplete backup must not leave a half-restored sequence.
        staged = work / "originals"
        rollback = work / "outputs"
        staged.mkdir()
        rollback.mkdir()
        for entry in replacements:
            name = entry.name
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("图片名称无效")
            for source, target, expected in (
                (backup / name, staged / name, entry.original),
                (root / name, rollback / name, entry.output),
            ):
                if source.is_symlink() or source.resolve() != source or not source.is_file():
                    raise ValueError(f"文件缺失或路径异常：{source}")
                shutil.copy2(source, target)
                _verify(target, expected)
        try:
            for entry in replacements:
                target = root / entry.name
                _verify(target, entry.output)
                os.replace(staged / entry.name, target)
                committed.append(entry)
        except Exception as exc:
            for entry in reversed(committed):
                try:
                    target = root / entry.name
                    _verify(target, entry.original)
                    os.replace(rollback / entry.name, target)
                except Exception:
                    keep = True
            if keep:
                raise RuntimeError(f"回滚未完成，请检查原图备份和暂存目录 {work}") from exc
            raise
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
