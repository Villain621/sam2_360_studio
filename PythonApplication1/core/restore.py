"""Restore only the images actually replaced by a particular worker."""
import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from core.prb_backup import is_prb_file, list_prb_backups, restore_from_prb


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


def restore_images(directory, backup_dir, replacements, *, remove_backup=False):
    root, backup = Path(directory), Path(backup_dir)
    if is_prb_file(backup):
        if (not replacements or not root.is_absolute() or root.resolve() != root
                or backup.parent != root or backup.resolve() != backup):
            raise ValueError("备份文件无效或没有可还原的图片")
        restore_from_prb(backup, root, replacements=replacements, remove_backup=remove_backup)
        return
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
            if remove_backup:
                for entry in committed:
                    _verify(root / entry.name, entry.original)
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
        if remove_backup:
            # Remove the backup folder only after every restored file is verified and no extra files exist.
            entries = list(backup.iterdir())
            restored_names = {entry.name for entry in replacements}
            if all(p.is_file() and not p.is_symlink() and p.name in restored_names for p in entries):
                shutil.rmtree(backup)
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def list_backup_folders(directory, extensions):
    """Return top-level .prb archives and legacy backup subfolders, newest first."""
    root = Path(directory)
    if not root.is_dir():
        return []
    found = [(mtime, path, count) for path, count, mtime in list_prb_backups(directory)]
    for child in root.iterdir():
        if not child.is_dir() or child.is_symlink():
            continue
        images = [p for p in child.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in extensions]
        if images:
            found.append((child.stat().st_mtime, child, len(images)))
    found.sort(key=lambda item: item[0], reverse=True)
    return [(path, count, mtime) for mtime, path, count in found]


def restore_from_backup_folder(backup_dir, extensions, target_dir=None, remove_backup=None):
    """
    Restore original images from a .prb archive or legacy backup folder.
    .prb archives are kept by default (so re-processing reuses them without duplicating backups);
    legacy backup folders are removed by default after verified restore.
    """
    backup = Path(backup_dir).resolve()
    if is_prb_file(backup):
        target = Path(target_dir).resolve() if target_dir else backup.parent
        keep_or_remove = False if remove_backup is None else bool(remove_backup)
        return restore_from_prb(backup, target, remove_backup=keep_or_remove)
    should_remove = True if remove_backup is None else bool(remove_backup)
    target = Path(target_dir).resolve() if target_dir else backup.parent
    if not backup.is_dir() or not target.is_dir() or backup == target:
        raise ValueError("备份目录或目标目录无效")
    sources = sorted(
        (p for p in backup.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in extensions),
        key=lambda p: p.name.lower(),
    )
    if not sources:
        raise ValueError("所选备份目录中没有支持的图片文件")
    work = Path(tempfile.mkdtemp(prefix=".sam2-restore-", dir=target))
    staged = work / "originals"
    rollback = work / "previous"
    staged.mkdir()
    rollback.mkdir()
    keep = False
    committed = []
    had_existing = {}
    expected_digests = {}
    try:
        for src in sources:
            src_digest = digest(src)
            expected_digests[src.name] = src_digest
            dst_staged = staged / src.name
            shutil.copy2(src, dst_staged)
            _verify(dst_staged, src_digest)
            cur = target / src.name
            if cur.exists():
                if cur.is_symlink() or not cur.is_file():
                    raise ValueError(f"目标路径异常：{cur}")
                shutil.copy2(cur, rollback / src.name)
                had_existing[src.name] = True
            else:
                had_existing[src.name] = False
        try:
            for src in sources:
                os.replace(staged / src.name, target / src.name)
                committed.append(src.name)
            for name in committed:
                _verify(target / name, expected_digests[name])
        except Exception as exc:
            for name in reversed(committed):
                try:
                    cur = target / name
                    if had_existing[name]:
                        os.replace(rollback / name, cur)
                    else:
                        cur.unlink(missing_ok=True)
                except Exception:
                    keep = True
            if keep:
                raise RuntimeError(f"回滚未完成，请检查原图备份和暂存目录 {work}") from exc
            raise
        if should_remove:
            # Remove the backup folder only after every restored file is verified.
            entries = list(backup.iterdir())
            restored_names = {src.name for src in sources}
            if all(p.is_file() and p.name in restored_names for p in entries):
                shutil.rmtree(backup)
        return committed
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
