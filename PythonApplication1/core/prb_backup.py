"""Photo Robot Backup (.prb) single-file lossless archive with SHA256 manifest and auto-reuse."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Dict, List, Optional, Tuple
import zipfile

PRB_EXTENSION = ".prb"
PRB_MAGIC = "PRB"
PRB_VERSION = 1
PRB_MANIFEST_NAME = "prb_manifest.json"
PRB_IMAGES_PREFIX = "images/"


@dataclass(frozen=True)
class PrbImageRef:
    """Reference to an original image stored inside a .prb archive (O(1) random access)."""
    prb_path: Path
    filename: str


def is_prb_file(path: Path) -> bool:
    try:
        p = Path(path)
        return p.is_file() and not p.is_symlink() and p.suffix.lower() == PRB_EXTENSION
    except OSError:
        return False


def prb_filename(base_name: str) -> str:
    """Ensure a portable backup base name ends with .prb."""
    clean = base_name.strip()
    if clean.lower().endswith(PRB_EXTENSION):
        return clean[:-len(PRB_EXTENSION)] + PRB_EXTENSION
    return clean + PRB_EXTENSION


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _sha256_file(path: Path) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def read_prb_manifest(prb_path: Path) -> dict:
    """Read and validate prb_manifest.json from a .prb archive."""
    path = Path(prb_path)
    if not is_prb_file(path):
        raise ValueError(f"无效的 .prb 备份文件：{path}")
    try:
        with zipfile.ZipFile(path, "r") as zf:
            raw = zf.read(PRB_MANIFEST_NAME)
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError(f"无法读取 .prb 备份清单：{path}") from exc
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f".prb 清单格式损坏：{path}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != PRB_MAGIC:
        raise ValueError(f"不是有效的 Photo Robot Backup (.prb) 文件：{path}")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f".prb 备份文件不包含任何图片记录：{path}")
    files_by_name: Dict[str, Tuple[int, bytes]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f".prb 清单条目无效：{path}")
        name = entry.get("name")
        size = entry.get("size")
        sha_hex = entry.get("sha256")
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name in (".", "..")
            or not isinstance(size, int)
            or size < 0
            or not isinstance(sha_hex, str)
        ):
            raise ValueError(f".prb 清单条目无效：{path}")
        try:
            sha_bytes = bytes.fromhex(sha_hex)
        except ValueError as exc:
            raise ValueError(f".prb 校验和无效：{path}") from exc
        if len(sha_bytes) != 32:
            raise ValueError(f".prb 校验和长度无效：{path}")
        files_by_name[name] = (size, sha_bytes)
    manifest["files_by_name"] = files_by_name
    return manifest


def read_prb_image_bytes(prb_path: Path, filename: str) -> bytes:
    """Read a single original image's bytes directly from a .prb archive without extraction."""
    if not filename or Path(filename).name != filename or filename in (".", ".."):
        raise ValueError(f"无效的图片文件名：{filename}")
    with zipfile.ZipFile(prb_path, "r") as zf:
        return zf.read(f"{PRB_IMAGES_PREFIX}{filename}")


def list_prb_backups(directory: str) -> List[Tuple[Path, int, float]]:
    """List valid top-level .prb backup files inside directory, newest first."""
    root = Path(directory)
    if not root.is_dir():
        return []
    found: List[Tuple[float, Path, int]] = []
    for child in root.iterdir():
        if not is_prb_file(child):
            continue
        try:
            manifest = read_prb_manifest(child)
            count = len(manifest["files_by_name"])
            if count > 0:
                found.append((child.stat().st_mtime, child, count))
        except Exception:
            continue
    found.sort(key=lambda item: item[0], reverse=True)
    return [(path, count, mtime) for mtime, path, count in found]


def find_matching_prb(
    input_dir: str,
    image_paths: List[Path],
    is_cancelled_cb: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[Path, Dict[str, bytes]]]:
    """
    Auto-detect an existing .prb backup in input_dir whose archived originals
    match the exact filenames, sizes, and SHA256 digests of image_paths on disk.
    Also verifies the .prb archive members themselves so a corrupted .prb is never reused.
    """
    root = Path(input_dir)
    if not root.is_dir() or not image_paths:
        return None
    expected_names = {p.name for p in image_paths}
    try:
        expected_sizes = {p.name: p.stat().st_size for p in image_paths}
    except OSError:
        return None

    candidates = [
        p for p in root.iterdir()
        if is_prb_file(p)
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    disk_digests: Optional[Dict[str, bytes]] = None
    for prb_path in candidates:
        if is_cancelled_cb and is_cancelled_cb():
            return None
        try:
            manifest = read_prb_manifest(prb_path)
        except Exception:
            continue
        files_by_name: Dict[str, Tuple[int, bytes]] = manifest["files_by_name"]
        if set(files_by_name.keys()) != expected_names:
            continue
        if any(files_by_name[name][0] != expected_sizes[name] for name in expected_names):
            continue

        # Fast name + size check passed; verify disk SHA256s and archive integrity.
        if disk_digests is None:
            disk_digests = {}
            for path in image_paths:
                if is_cancelled_cb and is_cancelled_cb():
                    return None
                disk_digests[path.name] = _sha256_file(path)

        if any(files_by_name[name][1] != disk_digests[name] for name in expected_names):
            continue

        # Verify every member inside the .prb archive actually hashes to the manifest digest.
        try:
            with zipfile.ZipFile(prb_path, "r") as zf:
                archive_ok = True
                for name in expected_names:
                    if is_cancelled_cb and is_cancelled_cb():
                        return None
                    member_name = f"{PRB_IMAGES_PREFIX}{name}"
                    h = hashlib.sha256()
                    with zf.open(member_name, "r") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            h.update(chunk)
                    if h.digest() != files_by_name[name][1]:
                        archive_ok = False
                        break
                if archive_ok:
                    return prb_path, dict(disk_digests)
        except Exception:
            continue
    return None


def create_prb_backup(
    input_dir: str,
    image_paths: List[Path],
    base_name: str,
    is_cancelled_cb: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[Path, Dict[str, bytes]]]:
    """
    Create a single lossless .prb archive (ZIP_STORED + SHA256 manifest) atomically.
    Never overwrites an existing .prb file (appends _2, _3, ... if needed).
    """
    root = Path(input_dir)
    if not root.is_dir():
        raise ValueError(f"输入目录不存在：{input_dir}")
    if not image_paths:
        raise ValueError("没有可备份的图片文件。")

    stem = base_name[:-len(PRB_EXTENSION)] if base_name.lower().endswith(PRB_EXTENSION) else base_name
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=".sam2-prb-", suffix=".tmp", dir=root)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    originals: Dict[str, bytes] = {}
    manifest_entries = []

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for src in image_paths:
                if is_cancelled_cb and is_cancelled_cb():
                    return None
                h = hashlib.sha256()
                size = 0
                member_name = f"{PRB_IMAGES_PREFIX}{src.name}"
                with open(src, "rb") as inp, zf.open(member_name, "w") as out:
                    for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                        if is_cancelled_cb and is_cancelled_cb():
                            return None
                        h.update(chunk)
                        out.write(chunk)
                        size += len(chunk)
                digest_bytes = h.digest()
                originals[src.name] = digest_bytes
                manifest_entries.append({
                    "name": src.name,
                    "size": size,
                    "sha256": digest_bytes.hex(),
                })

            manifest = {
                "format": PRB_MAGIC,
                "version": PRB_VERSION,
                "app": "SAM2-360-Studio",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "count": len(manifest_entries),
                "files": manifest_entries,
            }
            zf.writestr(
                PRB_MANIFEST_NAME,
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            )

        if is_cancelled_cb and is_cancelled_cb():
            return None

        number = 1
        while True:
            candidate_name = f"{stem}{PRB_EXTENSION}" if number == 1 else f"{stem}_{number}{PRB_EXTENSION}"
            target_path = root / candidate_name
            try:
                # Atomically reserve target filename without overwriting an existing file.
                fd = os.open(target_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                try:
                    os.replace(tmp_path, target_path)
                except Exception:
                    target_path.unlink(missing_ok=True)
                    raise
                return target_path, originals
            except FileExistsError:
                number += 1
    finally:
        tmp_path.unlink(missing_ok=True)


def restore_from_prb(
    prb_path: Path,
    target_dir: Optional[Path] = None,
    replacements=None,
    *,
    remove_backup: bool = False,
) -> List[str]:
    """
    Atomically restore original images from a .prb archive into target_dir with full SHA256
    verification and automatic rollback on failure. Keeps the .prb file by default so
    re-processing the same folder automatically reuses it without duplicating backups.
    """
    archive = Path(prb_path).resolve()
    target = Path(target_dir).resolve() if target_dir else archive.parent
    if not is_prb_file(archive) or not target.is_dir():
        raise ValueError("无效的 .prb 备份文件或目标目录")

    manifest = read_prb_manifest(archive)
    files_by_name: Dict[str, Tuple[int, bytes]] = manifest["files_by_name"]

    if replacements is not None:
        if not replacements or archive.parent != target:
            raise ValueError("备份文件无效或没有可还原的图片")
        items = [(entry.name, entry.original, entry.output) for entry in replacements]
    else:
        items = [(name, sha, None) for name, (_size, sha) in files_by_name.items()]

    work = Path(tempfile.mkdtemp(prefix=".sam2-restore-", dir=target))
    staged = work / "originals"
    rollback = work / "previous"
    staged.mkdir()
    rollback.mkdir()
    keep = False
    committed: List[Tuple[str, bytes, Optional[bytes], bool]] = []

    try:
        had_existing: Dict[str, bool] = {}
        with zipfile.ZipFile(archive, "r") as zf:
            for name, expected_orig, expected_out in items:
                if not name or Path(name).name != name or name in (".", ".."):
                    raise ValueError("图片名称无效")
                member_name = f"{PRB_IMAGES_PREFIX}{name}"
                try:
                    info = zf.getinfo(member_name)
                except KeyError as exc:
                    raise ValueError(f".prb 备份中缺失文件：{name}") from exc
                if info.is_dir():
                    raise ValueError(f".prb 条目异常：{name}")

                dst_staged = staged / name
                h = hashlib.sha256()
                with zf.open(member_name, "r") as inp, open(dst_staged, "wb") as out:
                    for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                        h.update(chunk)
                        out.write(chunk)
                if h.digest() != expected_orig:
                    raise ValueError(f".prb 备份文件校验失败（内容可能已损坏）：{name}")

                cur = target / name
                if expected_out is not None:
                    if cur.is_symlink() or not cur.is_file() or cur.resolve() != cur:
                        raise ValueError(f"文件缺失或路径异常：{cur}")
                    shutil.copy2(cur, rollback / name)
                    if _sha256_file(rollback / name) != expected_out:
                        raise ValueError(f"文件缺失、已修改或路径异常，停止还原：{cur}")
                    had_existing[name] = True
                elif cur.exists():
                    if cur.is_symlink() or not cur.is_file():
                        raise ValueError(f"目标路径异常：{cur}")
                    shutil.copy2(cur, rollback / name)
                    had_existing[name] = True
                else:
                    had_existing[name] = False

        try:
            for name, expected_orig, expected_out in items:
                cur = target / name
                if expected_out is not None:
                    if cur.is_symlink() or not cur.is_file() or _sha256_file(cur) != expected_out:
                        raise ValueError(f"文件缺失、已修改或路径异常，停止还原：{cur}")
                os.replace(staged / name, cur)
                committed.append((name, expected_orig, expected_out, had_existing[name]))
            for name, expected_orig, _, _ in committed:
                if _sha256_file(target / name) != expected_orig:
                    raise ValueError(f"还原后校验失败：{target / name}")
        except Exception as exc:
            for name, expected_orig, _, existed in reversed(committed):
                try:
                    cur = target / name
                    if existed:
                        if cur.is_file() and _sha256_file(cur) == expected_orig:
                            os.replace(rollback / name, cur)
                    else:
                        cur.unlink(missing_ok=True)
                except Exception:
                    keep = True
            if keep:
                raise RuntimeError(f"回滚未完成，请检查原图备份和暂存目录 {work}") from exc
            raise

        if remove_backup:
            archive.unlink(missing_ok=True)
        return [name for name, _, _, _ in committed]
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
