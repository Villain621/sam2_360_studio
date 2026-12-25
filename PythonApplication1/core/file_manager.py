import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image, ImageOps
from core.prb_backup import create_prb_backup, find_matching_prb
from core.restore import digest
from config import DEFAULT_BACKUP_TEMPLATE, SUPPORTED_EXTENSIONS

def natural_sort_key(path: Path):
   """自然排序键：确保 frame_2.png 排在 frame_10.png 之前。"""
   parts = re.split(r"(\d+)", path.name)
   return [int(p) if p.isdigit() else p.lower() for p in parts]

def scan_image_sequence(folder: str) -> List[Path]:
   """扫描目录下的顶层图片文件并按自然顺序返回（自动忽略备份子目录与 .prb 文件）。"""
   root = Path(folder)
   if not root.is_dir():
       return []
   files = [
       p for p in root.iterdir()
       if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
   ]
   files.sort(key=natural_sort_key)
   return files

def backup_name(input_dir, template=DEFAULT_BACKUP_TEMPLATE, now=None):
    """Expand only known tokens and produce a single portable directory name."""
    root = Path(input_dir)
    now = now or datetime.now()
    values = {
        "folder": root.name or "root",
        "parent": root.parent.name or "root",
        "date": now.strftime("%Y%m%d"),
        "time": now.strftime("%H%M%S"),
    }
    tokens = re.compile(r"\{(folder|parent|date|time)\}")
    if re.search(r"[{}]", tokens.sub("", template)):
        raise ValueError("未知变量或花括号不匹配")
    name = tokens.sub(lambda m: values[m[1]], template)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().rstrip(". ")
    if not name:
        raise ValueError("备份名称不能为空或仅含点号")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]|CONIN\$|CONOUT\$",
                    name.split(".")[0].rstrip(), re.I):
        name = "_" + name
    # Leave space for collision suffixes on Windows and byte-limited filesystems.
    return name.encode("utf-8")[:230].decode("utf-8", "ignore").rstrip(". ")


def create_timestamp_backup(input_dir: str, image_paths: List[Path],
                            template: str = DEFAULT_BACKUP_TEMPLATE) -> Path:
    base = backup_name(input_dir, template)
    number = 1
    while True:
        backup_dir = Path(input_dir) / (base if number == 1 else f"{base}_{number}")
        try:
            backup_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            number += 1
    for src in image_paths:
        shutil.copy2(src, backup_dir / src.name)
    return backup_dir


def ensure_prb_backup(
    input_dir: str,
    image_paths: List[Path],
    template: str = DEFAULT_BACKUP_TEMPLATE,
    is_cancelled_cb=None,
):
    """
    自动检测目录内是否已有与当前原图完全一致的 .prb 备份；
    若存在且 SHA256 校验通过则直接复用（不重复备份），否则原子创建新的 .prb 备份。
    返回 (prb_path, originals_sha256_dict, reused_bool) 或在取消时返回 None。
    """
    matched = find_matching_prb(input_dir, image_paths, is_cancelled_cb=is_cancelled_cb)
    if is_cancelled_cb and is_cancelled_cb():
        return None
    if matched is not None:
        prb_path, originals = matched
        return prb_path, originals, True
    base = backup_name(input_dir, template)
    created = create_prb_backup(input_dir, image_paths, base, is_cancelled_cb=is_cancelled_cb)
    if created is None:
        return None
    prb_path, originals = created
    return prb_path, originals, False


def load_image_rgb(path: Path) -> np.ndarray:
   """支持中文路径并自动修正 EXIF 旋转，返回 uint8 RGB 数组 (H, W, 3)。"""
   with Image.open(path) as img:
       img = ImageOps.exif_transpose(img)
       if img.mode != "RGB":
           # 若原图带透明通道，先合成到白底避免黑边
           if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
               rgba = img.convert("RGBA")
               white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
               img = Image.alpha_composite(white, rgba).convert("RGB")
           else:
               img = img.convert("RGB")
       return np.array(img, dtype=np.uint8)

def save_image_rgb(rgb: np.ndarray, path: Path, jpeg_quality: int = 96) -> bytes:
   """原子化安全覆写原路径图片，保持原始格式并支持中文路径。"""
   pil_img = Image.fromarray(rgb, mode="RGB")
   ext = path.suffix.lower()
   save_kwargs = {}
   if ext in (".jpg", ".jpeg"):
       save_kwargs = {"quality": jpeg_quality, "subsampling": 0}
   elif ext == ".png":
       save_kwargs = {"compress_level": 4}
   elif ext == ".webp":
       save_kwargs = {"quality": jpeg_quality, "method": 4}
   # Never reuse a user-provided filename for a temporary output.
   with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
       tmp_path = Path(tmp.name)
   try:
       pil_img.save(tmp_path, format=Image.registered_extensions()[ext], **save_kwargs)
       output_digest = digest(tmp_path)
       os.replace(tmp_path, path)
       return output_digest
   finally:
       tmp_path.unlink(missing_ok=True)




