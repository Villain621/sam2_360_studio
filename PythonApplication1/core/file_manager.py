import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image, ImageOps
from config import SUPPORTED_EXTENSIONS

def natural_sort_key(path: Path):
   """自然排序键：确保 frame_2.png 排在 frame_10.png 之前。"""
   parts = re.split(r"(\d+)", path.name)
   return [int(p) if p.isdigit() else p.lower() for p in parts]

def scan_image_sequence(folder: str) -> List[Path]:
   """扫描目录下的顶层图片文件并按自然顺序返回（自动忽略备份子目录）。"""
   root = Path(folder)
   if not root.is_dir():
       return []
   files = [
       p for p in root.iterdir()
       if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
   ]
   files.sort(key=natural_sort_key)
   return files

def create_timestamp_backup(input_dir: str, image_paths: List[Path]) -> Path:
   """
   在原目录下创建 backup_original_YYYYMMDD_HHMMSS 文件夹，
   使用 shutil.copy2 无损备份所有原图及元数据。
   """
   timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
   backup_dir = Path(input_dir) / f"backup_original_{timestamp}"
   backup_dir.mkdir(parents=True, exist_ok=False)
   for src in image_paths:
       dst = backup_dir / src.name
       shutil.copy2(src, dst)
   return backup_dir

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

def save_image_rgb(rgb: np.ndarray, path: Path, jpeg_quality: int = 96) -> None:
   """原子化安全覆写原路径图片，保持原始格式并支持中文路径。"""
   pil_img = Image.fromarray(rgb, mode="RGB")
   ext = path.suffix.lower()
   tmp_path = path.with_name(f".__tmp_{path.name}")
   save_kwargs = {}
   if ext in (".jpg", ".jpeg"):
       save_kwargs = {"quality": jpeg_quality, "subsampling": 0}
   elif ext == ".png":
       save_kwargs = {"compress_level": 4}
   elif ext == ".webp":
       save_kwargs = {"quality": jpeg_quality, "method": 4}
   pil_img.save(tmp_path, **save_kwargs)
   os.replace(tmp_path, path)




