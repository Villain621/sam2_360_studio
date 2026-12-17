# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files
# 完整收集 sam2 及其依赖的 hydra / omegaconf 配置文件与动态插件
sam2_datas, sam2_bins, sam2_hidden = collect_all("sam2")
hydra_datas, hydra_bins, hydra_hidden = collect_all("hydra")
omega_datas, omega_bins, omega_hidden = collect_all("omegaconf")
iopath_datas, iopath_bins, iopath_hidden = collect_all("iopath")
torch_dep_packages = ("filelock", "sympy", "networkx", "jinja2", "fsspec")
torch_dep_data = []
for package in torch_dep_packages:
    torch_dep_data += collect_data_files(package)
project_root = Path(SPECPATH)
model_datas = [
    (str(checkpoint), "models")
    for checkpoint in sorted((project_root / "config").glob("sam2.1_hiera_*.pt"))
]
vitmatte_dir = project_root / "Vitmatte"
vitmatte_files = [
    (str(path), str(Path("Vitmatte") / path.relative_to(vitmatte_dir).parent))
    for path in vitmatte_dir.rglob("*")
    if path.is_file() and path.name != "README.md"
]
if not model_datas:
    raise FileNotFoundError("No SAM2.1 checkpoint files found in config/")
import sam2

sam2_config_dir = Path(sam2.__file__).resolve().parent / "configs" / "sam2.1"
sam2_configs = sorted(sam2_config_dir.glob("sam2.1_hiera_*.yaml"))
if len(model_datas) < 4 or len(sam2_configs) < 4:
    raise FileNotFoundError("SAM2.1 model checkpoints or YAML configs are missing")
datas = sam2_datas + hydra_datas + omega_datas + iopath_datas + torch_dep_data + model_datas + vitmatte_files + [
    (str(project_root / filename), ".")
    for filename in ("README.md", "更新说明.md", "VERSION")
]
binaries = sam2_bins + hydra_bins + omega_bins + iopath_bins
hiddenimports = (
   sam2_hidden
   + hydra_hidden
   + omega_hidden
   + iopath_hidden
   + [
       "antlr4",
       "PIL._tkinter_finder",
       "cv2",
       "typing_extensions",
       "filelock",
       "sympy",
       "networkx",
       "jinja2",
       "fsspec",
   ]
)
a = Analysis(
   ["main.py"],
   pathex=["."],
   binaries=binaries,
   datas=datas,
   hiddenimports=hiddenimports,
   hookspath=[],
   hooksconfig={},
   runtime_hooks=[],
   excludes=["tkinter", "IPython", "jupyter", "pytest"],
   noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
   pyz,
   a.scripts,
   [],
   exclude_binaries=True,
   name="SAM2_360_Studio",
   debug=False,
   bootloader_ignore_signals=False,
   strip=False,
   upx=False,          # PyTorch/CUDA DLL 严禁开启 UPX 压缩，否则易损坏报错
   console=False,      # True=显示黑框便于首次排错；确认无误后保持 False 隐藏黑框
   icon=None,          # 如需自定义图标，可改为 "app.ico"
)
coll = COLLECT(
   exe,
   a.binaries,
   a.datas,
   strip=False,
   upx=False,
   upx_exclude=[],
   name="SAM2_360_Studio",
)