from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# 支持从 HuggingFace 自动下载的 SAM 2.1 预设，也支持本地 .pt 文件
SAM2_HF_MODELS: Dict[str, str] = {
    "SAM 2.1 Hiera Large (最高精度, 推荐)": "facebook/sam2.1-hiera-large",
    "SAM 2.1 Hiera Base+ (均衡)": "facebook/sam2.1-hiera-base-plus",
    "SAM 2.1 Hiera Small (较快)": "facebook/sam2.1-hiera-small",
    "SAM 2.1 Hiera Tiny (极速/低显存)": "facebook/sam2.1-hiera-tiny",
}

# 使用本地 .pt 权重时对应的官方 Hydra 配置路径
LOCAL_CFG_MAP: Dict[str, str] = {
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
}

DEFAULT_BACKUP_TEMPLATE = "backup_original_{date}_{time}"
DEFAULT_PRODUCT_NAME_TEMPLATE = "#{id} {auto}"

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


@dataclass
class KeyframePrompt:
    """单个关键帧的交互提示数据（原图像素坐标系）。"""
    points: List[Tuple[float, float]] = field(default_factory=list)
    labels: List[int] = field(default_factory=list)  # 1=前景, 0=背景
    box: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)

    def is_empty(self) -> bool:
        return len(self.points) == 0 and self.box is None

    def clone(self) -> "KeyframePrompt":
        return KeyframePrompt(
            points=list(self.points),
            labels=list(self.labels),
            box=tuple(self.box) if self.box is not None else None,
        )


@dataclass
class ProcessConfig:
    input_dir: str
    model_id: str = "facebook/sam2.1-hiera-large"
    local_checkpoint: str = ""          # 若填写本地 .pt 路径则优先加载本地权重
    local_model_cfg: str = ""           # 本地权重对应的 yaml 路径

    # 多关键帧提示字典（单目标兼容字段）：{frame_idx: KeyframePrompt}
    keyframe_prompts: Dict[int, KeyframePrompt] = field(default_factory=dict)
    # 多目标与镂空反向提取提示：{obj_id: {frame_idx: KeyframePrompt}}
    object_prompts: Dict[int, Dict[int, KeyframePrompt]] = field(default_factory=dict)
    # 目标角色映射：{obj_id: "foreground" | "cutout"}
    object_roles: Dict[int, str] = field(default_factory=dict)
    enable_bidirectional: bool = True   # 启用正向 + 反向双向传播与 Logits 融合

    # 推理显存与尺寸控制
    infer_max_size: int = 1536          # 临时视频流长边上限（降低显存占用，Mask 仍还原至原图尺寸）
    roi_upscale_factor: float = 2.0     # 框选 ROI 放大倍率，受推理长边上限约束
    roi_margin_ratio: float = 0.5       # 框选区域扩展比例，用于保留目标周边上下文
    offload_video_to_cpu: bool = True

    # 边缘与背景合成参数
    enable_subtle_aa: bool = True       # True: 1px 极轻微抗锯齿；False: 绝对硬边缘
    aa_sigma: float = 0.55              # 抗锯齿强度（建议 0.45~0.65，严禁过大以免羽化）
    fill_small_holes: bool = True       # 自动修补产品内部极小反光孔洞
    vitmatte_model_id: str = "hustvl/vitmatte-small-composition-1k"
    vitmatte_dilation_radius: int = 24
    vitmatte_erosion_radius: int = 4
    vitmatte_context_margin: int = 48
    vitmatte_tile_size: int = 512
    vitmatte_tile_overlap: int = 128
    bg_color: Tuple[int, int, int] = (255, 255, 255)

    # 全局裁剪与输出参数
    keep_original_size: bool = False    # 选项：仅替换白底，保持原图尺寸不裁剪
    target_width: int = 1600
    target_height: int = 1600
    margin_ratio: float = 0.08          # 四周留白比例（0.08 = 8%）
    jpeg_quality: int = 96              # 若原图为 JPG 时的保存质量
    backup_template: str = DEFAULT_BACKUP_TEMPLATE

    def resolved_object_prompts(
        self, total_frames: Optional[int] = None
    ) -> Tuple[Dict[int, Dict[int, KeyframePrompt]], Dict[int, str]]:
        """返回规范化的 {obj_id: {frame_idx: KeyframePrompt}} 与 {obj_id: role}，兼容旧版单目标 keyframe_prompts。"""
        raw_objs = self.object_prompts
        raw_roles = dict(self.object_roles)
        if not raw_objs and self.keyframe_prompts:
            raw_objs = {1: self.keyframe_prompts}
            raw_roles.setdefault(1, "foreground")

        cleaned_objs: Dict[int, Dict[int, KeyframePrompt]] = {}
        cleaned_roles: Dict[int, str] = {}
        for obj_id in sorted(raw_objs.keys()):
            frame_map = raw_objs[obj_id] or {}
            valid_frames = {
                idx: kp
                for idx, kp in frame_map.items()
                if (total_frames is None or 0 <= idx < total_frames) and not kp.is_empty()
            }
            if valid_frames:
                cleaned_objs[int(obj_id)] = valid_frames
                role = raw_roles.get(obj_id, "foreground")
                cleaned_roles[int(obj_id)] = "cutout" if role == "cutout" else "foreground"
        return cleaned_objs, cleaned_roles
