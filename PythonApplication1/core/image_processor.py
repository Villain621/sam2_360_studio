from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

@dataclass
class GlobalCropTransform:
   """全序列共享的全局裁剪与居中几何参数（保证 360° 旋转无跳动、无缩放漂移）。"""
   global_xmin: int
   global_ymin: int
   global_xmax: int
   global_ymax: int
   center_x: float
   center_y: float
   scale: float
   target_width: int
   target_height: int
   affine_matrix: np.ndarray  # shape (2, 3), float64

def refine_mask_binary(
   mask_bool: np.ndarray,
   fill_small_holes: bool = True,
   cutout_mask: Optional[np.ndarray] = None,
   preserve_components: bool = False,
) -> np.ndarray:
   """
   清理极小孤立噪点，并可选填补产品内部细小反光孔洞，保持原始锐利轮廓。
   - 若提供了 cutout_mask（显式镂空反向提取区域），绝不误填该区域内的孔洞。
   - 多目标模式下 (preserve_components=True) 仅滤除极小像素噪点，不误删较小副目标。
   返回 uint8 二值掩码 (0 或 255)。
   """
   mask_u8 = (mask_bool.astype(np.uint8)) * 255
   # 去除极小孤立背景噪点
   num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
   if num_labels > 2:
       areas = stats[1:, cv2.CC_STAT_AREA]
       max_area = int(areas.max())
       min_keep = 32 if preserve_components else max(32, int(max_area * 0.005))
       cleaned = np.zeros_like(mask_u8)
       for lbl_id in range(1, num_labels):
           if stats[lbl_id, cv2.CC_STAT_AREA] >= min_keep:
               cleaned[labels == lbl_id] = 255
       mask_u8 = cleaned
   if fill_small_holes:
       # 仅填补完全封闭在物体内部的小孔洞（例如金属高光误检），保留大镂空结构与显式镂空区域
       inv = cv2.bitwise_not(mask_u8)
       h, w = inv.shape
       flood = inv.copy()
       flood_mask = np.zeros((h + 2, w + 2), np.uint8)
       cv2.floodFill(flood, flood_mask, (0, 0), 0)
       # flood 中仍为 255 的区域即内部封闭空洞，仅修补极小孔洞 (< 0.2% 图像面积)
       hole_limit = int(h * w * 0.002)
       n_holes, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(flood, connectivity=8)
       cutout_bool = cutout_mask.astype(bool) if cutout_mask is not None else None
       for hid in range(1, n_holes):
           if h_stats[hid, cv2.CC_STAT_AREA] <= hole_limit:
               hole_region = h_labels == hid
               if cutout_bool is not None and np.any(cutout_bool & hole_region):
                   continue
               mask_u8[hole_region] = 255
   if cutout_mask is not None:
       mask_u8[cutout_mask.astype(bool)] = 0
   return mask_u8

def composite_white_background(
   rgb: np.ndarray,
   mask_u8: np.ndarray,
   enable_subtle_aa: bool = True,
   aa_sigma: float = 0.55,
   bg_color: Tuple[int, int, int] = (255, 255, 255),
   alpha: Optional[np.ndarray] = None,
) -> np.ndarray:
   """
   将前景合成至纯白背景：
   - 保留 SAM 2 锐利硬边缘，杜绝大范围羽化模糊。
   - 开启 enable_subtle_aa 时，仅在 1px 轮廓边界带进行亚像素级抗锯齿混合。
   """
   has_refined_alpha = alpha is not None
   if not has_refined_alpha:
       alpha = (mask_u8 > 127).astype(np.float32)
   else:
        alpha = alpha.astype(np.float32)
        if alpha.max(initial=0.0) > 1.0:
            alpha /= 255.0
        alpha = np.clip(alpha, 0.0, 1.0)
   if not has_refined_alpha and enable_subtle_aa and aa_sigma > 0.0:
       # 限制平滑范围仅作用于精确的 1px 边缘带，内部与外部像素零污染
       kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
       dilated = cv2.dilate(mask_u8, kernel, iterations=1)
       eroded = cv2.erode(mask_u8, kernel, iterations=1)
       edge_band = (dilated ^ eroded) > 0
       # 使用最小 3x3 核进行轻微抗锯齿
       sigma = float(np.clip(aa_sigma, 0.3, 0.85))
       blurred_alpha = cv2.GaussianBlur(alpha, (3, 3), sigmaX=sigma, sigmaY=sigma)
       alpha = np.where(edge_band, blurred_alpha, alpha)
   alpha_3ch = alpha[:, :, np.newaxis]
   bg = np.empty_like(rgb, dtype=np.float32)
   bg[:, :, 0] = bg_color[0]
   bg[:, :, 1] = bg_color[1]
   bg[:, :, 2] = bg_color[2]
   fg = rgb.astype(np.float32)
   out = fg * alpha_3ch + bg * (1.0 - alpha_3ch)
   return np.clip(np.rint(out), 0, 255).astype(np.uint8)

def compute_mask_bbox(mask_u8: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
   """计算单帧掩码紧凑边界框 (xmin, ymin, xmax, ymax)，xmax/ymax 为开区间。"""
   ys, xs = np.nonzero(mask_u8 > 127)
   if xs.size == 0 or ys.size == 0:
       return None
   return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

def compute_global_crop_transform(
   masks_u8: Dict[int, np.ndarray],
   target_width: int,
   target_height: int,
   margin_ratio: float = 0.08,
) -> GlobalCropTransform:
   """
   计算整个 360° 序列的全局最大并集边界框 (Global Union Bounding Box)，
   并导出全序列唯一、恒定的 2D 仿射居中缩放矩阵。
   """
   global_xmin = None
   global_ymin = None
   global_xmax = None
   global_ymax = None
   for mask in masks_u8.values():
       bbox = compute_mask_bbox(mask)
       if bbox is None:
           continue
       x1, y1, x2, y2 = bbox
       global_xmin = x1 if global_xmin is None else min(global_xmin, x1)
       global_ymin = y1 if global_ymin is None else min(global_ymin, y1)
       global_xmax = x2 if global_xmax is None else max(global_xmax, x2)
       global_ymax = y2 if global_ymax is None else max(global_ymax, y2)
   if global_xmin is None:
       raise RuntimeError("所有帧均未检测到有效前景物体，无法计算全局边界框。")
   global_w = max(1, global_xmax - global_xmin)
   global_h = max(1, global_ymax - global_ymin)
   center_x = (global_xmin + global_xmax) * 0.5
   center_y = (global_ymin + global_ymax) * 0.5
   # 限制边距在合理区间 [0, 0.45]
   m = float(np.clip(margin_ratio, 0.0, 0.45))
   usable_w = target_width * (1.0 - 2.0 * m)
   usable_h = target_height * (1.0 - 2.0 * m)
   # 全序列统一缩放比例（取宽高受限较小值，确保 360° 任意角度绝不裁切物体）
   scale = min(usable_w / float(global_w), usable_h / float(global_h))
   # 仿射矩阵：先按 scale 缩放，再将 (center_x, center_y) 平移至 (target_width/2, target_height/2)
   tx = (target_width * 0.5) - scale * center_x
   ty = (target_height * 0.5) - scale * center_y
   affine_matrix = np.array(
       [
           [scale, 0.0, tx],
           [0.0, scale, ty],
       ],
       dtype=np.float64,
   )
   return GlobalCropTransform(
       global_xmin=global_xmin,
       global_ymin=global_ymin,
       global_xmax=global_xmax,
       global_ymax=global_ymax,
       center_x=center_x,
       center_y=center_y,
       scale=scale,
       target_width=target_width,
       target_height=target_height,
       affine_matrix=affine_matrix,
   )

def apply_global_crop_transform(
   rgb: np.ndarray,
   transform: GlobalCropTransform,
   bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
   """
   使用全局统一仿射变换矩阵对单帧白底图进行缩放、居中与裁剪。
   缩小采用 INTER_AREA（锐利无摩尔纹），放大采用 INTER_LANCZOS4。
   """
   interp = cv2.INTER_AREA if transform.scale < 1.0 else cv2.INTER_LANCZOS4
   return cv2.warpAffine(
       rgb,
       transform.affine_matrix,
       dsize=(transform.target_width, transform.target_height),
       flags=interp,
       borderMode=cv2.BORDER_CONSTANT,
       borderValue=bg_color,
   )



