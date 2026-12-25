from pathlib import Path
import sys
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from PIL import Image


class ViTMatteRefiner:
    def __init__(
        self,
        model_id: str,
        device: torch.device,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.model_id = model_id
        self.device = device
        self.log = log or (lambda message: None)
        self.processor = None
        self.model = None

    def _load_model(self) -> None:
        if self.model is not None:
            return

        from transformers.models.vitmatte.image_processing_vitmatte import VitMatteImageProcessor
        from transformers.models.vitmatte.modeling_vitmatte import VitMatteForImageMatting

        processor_class = VitMatteImageProcessor
        model_class = VitMatteForImageMatting

        candidate_paths = [
            Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "Vitmatte",
            Path(sys.executable).resolve().parent / "Vitmatte",
        ]
        model_path = next(
            (path for path in candidate_paths if (path / "config.json").is_file()),
            None,
        )
        if model_path is not None:
            model_source = str(model_path)
            self.log(f"正在从本地目录加载 ViTMatte 模型: {model_source}...")
            self.processor = processor_class.from_pretrained(model_source, local_files_only=True)
            model = model_class.from_pretrained(model_source, local_files_only=True)
        else:
            model_source = self.model_id
            self.log(f"本地 ViTMatte 权重未找到，正在下载模型: {model_source}...")
            self.processor = processor_class.from_pretrained(model_source)
            model = model_class.from_pretrained(model_source)
        self.model = model.to(self.device).eval()
        self.log("ViTMatte 模型加载完成。")

    def unload_model(self) -> None:
        self.model = None
        self.processor = None
        if self.device.type == "cuda":
            try:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _is_oom(exc: Exception) -> bool:
        return isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(exc).lower()

    @staticmethod
    def _make_trimap(mask_u8: np.ndarray, dilation_radius: int, erosion_radius: int) -> np.ndarray:
        binary = (mask_u8 > 127).astype(np.uint8) * 255
        dilate_size = max(3, dilation_radius * 2 + 1)
        erode_size = max(3, erosion_radius * 2 + 1)
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
        erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))
        dilated = cv2.dilate(binary, dilate_kernel)
        eroded = cv2.erode(binary, erode_kernel)
        trimap = np.zeros_like(binary)
        trimap[dilated > 0] = 128
        trimap[eroded > 0] = 255
        return trimap

    def _run_tile_batch(self, batch_tiles) -> np.ndarray:
        images = [Image.fromarray(item[0]) for item in batch_tiles]
        trimaps = [Image.fromarray(item[1]) for item in batch_tiles]
        inputs = self.processor(images=images, trimaps=trimaps, return_tensors="pt")
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        if self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return self.model(**inputs).alphas[:, 0].float().cpu().numpy()
        return self.model(**inputs).alphas[:, 0].float().cpu().numpy()

    @torch.inference_mode()
    def refine(
        self,
        rgb: np.ndarray,
        mask_u8: np.ndarray,
        dilation_radius: int = 24,
        erosion_radius: int = 4,
        context_margin: int = 48,
        tile_size: int = 512,
        tile_overlap: int = 128,
        batch_size: int = 1,
        is_cancelled_cb: Optional[Callable[[], bool]] = None,
        cutout_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        height, width = mask_u8.shape[:2]
        ys, xs = np.nonzero(mask_u8 > 127)
        if xs.size == 0:
            return np.zeros((height, width), dtype=np.uint8)

        trimap = self._make_trimap(mask_u8, dilation_radius, erosion_radius)
        if cutout_mask is not None and np.any(cutout_mask):
            cut_u8 = (cutout_mask.astype(np.uint8)) * 255
            inner_r = max(1, min(int(erosion_radius), 4))
            inner_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (inner_r * 2 + 1, inner_r * 2 + 1)
            )
            definite_hole = cv2.erode(cut_u8, inner_kernel) > 127
            trimap[definite_hole] = 0
        unknown = trimap == 128
        unknown_y, unknown_x = np.nonzero(unknown)
        if unknown_x.size == 0:
            return ((mask_u8 > 127).astype(np.uint8)) * 255

        x1 = max(0, int(unknown_x.min()) - context_margin)
        y1 = max(0, int(unknown_y.min()) - context_margin)
        x2 = min(width, int(unknown_x.max()) + context_margin + 1)
        y2 = min(height, int(unknown_y.max()) + context_margin + 1)
        if is_cancelled_cb and is_cancelled_cb():
            return None
        self._load_model()
        tile_size = max(128, int(tile_size))
        stride = max(1, tile_size - int(np.clip(tile_overlap, 0, tile_size - 1)))
        tile_width = min(tile_size, x2 - x1)
        tile_height = min(tile_size, y2 - y1)
        start_xs = list(range(x1, max(x1 + 1, x2 - tile_width + 1), stride))
        start_ys = list(range(y1, max(y1 + 1, y2 - tile_height + 1), stride))
        start_xs.append(max(x1, x2 - tile_width))
        start_ys.append(max(y1, y2 - tile_height))

        pending_tiles = []
        for tile_y in sorted(set(start_ys)):
            for tile_x in sorted(set(start_xs)):
                tile_x2 = min(x2, tile_x + tile_width)
                tile_y2 = min(y2, tile_y + tile_height)
                tile_unknown = unknown[tile_y:tile_y2, tile_x:tile_x2]
                if not tile_unknown.any():
                    continue
                image_crop = rgb[tile_y:tile_y2, tile_x:tile_x2]
                trimap_crop = trimap[tile_y:tile_y2, tile_x:tile_x2]
                pad_bottom = tile_size - image_crop.shape[0]
                pad_right = tile_size - image_crop.shape[1]
                if pad_bottom > 0 or pad_right > 0:
                    image_crop = cv2.copyMakeBorder(
                        image_crop, 0, pad_bottom, 0, pad_right, cv2.BORDER_REPLICATE,
                    )
                    trimap_crop = cv2.copyMakeBorder(
                        trimap_crop, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0,
                    )
                pending_tiles.append((image_crop, trimap_crop, tile_x, tile_y, tile_x2, tile_y2, tile_unknown))

        alpha_sum = np.zeros((y2 - y1, x2 - x1), dtype=np.float32)
        alpha_count = np.zeros((y2 - y1, x2 - x1), dtype=np.uint16)
        cur_batch = max(1, int(batch_size))
        cursor = 0
        while cursor < len(pending_tiles):
            if is_cancelled_cb and is_cancelled_cb():
                return None
            chunk = pending_tiles[cursor:cursor + cur_batch]
            try:
                batch_alphas = self._run_tile_batch(chunk)
            except Exception as exc:
                if self._is_oom(exc) and cur_batch > 1:
                    cur_batch = max(1, cur_batch // 2)
                    if self.device.type == "cuda":
                        try:
                            with torch.cuda.device(self.device):
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                    self.log(f"显存紧张，ViTMatte 切片批大小自动降为 {cur_batch} 重试...")
                    continue
                raise

            for tile_idx, (_, _, tile_x, tile_y, tile_x2, tile_y2, tile_unknown) in enumerate(chunk):
                tile_alpha = batch_alphas[tile_idx][:tile_y2 - tile_y, :tile_x2 - tile_x]
                tile_alpha = cv2.resize(
                    np.clip(tile_alpha, 0.0, 1.0),
                    (tile_x2 - tile_x, tile_y2 - tile_y),
                    interpolation=cv2.INTER_CUBIC,
                )
                local_y1, local_y2 = tile_y - y1, tile_y2 - y1
                local_x1, local_x2 = tile_x - x1, tile_x2 - x1
                alpha_sum[local_y1:local_y2, local_x1:local_x2] += tile_alpha * tile_unknown
                alpha_count[local_y1:local_y2, local_x1:local_x2] += tile_unknown.astype(np.uint16)
            cursor += len(chunk)

        result = (mask_u8 > 127).astype(np.float32)
        alpha = result[y1:y2, x1:x2]
        covered = alpha_count > 0
        alpha[covered] = alpha_sum[covered] / alpha_count[covered]
        result[y1:y2, x1:x2] = alpha
        return np.clip(np.rint(result * 255.0), 0, 255).astype(np.uint8)
