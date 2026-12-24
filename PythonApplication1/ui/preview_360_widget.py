import os
from typing import List, Tuple

import numpy as np
from PySide6.QtCore import QObject, QRect, QRunnable, QThreadPool, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
   QHBoxLayout,
   QLabel,
   QSlider,
   QVBoxLayout,
   QWidget,
)
from ui.preview_loader import PreviewLoader
from ui.effects import MotionButton

try:
   import cv2
except Exception:  # pragma: no cover - optional fallback for minimal headless test envs
   cv2 = None


def interpolation_factor(count: int, target_frames: int = 60) -> int:
   """Subdivision multiplier per real frame gap to bring 24/36-frame loops to ~60-72 frames."""
   if count < 2 or count >= 48:
       return 1
   return min(4, max(1, (target_frames + count - 1) // count))


def _pixmap_to_rgb(pixmap: QPixmap) -> np.ndarray:
   qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
   h, w = qimg.height(), qimg.width()
   bpl = qimg.bytesPerLine()
   buf = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl).reshape(h, bpl)
   return np.ascontiguousarray(buf[:, : w * 3].reshape(h, w, 3))


def interpolate_pair(
   rgb_a: np.ndarray,
   rgb_b: np.ndarray,
   factor: int,
   max_flow_dim: int = 400,
) -> Tuple[QImage, ...]:
   """Synthesize `factor - 1` intermediate preview QImages between rgb_a and rgb_b."""
   if factor <= 1:
       return ()
   h, w = rgb_a.shape[:2]
   if h <= 0 or w <= 0:
       return ()
   if rgb_b.shape[:2] != (h, w):
       if cv2 is not None:
           rgb_b = cv2.resize(rgb_b, (w, h), interpolation=cv2.INTER_LINEAR)
       else:
           return ()

   results: List[QImage] = []
   if cv2 is not None and min(h, w) >= 16:
       scale = min(1.0, float(max_flow_dim) / float(max(h, w)))
       sw = max(16, int(round(w * scale)))
       sh = max(16, int(round(h * scale)))
       if sw != w or sh != h:
           small_a = cv2.resize(rgb_a, (sw, sh), interpolation=cv2.INTER_AREA)
           small_b = cv2.resize(rgb_b, (sw, sh), interpolation=cv2.INTER_AREA)
       else:
           small_a, small_b = rgb_a, rgb_b
       gray_a = cv2.cvtColor(small_a, cv2.COLOR_RGB2GRAY)
       gray_b = cv2.cvtColor(small_b, cv2.COLOR_RGB2GRAY)
       dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
       flow_01 = dis.calc(gray_a, gray_b, None)
       flow_10 = dis.calc(gray_b, gray_a, None)
       if sw != w or sh != h:
           flow_01 = cv2.resize(flow_01, (w, h), interpolation=cv2.INTER_LINEAR)
           flow_10 = cv2.resize(flow_10, (w, h), interpolation=cv2.INTER_LINEAR)
           inv_sx = w / float(sw)
           inv_sy = h / float(sh)
           flow_01[..., 0] *= inv_sx
           flow_01[..., 1] *= inv_sy
           flow_10[..., 0] *= inv_sx
           flow_10[..., 1] *= inv_sy

       gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
       for sub in range(1, factor):
           t = sub / float(factor)
           om_t = 1.0 - t
           # Symmetric bidirectional intermediate flow approximation (Super SloMo).
           ft0 = (-om_t * t) * flow_01 + (t * t) * flow_10
           ft1 = (om_t * om_t) * flow_01 - (t * om_t) * flow_10
           warp_a = cv2.remap(
               rgb_a, gx + ft0[..., 0], gy + ft0[..., 1],
               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
           )
           warp_b = cv2.remap(
               rgb_b, gx + ft1[..., 0], gy + ft1[..., 1],
               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
           )
           mid = cv2.addWeighted(warp_a, om_t, warp_b, t, 0.0)
           results.append(
               QImage(mid.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
           )
       return tuple(results)

   for sub in range(1, factor):
       t = sub / float(factor)
       mid = np.clip(
           np.rint(rgb_a.astype(np.float32) * (1.0 - t) + rgb_b.astype(np.float32) * t),
           0,
           255,
       ).astype(np.uint8)
       results.append(
           QImage(mid.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
       )
   return tuple(results)


class _InterpResult(QObject):
   done = Signal(int, int, object)


class _InterpJob(QRunnable):
   def __init__(self, generation: int, pair_idx: int, rgb_a: np.ndarray, rgb_b: np.ndarray, factor: int):
       super().__init__()
       self.generation = generation
       self.pair_idx = pair_idx
       self.rgb_a = rgb_a
       self.rgb_b = rgb_b
       self.factor = factor
       self.result = _InterpResult()

   def run(self):
       try:
           images = interpolate_pair(self.rgb_a, self.rgb_b, self.factor)
       except Exception:
           images = ()
       self.result.done.emit(self.generation, self.pair_idx, images)


class TurntableCanvas(QWidget):
   """支持鼠标左右无缝循环拖拽旋转的 360° 序列帧播放器画布。"""
   frame_changed = Signal(int)
   def __init__(self, parent=None):
       super().__init__(parent)
       self.setMinimumSize(460, 360)
       self.setCursor(Qt.OpenHandCursor)
       self._count = 0
       self._real_count = 0
       self._interp_factor = 1
       self._pix = None
       self._scaled_pix = None
       self._scaled_key = None
       self._current_idx: int = 0
       self._displayed_idx = 0
       self._dragging = False
       self._drag_start_x = 0.0
       self._drag_start_idx = 0
       self._pixels_per_frame = 12.0  # 根据总帧数自适应，保持一致的一圈拖拽手感
       self._language = "zh-CN"
       self._theme = "dark"
       self.message = ""
   def set_language(self, language: str) -> None:
       self._language = language
       self.update()
   def set_theme(self, theme: str) -> None:
       self._theme = theme
       self.update()
   def reset(self, count, *, real_count=None, interp_factor: int = 1):
       self._count = count
       self._real_count = count if real_count is None else real_count
       self._interp_factor = max(1, int(interp_factor))
       self._pixels_per_frame = max(4.0, min(14.0, 420.0 / max(1, count)))
       self._current_idx = 0
       self._displayed_idx = 0
       self._dragging = False
       self._pix = None
       self._scaled_pix = None
       self._scaled_key = None
       self.message = ""
       self.setToolTip("")
       self.update()

   def set_frame_index(self, idx: int) -> None:
       if self._count:
           self._current_idx = idx % self._count
           self.frame_changed.emit(self._current_idx)

   def step_next(self) -> None:
       self.set_frame_index(self._current_idx + 1)

   def mousePressEvent(self, event: QMouseEvent) -> None:
       if event.button() == Qt.LeftButton and self._count:
           self._dragging = True
           self._drag_start_x = event.position().x()
           self._drag_start_idx = self._current_idx
           self.setCursor(Qt.ClosedHandCursor)
   def mouseMoveEvent(self, event: QMouseEvent) -> None:
       if self._dragging and self._count:
           dx = event.position().x() - self._drag_start_x
           delta_frames = int(round(dx / self._pixels_per_frame))
           new_idx = (self._drag_start_idx + delta_frames) % self._count
           if new_idx != self._current_idx:
               self._current_idx = new_idx
               self.frame_changed.emit(self._current_idx)
   def mouseReleaseEvent(self, event: QMouseEvent) -> None:
       self._dragging = False
       self.setCursor(Qt.OpenHandCursor)
   def paintEvent(self, event) -> None:
       painter = QPainter(self)
       painter.fillRect(self.rect(), QColor("#ffffff" if self._theme == "light" else "#121418"))
       if self._pix is None:
           painter.setPen(QColor("#596579" if self._theme == "light" else "#7c8594"))
           painter.drawText(
               self.rect(),
               Qt.AlignCenter,
               self.message or ("After processing, drag left or right to inspect the 360° sequence"
               if self._language == "en"
               else "批处理完成后，可在此按住鼠标左右拖动\n以 360° 序列帧动画检查物体居中稳定性与连贯性"),
           )
           return
       pix = self._pix
       scaled = pix.size().scaled(self.size(), Qt.KeepAspectRatio)
       x = (self.width() - scaled.width()) // 2
       y = (self.height() - scaled.height()) // 2
       dpr = max(1.0, float(self.devicePixelRatioF()))
       target_w = max(1, int(round(scaled.width() * dpr)))
       target_h = max(1, int(round(scaled.height() * dpr)))
       key = (pix.cacheKey(), target_w, target_h, dpr)
       if self._scaled_key != key or self._scaled_pix is None:
           rendered = pix.scaled(
               target_w,
               target_h,
               Qt.AspectRatioMode.IgnoreAspectRatio,
               Qt.TransformationMode.SmoothTransformation,
           )
           rendered.setDevicePixelRatio(dpr)
           self._scaled_pix = rendered
           self._scaled_key = key
       painter.drawPixmap(x, y, self._scaled_pix)
       # 左上角显示真实帧序号与平滑角度估算
       n = max(1, self._count)
       real_n = max(1, self._real_count)
       real_idx = (self._displayed_idx // self._interp_factor) % real_n
       angle = int(round((self._displayed_idx / n) * 360))
       badge_text = (
           f"Frame {real_idx + 1}/{real_n}  (~{angle}°)"
           if self._language == "en"
           else f"帧 {real_idx + 1}/{real_n}  (~{angle}°)"
       )
       painter.fillRect(12, 12, 145, 26, QColor(24, 26, 31, 185))
       painter.setPen(QColor("#ffffff"))
       painter.drawText(QRect(12, 12, 145, 26), Qt.AlignCenter, badge_text)

class Preview360Widget(QWidget):
   """360° 序列快速预览模块（鼠标拖拽 + 滑块 + 自动旋转开关 + 光流预览补帧）。"""
   def __init__(self, parent=None):
       super().__init__(parent)
       self._playing = False
       self._active = False
       self._language = "zh-CN"
       self._real_count = 0
       self._interp_factor = 1
       self._virtual_count = 0
       self._interp_gen = 0
       self._interp_active_jobs = 0
       self._interp_cache = {}
       self._interp_in_flight = set()
       self._interp_done = set()
       self._timer = QTimer(self)
       self._timer.setInterval(70)
       self._timer.timeout.connect(self._on_timer_tick)
       layout = QVBoxLayout(self)
       self.canvas = TurntableCanvas()
       workers = max(1, min(3, (os.cpu_count() or 2) - 1))
       self._interp_max_workers = workers
       self.loader = PreviewLoader(
           self,
           capacity=72,
           offsets=(0, 1, -1, 2, -2, 3, -3),
           prewarm=True,
           max_workers=workers,
       )
       self.loader.ready.connect(self._on_real_frame_ready)
       self.loader.cached.connect(self._on_real_frame_cached)
       self.canvas.frame_changed.connect(self._sync_slider)
       self.canvas.frame_changed.connect(self._request_virtual_frame)
       layout.addWidget(self.canvas, 1)
       ctrl_row = QHBoxLayout()
       self.play_btn = MotionButton("自动旋转")
       self.play_btn.setEnabled(False)
       self.play_btn.clicked.connect(self._toggle_play)
       ctrl_row.addWidget(self.play_btn)
       self.slider = QSlider(Qt.Horizontal)
       self.slider.setRange(0, 0)
       self.slider.valueChanged.connect(self.canvas.set_frame_index)
       ctrl_row.addWidget(self.slider, 1)
       self.frame_label = QLabel("0 / 0")
       self.frame_label.setMinimumWidth(64)
       self.frame_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
       ctrl_row.addWidget(self.frame_label)
       self.footer_layout = ctrl_row
       layout.addLayout(ctrl_row)

   @property
   def interp_busy(self) -> bool:
       return self._interp_active_jobs > 0

   def set_language(self, language: str) -> None:
       self._language = language
       self.play_btn.setText(("Pause Rotation" if self._playing else "Auto Rotate") if language == "en" else ("暂停旋转" if self._playing else "自动旋转"))
       self.canvas.set_language(language)
       self._sync_slider(self.canvas._current_idx)
   def set_theme(self, theme: str) -> None:
       self.canvas.set_theme(theme)
   def showEvent(self, event):
       super().showEvent(event)
       self._active = True
       self.loader.set_active(True)
       self._schedule_interp()

   def hideEvent(self, event):
       self._stop_play()
       self._active = False
       self.loader.set_active(False)
       super().hideEvent(event)

   def load_sequence(self, image_paths: List[str], max_preview_dim: int = 900) -> None:
       self._stop_play()
       self._real_count = len(image_paths)
       self._interp_factor = interpolation_factor(self._real_count)
       self._virtual_count = self._real_count * self._interp_factor
       self._interp_gen += 1
       self._interp_cache.clear()
       self._interp_in_flight.clear()
       self._interp_done.clear()
       if self._virtual_count > 1:
           # Keep a comfortable ~3s full 360° turn regardless of frame count.
           self._timer.setInterval(max(25, min(70, round(3000 / self._virtual_count))))
       else:
           self._timer.setInterval(70)
       self.canvas.reset(
           self._virtual_count,
           real_count=self._real_count,
           interp_factor=self._interp_factor,
       )
       self.play_btn.setEnabled(self._real_count > 1)
       self.slider.blockSignals(True)
       self.slider.setRange(0, max(0, self._virtual_count - 1))
       self.slider.blockSignals(False)
       self._sync_slider(0)
       self.loader.reset([(path,) for path in image_paths], max_preview_dim)

   def _show_pixmap(self, virtual_idx: int, pixmap: QPixmap, tooltip: str = "") -> None:
       self.canvas.setToolTip(tooltip)
       self.canvas._pix = pixmap
       self.canvas._displayed_idx = virtual_idx
       self.canvas.message = ""
       self.canvas.update()

   def _request_virtual_frame(self, virtual_idx: int) -> None:
       if not self._real_count:
           return
       real_idx = (virtual_idx // self._interp_factor) % self._real_count
       sub = virtual_idx % self._interp_factor
       if sub == 0:
           self.loader.request(real_idx)
           return
       interp_pix = self._interp_cache.get(virtual_idx)
       if interp_pix is not None:
           self.loader.current = real_idx
           self._show_pixmap(virtual_idx, interp_pix)
           return
       # Before background optical flow finishes, fall back smoothly to the nearest real frame.
       self.loader.request(real_idx)
       self._schedule_interp()

   def _on_real_frame_ready(self, real_idx, pixels, error):
       if not self._real_count:
           return
       cur_v = self.canvas._current_idx
       cur_real = (cur_v // self._interp_factor) % self._real_count
       if real_idx != cur_real:
           return
       sub = cur_v % self._interp_factor
       if sub > 0 and cur_v in self._interp_cache:
           return
       english = self._language == "en"
       self.canvas.setToolTip(error)
       if pixels:
           display_idx = cur_v if sub == 0 else real_idx * self._interp_factor
           self._show_pixmap(display_idx, pixels[0], tooltip=error)
       elif error:
           self.canvas._pix = None
           self.canvas._scaled_pix = None
           self.canvas._scaled_key = None
           self.canvas.message = "Frame unavailable" if english else "此帧读取失败"
           self.canvas.update()
       elif self.canvas._pix is None:
           self.canvas.message = "Loading…" if english else "正在加载预览…"
           self.canvas.update()

   @Slot(int)
   def _on_real_frame_cached(self, _real_idx: int) -> None:
       self._schedule_interp()

   def _next_interp_pair(self):
       n = self._real_count
       if self._interp_factor <= 1 or n < 2:
           return None
       cur_real = (self.canvas._current_idx // self._interp_factor) % n
       checked = set()
       max_step = n // 2 + 1
       candidates = [cur_real]
       for step in range(1, max_step + 1):
           candidates.append((cur_real + step) % n)
           candidates.append((cur_real - step) % n)
       for pair_idx in candidates:
           if pair_idx in checked:
               continue
           checked.add(pair_idx)
           if pair_idx in self._interp_done or pair_idx in self._interp_in_flight:
               continue
           nxt = (pair_idx + 1) % n
           entry_a = self.loader.cache.get(pair_idx)
           entry_b = self.loader.cache.get(nxt)
           if entry_a and entry_a[0] and entry_b and entry_b[0]:
               return pair_idx, entry_a[0][0], entry_b[0][0]
       return None

   def _schedule_interp(self) -> None:
       if not self._active or self._interp_factor <= 1 or self._real_count < 2:
           return
       while self._interp_active_jobs < self._interp_max_workers:
           item = self._next_interp_pair()
           if item is None:
               return
           pair_idx, pix_a, pix_b = item
           rgb_a = _pixmap_to_rgb(pix_a)
           rgb_b = _pixmap_to_rgb(pix_b)
           job = _InterpJob(
               self._interp_gen, pair_idx, rgb_a, rgb_b, self._interp_factor
           )
           job.result.done.connect(self._on_interp_done, Qt.ConnectionType.QueuedConnection)
           self._interp_active_jobs += 1
           self._interp_in_flight.add(pair_idx)
           QThreadPool.globalInstance().start(job)

   @Slot(int, int, object)
   def _on_interp_done(self, generation: int, pair_idx: int, images) -> None:
       self._interp_active_jobs = max(0, self._interp_active_jobs - 1)
       if generation == self._interp_gen:
           self._interp_in_flight.discard(pair_idx)
           self._interp_done.add(pair_idx)
           if images:
               for sub, qimg in enumerate(images, start=1):
                   v_idx = pair_idx * self._interp_factor + sub
                   pix = QPixmap.fromImage(qimg)
                   self._interp_cache[v_idx] = pix
                   if self._active and v_idx == self.canvas._current_idx:
                       self._show_pixmap(v_idx, pix)
       self._schedule_interp()

   def _sync_slider(self, idx: int) -> None:
       real_total = self._real_count
       real_idx = (idx // self._interp_factor) % real_total if real_total else 0
       self.slider.blockSignals(True)
       self.slider.setValue(idx)
       self.slider.blockSignals(False)
       label = f"{real_idx + 1 if real_total else 0} / {real_total}"
       self.frame_label.setText(("Frame " if self._language == "en" else "") + label)

   def _on_timer_tick(self) -> None:
       if not self._real_count:
           return
       real_idx = (self.canvas._current_idx // self._interp_factor) % self._real_count
       if real_idx in self.loader.cache:
           self.canvas.step_next()
   def _toggle_play(self) -> None:
       if self._playing:
           self._stop_play()
       else:
           self._playing = True
           self.play_btn.setText("Pause Rotation" if self._language == "en" else "暂停旋转")
           self._timer.start()
   def _stop_play(self) -> None:
       self._playing = False
       self.play_btn.setText("Auto Rotate" if self._language == "en" else "自动旋转")
       self._timer.stop()




