import os
from typing import List
from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter
from PySide6.QtWidgets import (
   QHBoxLayout,
   QLabel,
   QSlider,
   QVBoxLayout,
   QWidget,
)
from ui.preview_loader import PreviewLoader
from ui.effects import MotionButton

class TurntableCanvas(QWidget):
   """支持鼠标左右无缝循环拖拽旋转的 360° 序列帧播放器画布。"""
   frame_changed = Signal(int)
   def __init__(self, parent=None):
       super().__init__(parent)
       self.setMinimumSize(460, 360)
       self.setCursor(Qt.OpenHandCursor)
       self._count = 0
       self._pix = None
       self._scaled_pix = None
       self._scaled_key = None
       self._current_idx: int = 0
       self._displayed_idx = 0
       self._dragging = False
       self._drag_start_x = 0.0
       self._drag_start_idx = 0
       self._pixels_per_frame = 12.0  # 鼠标每拖动 12px 切换 1 帧
       self._language = "zh-CN"
       self._theme = "dark"
       self.message = ""
   def set_language(self, language: str) -> None:
       self._language = language
       self.update()
   def set_theme(self, theme: str) -> None:
       self._theme = theme
       self.update()
   def reset(self, count):
       self._count = count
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
       # 左上角显示帧序号与角度估算
       n = self._count
       angle = int(round((self._displayed_idx / max(1, n)) * 360))
       badge_text = (
           f"Frame {self._displayed_idx + 1}/{n}  (~{angle}°)"
           if self._language == "en"
           else f"帧 {self._displayed_idx + 1}/{n}  (~{angle}°)"
       )
       painter.fillRect(12, 12, 145, 26, QColor(24, 26, 31, 185))
       painter.setPen(QColor("#ffffff"))
       painter.drawText(QRect(12, 12, 145, 26), Qt.AlignCenter, badge_text)

class Preview360Widget(QWidget):
   """360° 序列快速预览模块（鼠标拖拽 + 滑块 + 自动旋转开关）。"""
   def __init__(self, parent=None):
       super().__init__(parent)
       self._playing = False
       self._language = "zh-CN"
       self._timer = QTimer(self)
       self._timer.setInterval(70)  # ~14 FPS 顺滑检视
       self._timer.timeout.connect(self._on_timer_tick)
       layout = QVBoxLayout(self)
       self.canvas = TurntableCanvas()
       workers = max(1, min(3, (os.cpu_count() or 2) - 1))
       self.loader = PreviewLoader(
           self,
           capacity=72,
           offsets=(0, 1, -1, 2, -2, 3, -3),
           prewarm=True,
           max_workers=workers,
       )
       self.loader.ready.connect(self._display_frame)
       self.canvas.frame_changed.connect(self._sync_slider)
       self.canvas.frame_changed.connect(self.loader.request)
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
   def set_language(self, language: str) -> None:
       self._language = language
       self.play_btn.setText(("Pause Rotation" if self._playing else "Auto Rotate") if language == "en" else ("暂停旋转" if self._playing else "自动旋转"))
       self.canvas.set_language(language)
       self._sync_slider(self.canvas._current_idx)
   def set_theme(self, theme: str) -> None:
       self.canvas.set_theme(theme)
   def showEvent(self, event):
       super().showEvent(event)
       self.loader.set_active(True)

   def hideEvent(self, event):
       self._stop_play()
       self.loader.set_active(False)
       super().hideEvent(event)

   def load_sequence(self, image_paths: List[str], max_preview_dim: int = 900) -> None:
       self._stop_play()
       count = len(image_paths)
       self.canvas.reset(count)
       self.play_btn.setEnabled(count > 1)
       self.slider.blockSignals(True)
       self.slider.setRange(0, max(0, count - 1))
       self.slider.blockSignals(False)
       self._sync_slider(0)
       self.loader.reset([(path,) for path in image_paths], max_preview_dim)

   def _display_frame(self, idx, pixels, error):
       english = self._language == "en"
       self.canvas.setToolTip(error)
       if pixels:
           self.canvas._pix = pixels[0]
           self.canvas._displayed_idx = idx
           self.canvas.message = ""
           self.canvas.update()
       elif error:
           self.canvas._pix = None
           self.canvas._scaled_pix = None
           self.canvas._scaled_key = None
           self.canvas.message = "Frame unavailable" if english else "此帧读取失败"
           self.canvas.update()
       elif self.canvas._pix is None:
           self.canvas.message = "Loading…" if english else "正在加载预览…"
           self.canvas.update()

   def _sync_slider(self, idx: int) -> None:
       total = self.canvas._count
       self.slider.blockSignals(True)
       self.slider.setValue(idx)
       self.slider.blockSignals(False)
       label = f"{idx + 1 if total else 0} / {total}"
       self.frame_label.setText(("Frame " if self._language == "en" else "") + label)

   def _on_timer_tick(self) -> None:
       if self.canvas._current_idx in self.loader.cache:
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
