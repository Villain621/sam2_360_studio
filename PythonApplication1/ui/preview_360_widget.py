from pathlib import Path
from typing import List
from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
   QHBoxLayout,
   QLabel,
   QSlider,
   QVBoxLayout,
   QWidget,
)
from core.file_manager import load_image_rgb
from ui.prompt_canvas import numpy_rgb_to_qpixmap
from ui.effects import MotionButton

class TurntableCanvas(QWidget):
   """支持鼠标左右无缝循环拖拽旋转的 360° 序列帧播放器画布。"""
   frame_changed = Signal(int)
   def __init__(self, parent=None):
       super().__init__(parent)
       self.setMinimumSize(460, 360)
       self.setCursor(Qt.OpenHandCursor)
       self._frames: List[QPixmap] = []
       self._current_idx: int = 0
       self._dragging = False
       self._drag_start_x = 0.0
       self._drag_start_idx = 0
       self._pixels_per_frame = 12.0  # 鼠标每拖动 12px 切换 1 帧
       self._language = "zh-CN"
       self._theme = "dark"
   def set_language(self, language: str) -> None:
       self._language = language
       self.update()
   def set_theme(self, theme: str) -> None:
       self._theme = theme
       self.update()
   def set_frames(self, frames: List[QPixmap]) -> None:
       self._frames = frames
       self._current_idx = 0
       self.frame_changed.emit(0)
       self.update()
   def set_frame_index(self, idx: int) -> None:
       if not self._frames:
           return
       self._current_idx = idx % len(self._frames)
       self.update()
   def step_next(self) -> None:
       if not self._frames:
           return
       self._current_idx = (self._current_idx + 1) % len(self._frames)
       self.frame_changed.emit(self._current_idx)
       self.update()
   def mousePressEvent(self, event: QMouseEvent) -> None:
       if event.button() == Qt.LeftButton and self._frames:
           self._dragging = True
           self._drag_start_x = event.position().x()
           self._drag_start_idx = self._current_idx
           self.setCursor(Qt.ClosedHandCursor)
   def mouseMoveEvent(self, event: QMouseEvent) -> None:
       if self._dragging and self._frames:
           dx = event.position().x() - self._drag_start_x
           delta_frames = int(round(dx / self._pixels_per_frame))
           new_idx = (self._drag_start_idx + delta_frames) % len(self._frames)
           if new_idx != self._current_idx:
               self._current_idx = new_idx
               self.frame_changed.emit(self._current_idx)
               self.update()
   def mouseReleaseEvent(self, event: QMouseEvent) -> None:
       self._dragging = False
       self.setCursor(Qt.OpenHandCursor)
   def paintEvent(self, event) -> None:
       painter = QPainter(self)
       painter.setRenderHint(QPainter.SmoothPixmapTransform)
       painter.fillRect(self.rect(), QColor("#ffffff" if self._theme == "light" else "#121418"))
       if not self._frames:
           painter.setPen(QColor("#596579" if self._theme == "light" else "#7c8594"))
           painter.drawText(
               self.rect(),
               Qt.AlignCenter,
               "After processing, drag left or right to inspect the 360° sequence"
               if self._language == "en"
               else "批处理完成后，可在此按住鼠标左右拖动\n以 360° 序列帧动画检查物体居中稳定性与连贯性",
           )
           return
       pix = self._frames[self._current_idx]
       scaled = pix.size().scaled(self.size(), Qt.KeepAspectRatio)
       x = (self.width() - scaled.width()) // 2
       y = (self.height() - scaled.height()) // 2
       painter.drawPixmap(QRect(x, y, scaled.width(), scaled.height()), pix)
       # 左上角显示帧序号与角度估算
       n = len(self._frames)
       angle = int(round((self._current_idx / max(1, n)) * 360))
       badge_text = (
           f"Frame {self._current_idx + 1}/{n}  (~{angle}°)"
           if self._language == "en"
           else f"帧 {self._current_idx + 1}/{n}  (~{angle}°)"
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
       self.canvas.frame_changed.connect(self._sync_slider)
       layout.addWidget(self.canvas, 1)
       ctrl_row = QHBoxLayout()
       self.play_btn = MotionButton("自动旋转")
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
   def load_sequence(self, image_paths: List[str], max_preview_dim: int = 900) -> None:
       """将处理后的序列缓存为轻量 QPixmap 列表，确保 360° 拖拽零卡顿。"""
       self._stop_play()
       frames: List[QPixmap] = []
       for p_str in image_paths:
           rgb = load_image_rgb(Path(p_str))
           pix = numpy_rgb_to_qpixmap(rgb)
           if max(pix.width(), pix.height()) > max_preview_dim:
               pix = pix.scaled(
                   max_preview_dim,
                   max_preview_dim,
                   Qt.KeepAspectRatio,
                   Qt.SmoothTransformation,
               )
           frames.append(pix)
       self.canvas.set_frames(frames)
       self.slider.blockSignals(True)
       self.slider.setRange(0, max(0, len(frames) - 1))
       self.slider.setValue(0)
       self.slider.blockSignals(False)
       self.frame_label.setText(f"1 / {len(frames)}" if frames else "0 / 0")
   def _sync_slider(self, idx: int) -> None:
       total = self.slider.maximum() + 1 if self.slider.maximum() >= 0 else 0
       self.slider.blockSignals(True)
       self.slider.setValue(idx)
       self.slider.blockSignals(False)
       self.frame_label.setText(
           f"Frame {idx + 1} / {total}" if self._language == "en" else f"{idx + 1} / {total}"
       )
   def _on_timer_tick(self) -> None:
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




