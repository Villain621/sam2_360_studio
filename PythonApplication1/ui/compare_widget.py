from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
   QHBoxLayout,
   QLabel,
   QSlider,
   QVBoxLayout,
   QWidget,
)
from ui.frame_dial import FrameDial
from ui.preview_loader import PreviewLoader

class SplitCompareCanvas(QWidget):
   """支持鼠标直接左右拖拽分割线的双图对比画布。"""
   def __init__(self, parent=None):
       super().__init__(parent)
       self.setMinimumSize(460, 360)
       self._before_pix: Optional[QPixmap] = None
       self._after_pix: Optional[QPixmap] = None
       self._split_ratio: float = 0.5  # 0.0 ~ 1.0
       self._dragging = False
       self._language = "zh-CN"
       self._theme = "dark"
       self.message = ""
       self.setCursor(Qt.SplitHCursor)
   def set_language(self, language: str) -> None:
       self._language = language
       self.update()
   def set_theme(self, theme: str) -> None:
       self._theme = theme
       self.update()
   def set_images(self, before_pix: Optional[QPixmap], after_pix: Optional[QPixmap]) -> None:
       self._before_pix = before_pix
       self._after_pix = after_pix
       self.update()
   def set_split_ratio(self, ratio: float) -> None:
       self._split_ratio = max(0.0, min(1.0, ratio))
       self.update()
   def _update_ratio_from_x(self, x: float) -> None:
       if self.width() <= 0:
           return
       self._split_ratio = max(0.0, min(1.0, x / float(self.width())))
       self.update()
   def mousePressEvent(self, event: QMouseEvent) -> None:
       if event.button() == Qt.LeftButton:
           self._dragging = True
           self._update_ratio_from_x(event.position().x())
   def mouseMoveEvent(self, event: QMouseEvent) -> None:
       if self._dragging:
           self._update_ratio_from_x(event.position().x())
   def mouseReleaseEvent(self, event: QMouseEvent) -> None:
       self._dragging = False
   def _fit_rect(self, pix: QPixmap) -> QRect:
       scaled = pix.size().scaled(self.size(), Qt.KeepAspectRatio)
       x = (self.width() - scaled.width()) // 2
       y = (self.height() - scaled.height()) // 2
       return QRect(x, y, scaled.width(), scaled.height())
   def paintEvent(self, event) -> None:
       painter = QPainter(self)
       painter.setRenderHint(QPainter.SmoothPixmapTransform)
       painter.fillRect(self.rect(), QColor("#ffffff" if self._theme == "light" else "#121418"))
       if self._before_pix is None or self._after_pix is None:
           painter.setPen(QColor("#596579" if self._theme == "light" else "#7c8594"))
           painter.drawText(
               self.rect(),
               Qt.AlignCenter,
               self.message or ("After processing, drag to compare the original and result"
               if self._language == "en"
               else "批处理完成后，可在此滑动对比“处理前（备份原图） vs 处理后”效果"),
           )
           return
       split_x = int(self.width() * self._split_ratio)
       # 左侧绘制：处理前（原图）
       painter.save()
       painter.setClipRect(0, 0, split_x, self.height())
       painter.drawPixmap(self._fit_rect(self._before_pix), self._before_pix)
       painter.restore()
       # 右侧绘制：处理后（白底/居中裁剪图）
       painter.save()
       painter.setClipRect(split_x, 0, self.width() - split_x, self.height())
       painter.drawPixmap(self._fit_rect(self._after_pix), self._after_pix)
       painter.restore()
       # 绘制分割线与标签
       painter.setPen(QPen(QColor("#2f74ff"), 2))
       painter.drawLine(split_x, 0, split_x, self.height())
       # 中心手柄圆点
       cy = self.height() // 2
       painter.setBrush(QColor("#2f74ff"))
       painter.setPen(QPen(QColor("#ffffff"), 2))
       painter.drawEllipse(split_x - 10, cy - 10, 20, 20)
       # 左右文字角标
       painter.setPen(QColor("#ffffff"))
       painter.fillRect(12, 12, 74, 24, QColor(0, 0, 0, 150))
       painter.drawText(QRect(12, 12, 74, 24), Qt.AlignCenter, "Before" if self._language == "en" else "处理前")
       painter.fillRect(self.width() - 86, 12, 74, 24, QColor(47, 116, 255, 190))
       painter.drawText(QRect(self.width() - 86, 12, 74, 24), Qt.AlignCenter, "After" if self._language == "en" else "处理后")

class CompareSliderWidget(QWidget):
   """带帧选择器与底部 Slider 的完整对比模块。"""
   def __init__(self, parent=None):
       super().__init__(parent)
       self._backup_dir: Optional[Path] = None
       self._processed_paths: List[Path] = []
       self._language = "zh-CN"
       layout = QVBoxLayout(self)
       self.frame_dial = FrameDial(label_zh="对比帧", label_en="Frame", show_marks_hint=False)
       self.frame_dial.currentIndexChanged.connect(self._load_selected_pair)
       layout.addWidget(self.frame_dial)
       self.canvas = SplitCompareCanvas()
       self.loader = PreviewLoader(self, capacity=2, offsets=(0,))
       self.loader.ready.connect(self._display_pair)
       layout.addWidget(self.canvas, 1)
       slider_row = QHBoxLayout()
       self.split_label = QLabel("分割位置:")
       slider_row.addWidget(self.split_label)
       self.slider = QSlider(Qt.Horizontal)
       self.slider.setRange(0, 1000)
       self.slider.setValue(500)
       self.slider.valueChanged.connect(lambda v: self.canvas.set_split_ratio(v / 1000.0))
       slider_row.addWidget(self.slider, 1)
       self.footer_layout = slider_row
       layout.addLayout(slider_row)
   def set_language(self, language: str) -> None:
       self._language = language
       self.frame_dial.set_language(language)
       self.split_label.setText("Split position:" if language == "en" else "分割位置:")
       self.canvas.set_language(language)
   def set_theme(self, theme: str) -> None:
       self.frame_dial.set_theme(theme)
       self.canvas.set_theme(theme)
   def set_motion_enabled(self, enabled: bool) -> None:
       self.frame_dial.set_motion_enabled(enabled)
   def showEvent(self, event):
       super().showEvent(event)
       self.loader.set_active(True)

   def hideEvent(self, event):
       self.loader.set_active(False)
       super().hideEvent(event)

   def load_results(self, backup_dir: str, processed_paths: List[str]) -> None:
       from core.prb_backup import PrbImageRef, is_prb_file

       self._backup_dir = Path(backup_dir)
       self._processed_paths = [Path(p) for p in processed_paths]
       self.frame_dial.reset(self._processed_paths)
       self.canvas.message = ""
       self.canvas.setToolTip("")
       self.canvas.set_images(None, None)
       if backup_dir and is_prb_file(self._backup_dir):
           pairs = [(PrbImageRef(self._backup_dir, p.name), p) for p in self._processed_paths]
       else:
           pairs = [(self._backup_dir / p.name, p) for p in self._processed_paths]
       self.loader.reset(pairs, 2048)

   def _load_selected_pair(self, idx: int) -> None:
       self.loader.request(idx)

   def _display_pair(self, idx, pixels, error):
       self.canvas.setToolTip(error)
       if pixels:
           self.canvas.message = ""
           self.canvas.set_images(*pixels)
           return
       english = self._language == "en"
       self.canvas.message = (("Could not load comparison" if english else "对比图片读取失败")
                              if error else ("Loading…" if english else "正在加载对比图片…"))
       self.canvas.set_images(None, None)
