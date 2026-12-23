from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget

from config import KeyframePrompt
from core.file_manager import load_image_rgb


def numpy_rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class PromptCanvasWidget(QWidget):
    """
    SAM 2 关键帧混合交互画布：
    - 框选模式 (MODE_BOX)：左键拖拽绘制 Bounding Box（重复拖拽自动重绘新框）
    - 标点模式 (MODE_POINT)：左键添加前景正样本点（绿），右键添加背景负样本点（红）
    """

    MODE_BOX = "box"
    MODE_POINT = "point"

    prompts_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self._pixmap: Optional[QPixmap] = None
        self._orig_w = 0
        self._orig_h = 0
        self._theme = "dark"
        self._language = "zh-CN"
        self._draw_rect = QRect()

        self._mode: str = self.MODE_BOX
        self.setCursor(Qt.CrossCursor)

        self.points: List[Tuple[float, float]] = []
        self.labels: List[int] = []
        self.box: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)

        # 框选拖拽状态（画布坐标）
        self._dragging_box = False
        self._drag_start = QPoint()
        self._drag_curr = QPoint()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_language(self, language: str) -> None:
        self._language = language
        self.update()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._dragging_box = False
        self.setCursor(Qt.CrossCursor if mode == self.MODE_BOX else Qt.PointingHandCursor)
        self.update()

    def load_frame(self, image_path: Path, prompt: Optional[KeyframePrompt] = None) -> None:
        rgb = load_image_rgb(image_path)
        self._orig_h, self._orig_w = rgb.shape[:2]
        self._pixmap = numpy_rgb_to_qpixmap(rgb)
        self.set_prompt(prompt or KeyframePrompt(), emit_signal=False)

    def set_prompt(self, prompt: KeyframePrompt, emit_signal: bool = True) -> None:
        self.points = list(prompt.points)
        self.labels = list(prompt.labels)
        self.box = tuple(prompt.box) if prompt.box is not None else None
        self._dragging_box = False
        self.update()
        if emit_signal:
            self.prompts_changed.emit()

    def get_prompt(self) -> KeyframePrompt:
        return KeyframePrompt(
            points=list(self.points),
            labels=list(self.labels),
            box=tuple(self.box) if self.box is not None else None,
        )

    def clear_box(self) -> None:
        if self.box is not None:
            self.box = None
            self.prompts_changed.emit()
            self.update()

    def undo_point(self) -> None:
        if self.points:
            self.points.pop()
            self.labels.pop()
            self.prompts_changed.emit()
            self.update()

    def clear_prompts(self) -> None:
        self.points.clear()
        self.labels.clear()
        self.box = None
        self._dragging_box = False
        self.prompts_changed.emit()
        self.update()

    def add_center_prompt(self) -> None:
        if self._orig_w <= 0 or self._orig_h <= 0:
            return
        self.points.append((self._orig_w * 0.5, self._orig_h * 0.5))
        self.labels.append(1)
        self.prompts_changed.emit()
        self.update()

    def _compute_draw_rect(self) -> QRect:
        if self._pixmap is None or self._pixmap.isNull():
            return QRect()
        scaled = self._pixmap.size().scaled(self.size(), Qt.KeepAspectRatio)
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return QRect(x, y, scaled.width(), scaled.height())

    def _clamp_to_rect(self, pt: QPoint, rect: QRect) -> QPoint:
        cx = max(rect.left(), min(pt.x(), rect.right()))
        cy = max(rect.top(), min(pt.y(), rect.bottom()))
        return QPoint(cx, cy)

    def _widget_to_image(self, pt: QPoint, rect: QRect) -> Tuple[float, float]:
        rel_x = (pt.x() - rect.x()) / max(1, rect.width())
        rel_y = (pt.y() - rect.y()) / max(1, rect.height())
        img_x = max(0.0, min(float(self._orig_w), rel_x * self._orig_w))
        img_y = max(0.0, min(float(self._orig_h), rel_y * self._orig_h))
        return img_x, img_y

    def _image_to_widget(self, ix: float, iy: float, rect: QRect) -> QPoint:
        px = int(rect.x() + (ix / max(1, self._orig_w)) * rect.width())
        py = int(rect.y() + (iy / max(1, self._orig_h)) * rect.height())
        return QPoint(px, py)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None or self._orig_w == 0:
            return

        rect = self._compute_draw_rect()
        pos = event.position().toPoint()
        if not rect.contains(pos):
            return

        if self._mode == self.MODE_BOX:
            if event.button() == Qt.LeftButton:
                self._dragging_box = True
                self._drag_start = self._clamp_to_rect(pos, rect)
                self._drag_curr = self._drag_start
                self.update()
            elif event.button() == Qt.RightButton:
                # 框选模式下右键也允许快捷清除已有框
                self.clear_box()
        else:
            img_x, img_y = self._widget_to_image(pos, rect)
            if event.button() == Qt.LeftButton:
                self.points.append((img_x, img_y))
                self.labels.append(1)
            elif event.button() == Qt.RightButton:
                self.points.append((img_x, img_y))
                self.labels.append(0)
            else:
                return
            self.prompts_changed.emit()
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging_box and self._pixmap is not None:
            rect = self._compute_draw_rect()
            self._drag_curr = self._clamp_to_rect(event.position().toPoint(), rect)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging_box and event.button() == Qt.LeftButton:
            self._dragging_box = False
            rect = self._compute_draw_rect()
            end_pt = self._clamp_to_rect(event.position().toPoint(), rect)

            # 过滤误触的微小拖拽（宽或高小于 8px）
            if abs(end_pt.x() - self._drag_start.x()) >= 8 and abs(end_pt.y() - self._drag_start.y()) >= 8:
                ix1, iy1 = self._widget_to_image(self._drag_start, rect)
                ix2, iy2 = self._widget_to_image(end_pt, rect)
                self.box = (min(ix1, ix2), min(iy1, iy2), max(ix1, ix2), max(iy1, iy2))
                self.prompts_changed.emit()
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#e9edf3" if self._theme == "light" else "#121418"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#596579" if self._theme == "light" else "#7c8594"))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Choose an image sequence folder\nDraw boxes and refine points on multiple keyframes"
                if self._language == "en" else "请选择输入图片文件夹\n支持在多个关键帧上绘制 Bounding Box（框选）+ 精细标点",
            )
            return

        self._draw_rect = self._compute_draw_rect()
        painter.drawPixmap(self._draw_rect, self._pixmap)

        # 1. 绘制已确定的 Bounding Box
        if self.box is not None and not self._dragging_box:
            x1, y1, x2, y2 = self.box
            p1 = self._image_to_widget(x1, y1, self._draw_rect)
            p2 = self._image_to_widget(x2, y2, self._draw_rect)
            box_rect = QRect(p1, p2).normalized()

            painter.setPen(QPen(QColor("#38bdf8"), 2, Qt.SolidLine))
            painter.setBrush(QColor(56, 189, 248, 35))
            painter.drawRect(box_rect)

            # 四角高亮小方块
            painter.setBrush(QColor("#38bdf8"))
            painter.setPen(Qt.NoPen)
            for corner in (
                box_rect.topLeft(),
                box_rect.topRight(),
                box_rect.bottomLeft(),
                box_rect.bottomRight(),
            ):
                painter.drawRect(corner.x() - 4, corner.y() - 4, 8, 8)

        # 2. 绘制正在拖拽中的临时虚线框
        if self._dragging_box:
            drag_rect = QRect(self._drag_start, self._drag_curr).normalized()
            painter.setPen(QPen(QColor("#facc15"), 2, Qt.DashLine))
            painter.setBrush(QColor(250, 204, 21, 30))
            painter.drawRect(drag_rect)

        # 3. 绘制正/负样本点
        for (ix, iy), lbl in zip(self.points, self.labels):
            pt = self._image_to_widget(ix, iy, self._draw_rect)
            color = QColor("#22c55e") if lbl == 1 else QColor("#ef4444")
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(color)
            painter.drawEllipse(pt, 6, 6)




