from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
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
    MIN_ZOOM = 0.25
    MAX_ZOOM = 8.0

    prompts_changed = Signal()
    zoom_changed = Signal(float)
    visibility_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._pixmap: Optional[QPixmap] = None
        self._scaled_pixmap: Optional[QPixmap] = None
        self._scaled_cache_key = None
        self._orig_w = 0
        self._orig_h = 0
        self._loading = False
        self._read_only = False
        self._error_message = ""
        self._theme = "dark"
        self._language = "zh-CN"
        self._draw_rect = QRect()

        self._mode: str = self.MODE_BOX
        self.setCursor(Qt.CrossCursor)

        self._zoom: float = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._panning = False
        self._pan_start = QPointF()
        self._pan_origin = QPointF()
        self._space_down = False

        self.points: List[Tuple[float, float]] = []
        self.labels: List[int] = []
        self.box: Optional[Tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)

        self._active_role: str = "foreground"
        self._active_label: str = ""
        self._active_color: QColor = QColor("#38bdf8")
        self._overlay_objects: List[Tuple[str, str, str, KeyframePrompt]] = []

        # 框选拖拽状态（画布坐标）
        self._dragging_box = False
        self._drag_start = QPoint()
        self._drag_curr = QPoint()

    def set_active_target(
        self,
        label: str,
        role: str,
        color_hex: str,
        overlays: Optional[List[Tuple[str, str, str, KeyframePrompt]]] = None,
    ) -> None:
        self._active_label = label
        self._active_role = "cutout" if role == "cutout" else "foreground"
        self._active_color = QColor(color_hex)
        self._overlay_objects = list(overlays) if overlays else []
        self.update()

    @property
    def zoom(self) -> float:
        return self._zoom

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def hideEvent(self, event) -> None:
        self.visibility_changed.emit(False)
        super().hideEvent(event)

    def set_read_only(self, read_only: bool) -> None:
        self._read_only = bool(read_only)
        if self._read_only:
            self._dragging_box = False
        self.setCursor(self._default_cursor())
        self.update()

    def _default_cursor(self):
        if self._space_down:
            return Qt.CursorShape.OpenHandCursor
        if self._read_only:
            return Qt.CursorShape.ArrowCursor
        return Qt.CursorShape.CrossCursor if self._mode == self.MODE_BOX else Qt.CursorShape.PointingHandCursor

    def _base_image_size(self) -> QSize:
        if self._orig_w > 0 and self._orig_h > 0:
            return QSize(self._orig_w, self._orig_h)
        if self._pixmap is not None and not self._pixmap.isNull():
            return self._pixmap.size()
        return QSize()

    def set_zoom(self, value: float, anchor: Optional[QPointF] = None) -> None:
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(value)))
        if abs(new_zoom - self._zoom) < 1e-4:
            return
        old_rect = self._compute_draw_rect()
        if anchor is None:
            anchor = QPointF(self.width() * 0.5, self.height() * 0.5)
        if old_rect.width() > 0 and old_rect.height() > 0:
            rel_x = (anchor.x() - old_rect.x()) / old_rect.width()
            rel_y = (anchor.y() - old_rect.y()) / old_rect.height()
        else:
            rel_x = rel_y = 0.5

        self._zoom = new_zoom
        if new_zoom <= 1.0 + 1e-4:
            self._pan = QPointF(0.0, 0.0)
        elif old_rect.width() > 0 and old_rect.height() > 0:
            fit = self._base_image_size().scaled(self.size(), Qt.KeepAspectRatio)
            new_w = fit.width() * self._zoom
            new_h = fit.height() * self._zoom
            new_x = anchor.x() - rel_x * new_w
            new_y = anchor.y() - rel_y * new_h
            self._pan = QPointF(
                (new_x + new_w * 0.5) - self.width() * 0.5,
                (new_y + new_h * 0.5) - self.height() * 0.5,
            )
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_in(self, anchor: Optional[QPointF] = None) -> None:
        self.set_zoom(self._zoom * 1.25, anchor=anchor)

    def zoom_out(self, anchor: Optional[QPointF] = None) -> None:
        self.set_zoom(self._zoom / 1.25, anchor=anchor)

    def reset_zoom(self) -> None:
        changed = abs(self._zoom - 1.0) >= 1e-4
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        if changed:
            self.zoom_changed.emit(self._zoom)
        self.update()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_language(self, language: str) -> None:
        self._language = language
        self.update()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self._dragging_box = False
        self.setCursor(self._default_cursor())
        self.update()

    def set_frame_pixmap(
        self, pixmap: QPixmap, orig_size: Optional[Tuple[int, int]] = None
    ) -> None:
        new_w, new_h = orig_size if orig_size else (pixmap.width(), pixmap.height())
        if (new_h, new_w) != (self._orig_h, self._orig_w):
            self._pan = QPointF(0.0, 0.0)
        self._orig_h, self._orig_w = int(new_h), int(new_w)
        self._pixmap = pixmap
        self._scaled_pixmap = None
        self._scaled_cache_key = None
        self._loading = False
        self._error_message = ""
        self.setToolTip("")
        self.update()

    def set_loading(self, loading: bool) -> None:
        self._loading = bool(loading)
        if self._loading:
            self._dragging_box = False
            self._error_message = ""
        self.update()

    def set_frame_error(self, message: str, detail: str = "") -> None:
        self._pixmap = None
        self._scaled_pixmap = None
        self._scaled_cache_key = None
        self._orig_w = 0
        self._orig_h = 0
        self._loading = False
        self._dragging_box = False
        self._error_message = message
        self.setToolTip(detail)
        self.update()

    def clear_frame(self) -> None:
        self._pixmap = None
        self._scaled_pixmap = None
        self._scaled_cache_key = None
        self._orig_w = 0
        self._orig_h = 0
        self._loading = False
        self._dragging_box = False
        self._error_message = ""
        self.setToolTip("")
        self.update()

    def load_frame(self, image_path: Path, prompt: Optional[KeyframePrompt] = None) -> None:
        rgb = load_image_rgb(image_path)
        new_h, new_w = rgb.shape[:2]
        self.set_frame_pixmap(numpy_rgb_to_qpixmap(rgb), orig_size=(new_w, new_h))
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
        fit = self._base_image_size().scaled(self.size(), Qt.KeepAspectRatio)
        scaled_w = max(1, int(round(fit.width() * self._zoom)))
        scaled_h = max(1, int(round(fit.height() * self._zoom)))
        cx = self.width() * 0.5 + self._pan.x()
        cy = self.height() * 0.5 + self._pan.y()
        x = int(round(cx - scaled_w * 0.5))
        y = int(round(cy - scaled_h * 0.5))
        return QRect(x, y, scaled_w, scaled_h)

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

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None or self._orig_w == 0:
            event.ignore()
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta > 0:
            self.zoom_in(anchor=event.position())
        elif delta < 0:
            self.zoom_out(anchor=event.position())
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            if not self._panning:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            if not self._panning:
                self.setCursor(self._default_cursor())
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        self._space_down = False
        self._panning = False
        self.setCursor(self._default_cursor())
        super().focusOutEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None or self._orig_w == 0:
            return

        if event.button() == Qt.MiddleButton or (self._space_down and event.button() == Qt.LeftButton):
            self._panning = True
            self._pan_start = event.position()
            self._pan_origin = QPointF(self._pan)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if self._loading or self._read_only:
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
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan = self._pan_origin + delta
            self.update()
            return
        if self._dragging_box and self._pixmap is not None:
            rect = self._compute_draw_rect()
            self._drag_curr = self._clamp_to_rect(event.position().toPoint(), rect)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._panning = False
            self.setCursor(self._default_cursor())
            return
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

    def _draw_image(self, painter: QPainter, draw_rect: QRect) -> None:
        if draw_rect.isEmpty() or self._pixmap is None:
            return
        # Cache the viewport-scaled pixmap at normal zoom so dragging boxes/points
        # blits 1:1 without resampling the preview image on every mouse move.
        max_w = max(1, int(self.width() * 1.5))
        max_h = max(1, int(self.height() * 1.5))
        if draw_rect.width() <= max_w and draw_rect.height() <= max_h:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            target_w = max(1, int(round(draw_rect.width() * dpr)))
            target_h = max(1, int(round(draw_rect.height() * dpr)))
            smooth = self._zoom < 3.0
            key = (self._pixmap.cacheKey(), target_w, target_h, smooth)
            if self._scaled_cache_key != key or self._scaled_pixmap is None:
                mode = (
                    Qt.TransformationMode.SmoothTransformation
                    if smooth
                    else Qt.TransformationMode.FastTransformation
                )
                scaled = self._pixmap.scaled(
                    target_w, target_h, Qt.AspectRatioMode.IgnoreAspectRatio, mode
                )
                scaled.setDevicePixelRatio(dpr)
                self._scaled_pixmap = scaled
                self._scaled_cache_key = key
            painter.drawPixmap(draw_rect.topLeft(), self._scaled_pixmap)
            return

        # When zoomed in, only scale and blit the visible sub-rectangle.
        visible = draw_rect.intersected(self.rect())
        if visible.isEmpty():
            return
        sx = self._pixmap.width() / float(draw_rect.width())
        sy = self._pixmap.height() / float(draw_rect.height())
        src = QRectF(
            (visible.x() - draw_rect.x()) * sx,
            (visible.y() - draw_rect.y()) * sy,
            visible.width() * sx,
            visible.height() * sy,
        )
        if self._zoom < 3.0:
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.drawPixmap(QRectF(visible), self._pixmap, src)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#e9edf3" if self._theme == "light" else "#121418"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#596579" if self._theme == "light" else "#7c8594"))
            if self._error_message:
                placeholder = self._error_message
            elif self._loading:
                placeholder = "Loading frame…" if self._language == "en" else "正在加载帧…"
            else:
                placeholder = (
                    "Choose an image sequence folder\nDraw boxes and refine points on multiple keyframes"
                    if self._language == "en"
                    else "请选择输入图片文件夹\n支持在多个关键帧上绘制 Bounding Box（框选）+ 精细标点"
                )
            painter.drawText(self.rect(), Qt.AlignCenter, placeholder)
            return

        self._draw_rect = self._compute_draw_rect()
        self._draw_image(painter, self._draw_rect)

        if self._loading:
            badge_text = "Loading…" if self._language == "en" else "加载中…"
            painter.fillRect(12, 12, 92, 26, QColor(24, 26, 31, 185))
            painter.setPen(QColor("#ffffff"))
            painter.drawText(QRect(12, 12, 92, 26), Qt.AlignCenter, badge_text)
            return

        def _draw_tag(anchor_rect: QRect, text: str, bg: QColor):
            if not text:
                return
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(text) + 12
            th = 20
            tx = max(self._draw_rect.left(), min(anchor_rect.left(), self._draw_rect.right() - tw))
            ty = anchor_rect.top() - th - 2
            if ty < self._draw_rect.top():
                ty = anchor_rect.top() + 2
            tag_rect = QRect(tx, ty, tw, th)
            painter.setPen(Qt.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(tag_rect, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(tag_rect, Qt.AlignCenter, text)

        # 0. 绘制同帧其他非当前目标的柔和参考轮廓
        for ov_label, ov_role, ov_hex, ov_kp in self._overlay_objects:
            ov_color = QColor(ov_hex)
            pen_color = QColor(ov_color)
            pen_color.setAlpha(155)
            fill_color = QColor(ov_color)
            fill_color.setAlpha(24 if ov_role == "cutout" else 18)
            if ov_kp.box is not None:
                x1, y1, x2, y2 = ov_kp.box
                b_rect = QRect(
                    self._image_to_widget(x1, y1, self._draw_rect),
                    self._image_to_widget(x2, y2, self._draw_rect),
                ).normalized()
                style = Qt.DashLine if ov_role == "cutout" else Qt.SolidLine
                painter.setPen(QPen(pen_color, 1.5, style))
                if ov_role == "cutout":
                    painter.setBrush(QColor(ov_color.red(), ov_color.green(), ov_color.blue(), 36))
                    painter.drawRect(b_rect)
                else:
                    painter.setBrush(fill_color)
                    painter.drawRect(b_rect)
                tag_bg = QColor(ov_color)
                tag_bg.setAlpha(175)
                _draw_tag(b_rect, ov_label, tag_bg)
            for (ix, iy), lbl in zip(ov_kp.points, ov_kp.labels):
                pt = self._image_to_widget(ix, iy, self._draw_rect)
                dot = QColor("#22c55e") if lbl == 1 else QColor("#ef4444")
                dot.setAlpha(150)
                ring = QColor(ov_color)
                ring.setAlpha(180)
                painter.setPen(QPen(ring, 1.5))
                painter.setBrush(dot)
                painter.drawEllipse(pt, 5, 5)

        active_color = self._active_color
        is_cutout = self._active_role == "cutout"

        # 1. 绘制当前目标已确定的 Bounding Box
        if self.box is not None and not self._dragging_box:
            x1, y1, x2, y2 = self.box
            p1 = self._image_to_widget(x1, y1, self._draw_rect)
            p2 = self._image_to_widget(x2, y2, self._draw_rect)
            box_rect = QRect(p1, p2).normalized()

            pen_style = Qt.DashLine if is_cutout else Qt.SolidLine
            painter.setPen(QPen(active_color, 2.2, pen_style))
            fill = QColor(active_color)
            fill.setAlpha(42 if is_cutout else 35)
            painter.setBrush(fill)
            painter.drawRect(box_rect)
            if is_cutout:
                from PySide6.QtGui import QBrush
                hatch = QColor(active_color)
                hatch.setAlpha(95)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(hatch, Qt.BrushStyle.BDiagPattern))
                painter.drawRect(box_rect)

            # 四角高亮小方块
            painter.setBrush(active_color)
            painter.setPen(Qt.NoPen)
            for corner in (
                box_rect.topLeft(),
                box_rect.topRight(),
                box_rect.bottomLeft(),
                box_rect.bottomRight(),
            ):
                painter.drawRect(corner.x() - 4, corner.y() - 4, 8, 8)

            if self._overlay_objects or is_cutout or self._active_label:
                tag_bg = QColor(active_color)
                tag_bg.setAlpha(225)
                _draw_tag(box_rect, self._active_label, tag_bg)

        # 2. 绘制正在拖拽中的临时虚线框
        if self._dragging_box:
            drag_rect = QRect(self._drag_start, self._drag_curr).normalized()
            drag_color = active_color if is_cutout else QColor("#facc15")
            painter.setPen(QPen(drag_color, 2, Qt.DashLine))
            drag_fill = QColor(drag_color)
            drag_fill.setAlpha(35)
            painter.setBrush(drag_fill)
            painter.drawRect(drag_rect)

        # 3. 绘制当前目标的正/负样本点
        for (ix, iy), lbl in zip(self.points, self.labels):
            pt = self._image_to_widget(ix, iy, self._draw_rect)
            color = QColor("#22c55e") if lbl == 1 else QColor("#ef4444")
            ring = active_color if is_cutout else QColor("#ffffff")
            painter.setPen(QPen(ring, 2.2))
            painter.setBrush(color)
            painter.drawEllipse(pt, 6, 6)




