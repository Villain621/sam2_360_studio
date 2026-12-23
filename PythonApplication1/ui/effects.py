"""Lightweight, dependency-free Qt vector icons and UI motion."""
from math import cos, sin, pi
from time import monotonic

from PySide6.QtCore import (
    QEasingCurve, QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation,
)
from PySide6.QtGui import (
    QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
    QRadialGradient, QRegion,
)
from PySide6.QtWidgets import QPushButton, QWidget


def _icon_pixmap(name: str, color: str) -> QPixmap:
    """Draw at twice the logical resolution for Windows high-DPI displays."""
    pixmap = QPixmap(48, 48)
    pixmap.setDevicePixelRatio(2.0)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)

    def line(x1, y1, x2, y2):
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    def cross(x, y, r=3.0):
        line(x-r, y-r, x+r, y+r)
        line(x-r, y+r, x+r, y-r)

    def corners(x, y, w, h, length=4):
        # Four independent crop handles rather than a filled rectangle.
        for cx, cy, dx, dy in ((x, y, 1, 1), (x+w, y, -1, 1),
                               (x, y+h, 1, -1), (x+w, y+h, -1, -1)):
            line(cx+dx*length, cy, cx, cy)
            line(cx, cy, cx, cy+dy*length)

    if name == "box":
        corners(4, 4, 16, 16, 5)
        p.drawRoundedRect(QRectF(8.5, 8.5, 7, 7), 1, 1)
    elif name == "point":
        p.drawEllipse(QRectF(5.5, 5.5, 13, 13))
        for x1, y1, x2, y2 in ((12,2.5,12,7),(12,17,12,21.5),
                                (2.5,12,7,12),(17,12,21.5,12)):
            line(x1,y1,x2,y2)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(12, 12), 1.5, 1.5)
    elif name == "clear_box":
        corners(3.5, 3.5, 12.5, 13, 4)
        cross(17.5, 17.5, 3.6)
    elif name == "undo_point":
        path = QPainterPath(QPointF(4.5, 9))
        path.cubicTo(8, 5, 17, 5.5, 19, 10)
        path.cubicTo(21.5, 15.5, 15, 19.5, 10, 18.5)
        p.drawPath(path)
        line(4.5, 9, 4.5, 3.5)
        line(4.5, 9, 10, 9)
        p.setBrush(QColor(color))
        p.drawEllipse(QPointF(10, 18.5), 1.35, 1.35)
    elif name == "clear_frame":
        p.drawRoundedRect(QRectF(4, 4, 16, 16), 2, 2)
        cross(12, 12, 3.5)
    elif name == "clear_all":
        # Stacked frames distinguish this destructive action from one-frame clear.
        path = QPainterPath(QPointF(7, 3))
        path.lineTo(19, 3); path.quadTo(21, 3, 21, 5); path.lineTo(21, 17)
        p.drawPath(path)
        p.drawRoundedRect(QRectF(3, 7, 14, 14), 2, 2)
        cross(10, 14, 3)
    elif name == "fit":
        corners(3, 3, 18, 18, 6)
    elif name == "terminal":
        p.drawRoundedRect(QRectF(2, 4, 20, 16), 2, 2)
        line(6, 9, 9, 12)
        line(9, 12, 6, 15)
        line(12, 15, 17, 15)
    elif name == "history":
        p.drawArc(QRectF(3, 3, 18, 18), 155*16, -318*16)
        line(3, 4, 3, 9)
        line(3, 9, 8, 9)
        line(12, 7, 12, 12)
        line(12, 12, 16, 14)
    elif name == "settings":
        gear = QPainterPath()
        for i in range(32):
            angle = -pi / 2 + i * pi / 16
            radius = 9.2 if i % 4 in (1, 2) else 7.2
            x, y = 12 + cos(angle) * radius, 12 + sin(angle) * radius
            if i == 0:
                gear.moveTo(x, y)
            else:
                gear.lineTo(x, y)
        gear.closeSubpath()
        p.drawPath(gear)
        p.drawEllipse(QRectF(9, 9, 6, 6))
    p.end()
    return pixmap


def studio_icon(name: str, theme: str = "dark") -> QIcon:
    icon = QIcon()
    base = "#354861" if theme == "light" else "#d6e2f3"
    disabled = "#a9b5c6" if theme == "light" else "#697586"
    accent = "#315eab" if theme == "light" else "#96c6ff"
    for state, normal in ((QIcon.State.Off, base), (QIcon.State.On, "#ffffff")):
        icon.addPixmap(_icon_pixmap(name, normal), QIcon.Mode.Normal, state)
        icon.addPixmap(_icon_pixmap(name, disabled), QIcon.Mode.Disabled, state)
        icon.addPixmap(_icon_pixmap(name, "#ffffff" if state == QIcon.State.On else accent),
                       QIcon.Mode.Active, state)
        icon.addPixmap(_icon_pixmap(name, normal), QIcon.Mode.Selected, state)
    return icon


class MotionButton(QPushButton):
    """Native QPushButton semantics, with a short animated hover/press sheen."""

    def __init__(self, text="", parent=None, *, icon_name=None):
        super().__init__(text, parent)
        self._icon_name = icon_name
        self._theme = "dark"
        self._motion_enabled = True
        self._hover_level = 0.0
        self._press_level = 0.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hover_animation = self._animation(self._set_hover)
        self._press_animation = self._animation(self._set_press)
        self.pressed.connect(lambda: self._animate(self._press_animation, self._press_level, 1.0, 85))
        self.released.connect(lambda: self._animate(self._press_animation, self._press_level, 0.0, 165))
        if icon_name:
            self.setIconSize(QSize(19, 19))
            self.set_theme(self._theme)

    def _animation(self, setter):
        animation = QVariantAnimation(self)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.valueChanged.connect(setter)
        return animation

    def _set_hover(self, value):
        self._hover_level = float(value)
        self.update()

    def _set_press(self, value):
        self._press_level = float(value)
        self.update()

    def _animate(self, animation, start, end, duration):
        animation.stop()
        if not self._motion_enabled or not self.isEnabled():
            return
        animation.setDuration(duration)
        animation.setStartValue(float(start))
        animation.setEndValue(float(end))
        animation.start()

    def set_motion_enabled(self, enabled):
        self._motion_enabled = bool(enabled)
        if not self._motion_enabled:
            self._hover_animation.stop()
            self._press_animation.stop()
            self._hover_level = self._press_level = 0.0
            self.update()

    def set_theme(self, theme):
        self._theme = theme
        if self._icon_name:
            self.setIcon(studio_icon(self._icon_name, theme))
        self.update()

    def enterEvent(self, event):
        super().enterEvent(event)
        self._animate(self._hover_animation, self._hover_level, 1.0, 165)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self._animate(self._hover_animation, self._hover_level, 0.0, 210)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled() and hasattr(self, "_hover_animation"):
            self._hover_animation.stop()
            self._press_animation.stop()
            self._hover_level = self._press_level = 0.0
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.isEnabled() or not self._motion_enabled:
            return
        hover = self._hover_level
        press = self._press_level
        if max(hover, press) < 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        light = self._theme == "light"
        color = QColor("#2f74ff" if light else "#8dc4ff")
        border = QColor(color)
        border.setAlpha(round(105 * hover + 55 * press))
        p.setPen(QPen(border, 1.2))
        sheen = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        top = QColor(color)
        top.setAlpha(round(23 * hover + 35 * press))
        bottom = QColor(color)
        bottom.setAlpha(round(4 * hover + 12 * press))
        sheen.setColorAt(0, top)
        sheen.setColorAt(1, bottom)
        p.setBrush(sheen)
        p.drawRoundedRect(rect, 6.0, 6.0)
        p.end()


class FlowBackdrop(QWidget):
    """Slow edge lighting; only repaint an edge region on the UI timer.

    Product preview canvases paint their own backgrounds, so this never overlays
    image pixels, masks, or comparison colors.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("flowBackdrop")
        self._theme = "dark"
        self._motion_enabled = True
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(80)  # 12.5 Hz, no continuous GPU rendering.
        self._timer.timeout.connect(self._tick)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def set_theme(self, theme):
        self._theme = theme
        self.update()

    def set_motion_enabled(self, enabled):
        self._motion_enabled = bool(enabled)
        self._phase = 0.0
        if self.isVisible() and self._motion_enabled:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self._motion_enabled:
            self._timer.start()

    def hideEvent(self, event):
        self._timer.stop()
        super().hideEvent(event)

    def _edge_rects(self):
        w, h = self.width(), self.height()
        n = 76
        return (QRect(0, 0, w, min(h,n)), QRect(0, max(0,h-n), w, min(h,n)),
                QRect(0, 0, min(w,n), h), QRect(max(0,w-n), 0, min(w,n), h))

    def _tick(self):
        if not self.isVisible() or self.window().isMinimized():
            return
        self._phase = (monotonic() % 18.0) * 2.0 * pi / 18.0
        dirty = QRegion()
        for rect in self._edge_rects():
            dirty = dirty.united(QRegion(rect))
        self.update(dirty)

    def paintEvent(self, event):
        p = QPainter(self)
        light = self._theme == "light"
        p.fillRect(event.rect(), QColor("#f4f6f9" if light else "#181a1f"))
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            p.end()
            return
        # Broad, low-opacity highlights slide along the edge in opposite phase.
        phase = self._phase
        for index, (bounds, center, radius, rgba) in enumerate((
            (self._edge_rects()[0], QPointF(w*(.50+.48*sin(phase)), 0), max(180,w*.36),
             (47, 116, 255, 42 if light else 75)),
            (self._edge_rects()[1], QPointF(w*(.50+.48*sin(phase+pi)), h), max(180,w*.32),
             (36, 199, 180, 31 if light else 61)),
            (self._edge_rects()[2], QPointF(0,h*(.50+.45*cos(phase))), max(150,h*.27),
             (47,116,255,31 if light else 47)),
            (self._edge_rects()[3], QPointF(w,h*(.50+.45*cos(phase+pi))), max(150,h*.27),
             (36,199,180,24 if light else 40)),
        )):
            # Elliptical glow reaches zero opacity at the inner edge of each
            # dirty strip, avoiding a visible rectangular cutoff.
            p.save()
            p.setClipRect(bounds, Qt.ClipOperation.IntersectClip)
            p.translate(center)
            if index < 2:
                p.scale(radius, bounds.height())
            else:
                p.scale(bounds.width(), radius)
            g = QRadialGradient(QPointF(0, 0), 1.0)
            g.setColorAt(0.0, QColor(*rgba))
            g.setColorAt(0.55, QColor(rgba[0], rgba[1], rgba[2], round(rgba[3] * .36)))
            g.setColorAt(1.0, QColor(rgba[0], rgba[1], rgba[2], 0))
            p.fillRect(QRectF(-1, -1, 2, 2), g)
            p.restore()
        p.end()
