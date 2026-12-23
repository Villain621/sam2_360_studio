"""Lightweight, dependency-free Qt vector icons and UI motion."""
from math import cos, sin, pi
from time import monotonic

from PySide6.QtCore import (
    QByteArray, QEasingCurve, QEvent, QPointF, QRect, QRectF, QSize, Qt, QTimer, QVariantAnimation,
)
from PySide6.QtGui import (
    QColor, QIcon, QLinearGradient, QPainter, QPen, QPixmap,
    QRadialGradient, QRegion,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QPushButton, QWidget


def _svg_icon(name: str, color: str, accent: str, fill: str) -> str:
    """Return a clean 24x24 Lucide/Figma-style vector SVG definition."""
    if name == "box":
        # Four rounded viewfinder brackets + translucent inner selection frame.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="7.2" y="7.2" width="9.6" height="9.6" rx="2.2" fill="{fill}" stroke="{color}" stroke-width="1.5" stroke-dasharray="2.4 1.8"/>
          <path d="M4 8.5V6.2A2.2 2.2 0 0 1 6.2 4H8.5" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M15.5 4h2.3A2.2 2.2 0 0 1 20 6.2v2.3" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M20 15.5v2.3a2.2 2.2 0 0 1-2.2 2.2h-2.3" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M8.5 20H6.2A2.2 2.2 0 0 1 4 17.8v-2.3" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    if name == "point":
        # Precision segmentation reticle with soft target halo and crisp center dot.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="6.4" fill="{fill}" stroke="{color}" stroke-width="1.75"/>
          <path d="M12 2.6v3M12 18.4v3M2.6 12h3M18.4 12h3" stroke="{color}" stroke-width="1.9" stroke-linecap="round"/>
          <circle cx="12" cy="12" r="2.4" fill="{color}"/>
        </svg>"""
    if name == "clear_box":
        # Dashed corner-bracket selection box with a clean bottom-right x badge.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="4" y="4" width="13.5" height="13.5" rx="2.5" fill="{fill}" stroke="{color}" stroke-width="1.4" stroke-dasharray="2.6 2.1" opacity="0.72"/>
          <path d="M3.5 8V6a2.5 2.5 0 0 1 2.5-2.5h2" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M13.5 3.5h2A2.5 2.5 0 0 1 18 6v2" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M8 18H6a2.5 2.5 0 0 1-2.5-2.5v-2" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="17.2" cy="17.2" r="4.6" fill="{accent}"/>
          <path d="M15.4 15.4l3.6 3.6M19 15.4l-3.6 3.6" stroke="#ffffff" stroke-width="1.7" stroke-linecap="round"/>
        </svg>"""
    if name == "undo_point":
        # Sweeping undo arc returning to a highlighted point marker with halo.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M4.8 9.2A7.6 7.6 0 1 1 8.1 18.6" stroke="{color}" stroke-width="1.85" stroke-linecap="round"/>
          <path d="M4.2 4.6v4.8h4.8" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="12.2" cy="12.4" r="4.1" fill="{fill}"/>
          <circle cx="12.2" cy="12.4" r="2.2" fill="{accent}"/>
        </svg>"""
    if name == "clear_frame":
        # Single rounded photo frame card with minimal landscape mark + x badge.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="3.2" y="3.8" width="14.6" height="14.2" rx="2.8" fill="{fill}" stroke="{color}" stroke-width="1.75"/>
          <circle cx="8" cy="8.6" r="1.45" fill="{color}" opacity="0.85"/>
          <path d="M4.3 15.1l3.6-3.4a1.2 1.2 0 0 1 1.65 0l2.15 2.05" stroke="{color}" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>
          <circle cx="17.2" cy="17.2" r="4.6" fill="{accent}"/>
          <path d="M15.4 15.4l3.6 3.6M19 15.4l-3.6 3.6" stroke="#ffffff" stroke-width="1.7" stroke-linecap="round"/>
        </svg>"""
    if name == "clear_all":
        # Stacked layered frames (back card + front rounded card) + x badge.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M7.6 5.4V4.7A2.1 2.1 0 0 1 9.7 2.6h8.7a2.1 2.1 0 0 1 2.1 2.1v8.2a2.1 2.1 0 0 1-1.3 1.95" stroke="{color}" stroke-width="1.65" stroke-linecap="round" opacity="0.65"/>
          <rect x="3" y="6.8" width="12.6" height="12.6" rx="2.5" fill="{fill}" stroke="{color}" stroke-width="1.75"/>
          <path d="M4.2 16.5l3-2.9a1.1 1.1 0 0 1 1.55 0l2.1 2" stroke="{color}" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>
          <circle cx="7.4" cy="11.1" r="1.3" fill="{color}" opacity="0.85"/>
          <circle cx="17.2" cy="17.2" r="4.6" fill="{accent}"/>
          <path d="M15.4 15.4l3.6 3.6M19 15.4l-3.6 3.6" stroke="#ffffff" stroke-width="1.7" stroke-linecap="round"/>
        </svg>"""
    if name == "settings":
        # Clean rounded-tooth Lucide-style gear.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z" fill="{fill}" stroke="{color}" stroke-width="1.75" stroke-linejoin="round"/>
          <circle cx="12" cy="12" r="3" stroke="{color}" stroke-width="1.75"/>
        </svg>"""
    if name == "log":
        # Rounded terminal/console icon for the collapsible run log drawer.
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="3" y="4" width="18" height="16" rx="3" fill="{fill}" stroke="{color}" stroke-width="1.75"/>
          <path d="M7.2 9.2l2.9 2.8-2.9 2.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M12.2 14.8h4.5" stroke="{color}" stroke-width="1.75" stroke-linecap="round"/>
        </svg>"""
    if name == "chevron_up":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M6 14.8l6-6 6 6" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    if name == "chevron_down":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M6 9.2l6 6 6-6" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    if name == "zoom_in":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M12 5.5v13M5.5 12h13" stroke="{color}" stroke-width="2.1" stroke-linecap="round"/>
        </svg>"""
    if name == "zoom_out":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M5.5 12h13" stroke="{color}" stroke-width="2.1" stroke-linecap="round"/>
        </svg>"""
    if name == "fit":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <path d="M4 9V6.2A2.2 2.2 0 0 1 6.2 4H9" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M15 4h2.8A2.2 2.2 0 0 1 20 6.2V9" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M20 15v2.8a2.2 2.2 0 0 1-2.2 2.2H15" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M9 20H6.2A2.2 2.2 0 0 1 4 17.8V15" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <rect x="8.8" y="8.8" width="6.4" height="6.4" rx="1.2" fill="{fill}" stroke="{color}" stroke-width="1.4"/>
        </svg>"""
    if name == "history":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="7.8" fill="{fill}" stroke="none"/>
          <path d="M4.3 12A7.8 7.8 0 1 1 6.6 17.5" stroke="{color}" stroke-width="1.85" stroke-linecap="round"/>
          <path d="M4 7.6v4.6h4.6" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M12 8.2v4.1l2.8 1.7" stroke="{color}" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    if name == "panel_close":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="3" y="4" width="18" height="16" rx="2.6" stroke="{color}" stroke-width="1.75"/>
          <rect x="3.9" y="4.9" width="5.6" height="14.2" rx="1.6" fill="{fill}" stroke="none"/>
          <path d="M9.6 4.4v15.2" stroke="{color}" stroke-width="1.65"/>
          <path d="M15.8 9.2L13 12l2.8 2.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    if name == "panel_open":
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">
          <rect x="3" y="4" width="18" height="16" rx="2.6" stroke="{color}" stroke-width="1.75"/>
          <path d="M9.6 4.4v15.2" stroke="{color}" stroke-width="1.65"/>
          <path d="M13.2 9.2L16 12l-2.8 2.8" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>"""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"></svg>'


def _icon_pixmap(name: str, color: str, accent: str, fill: str) -> QPixmap:
    """Render SVG vector icon at 3x DPR for crisp Windows high-DPI displays."""
    svg = _svg_icon(name, color, accent, fill)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    pixmap = QPixmap(72, 72)
    pixmap.setDevicePixelRatio(3.0)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    renderer.render(painter, QRectF(0, 0, 24, 24))
    painter.end()
    return pixmap


def studio_icon(name: str, theme: str = "dark") -> QIcon:
    icon = QIcon()
    light = theme == "light"
    base = "#34455e" if light else "#d8e4f5"
    disabled = "#a3afbf" if light else "#616e80"
    accent_hover = "#2f74ff" if light else "#8cc2ff"
    badge_normal = "#e05263" if light else "#d95768"
    badge_hover = "#c93b4b" if light else "#f06878"
    badge_disabled = "#b9c2cf" if light else "#4a5361"
    undo_accent = "#2f74ff" if light else "#60a5fa"
    fill_off = "rgba(52,69,94,0.10)" if light else "rgba(216,228,245,0.12)"
    fill_active = "rgba(47,116,255,0.15)" if light else "rgba(140,194,255,0.18)"
    fill_on = "rgba(255,255,255,0.22)"
    fill_disabled = "rgba(128,128,128,0.06)"

    def badge_for(color_mode):
        if name == "undo_point":
            return undo_accent if color_mode == "normal" else (accent_hover if color_mode == "active" else disabled)
        return badge_normal if color_mode == "normal" else (badge_hover if color_mode == "active" else badge_disabled)

    for state, normal, fill_n in (
        (QIcon.State.Off, base, fill_off),
        (QIcon.State.On, "#ffffff", fill_on),
    ):
        icon.addPixmap(_icon_pixmap(name, normal, badge_for("normal"), fill_n), QIcon.Mode.Normal, state)
        icon.addPixmap(_icon_pixmap(name, disabled, badge_for("disabled"), fill_disabled), QIcon.Mode.Disabled, state)
        active_color = "#ffffff" if state == QIcon.State.On else accent_hover
        active_fill = fill_on if state == QIcon.State.On else fill_active
        icon.addPixmap(_icon_pixmap(name, active_color, badge_for("active"), active_fill), QIcon.Mode.Active, state)
        icon.addPixmap(_icon_pixmap(name, normal, badge_for("normal"), fill_n), QIcon.Mode.Selected, state)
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
