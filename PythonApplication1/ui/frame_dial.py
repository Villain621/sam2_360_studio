"""Tactile horizontal scroll-wheel dial for switching sequence keyframes."""
import math
from time import monotonic

from PySide6.QtCore import QEasingCurve, QPointF, QRect, QRectF, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


class FrameDial(QWidget):
    """Minimal tick-mark scroll wheel with drag inertia, wheel scrub, click-snap and keyframe dots."""

    currentIndexChanged = Signal(int)

    def __init__(self, parent=None, *, label_zh: str = "当前帧", label_en: str = "Frame", show_marks_hint: bool = True):
        super().__init__(parent)
        self.setObjectName("frameDial")
        self.setFixedHeight(44)
        self.setMinimumWidth(260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._label_zh = label_zh
        self._label_en = label_en
        self._show_marks_hint = show_marks_hint
        self._paths = []
        self._marks = set()
        self._position = 0.0
        self._index = -1
        self._theme = "dark"
        self._language = "zh-CN"
        self._motion_enabled = True
        self._drag = None
        self._last_time = 0.0
        self._velocity = 0.0
        self._wheel_remainder = 0.0

        self._anim = QVariantAnimation(self)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._apply_position)
        self._refresh_tooltip()

    def currentIndex(self) -> int:
        return self._index

    def count(self) -> int:
        return len(self._paths)

    def setCurrentIndex(self, index: int, *, animate: bool = False) -> None:
        if not self._paths:
            return
        target = int(index) % len(self._paths)
        if animate:
            # Choose shortest wrap-around path.
            n = len(self._paths)
            cur_mod = self._position % n
            delta = (target - cur_mod + n / 2) % n - n / 2
            self.snap(self._position + delta, 160)
        else:
            self._anim.stop()
            self._apply_position(float(target))

    def reset(self, paths) -> None:
        self._anim.stop()
        self._paths = list(paths)
        self._marks.clear()
        self._position = 0.0
        self._index = 0 if self._paths else -1
        self._drag = None
        self._wheel_remainder = 0.0
        self._refresh_tooltip()
        self.update()

    def set_marks(self, indices) -> None:
        self._marks = {int(i) for i in indices if 0 <= int(i) < len(self._paths)}
        self.update()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_language(self, language: str) -> None:
        self._language = language
        self._refresh_tooltip()
        self.update()

    def set_motion_enabled(self, enabled: bool) -> None:
        self._motion_enabled = bool(enabled)
        if not self._motion_enabled and self._anim.state() == QVariantAnimation.State.Running:
            target = self._anim.endValue()
            self._anim.stop()
            self._apply_position(float(target))

    def _refresh_tooltip(self) -> None:
        english = self._language == "en"
        if self._show_marks_hint:
            hint = (
                "Drag, scroll, click a tick, or use ← / → keys · Green dot = annotated keyframe"
                if english
                else "左右拖动、滚轮、点击刻度或按 ← / → 切帧 · 绿点为已标注关键帧"
            )
        else:
            hint = (
                "Drag, scroll, click a tick, or use ← / → keys"
                if english
                else "左右拖动、滚轮、点击刻度或按 ← / → 切帧"
            )
        if self._paths and 0 <= self._index < len(self._paths):
            name = self._paths[self._index].name
            self.setToolTip(f"{name}\n{hint}")
        else:
            self.setToolTip(hint)

    def _apply_position(self, value) -> None:
        if not self._paths:
            return
        self._position = float(value)
        idx = round(self._position) % len(self._paths)
        if idx != self._index:
            self._index = idx
            self._refresh_tooltip()
            self.currentIndexChanged.emit(idx)
        self.update()

    def snap(self, target: float, duration: int = 150) -> None:
        self._anim.stop()
        if not duration or not self._motion_enabled or abs(target - self._position) < 0.01:
            self._apply_position(target)
            return
        self._anim.setDuration(duration)
        self._anim.setStartValue(self._position)
        self._anim.setEndValue(float(target))
        self._anim.start()

    def step(self, delta: int) -> None:
        if not self._paths:
            return
        base = (
            self._anim.endValue()
            if self._anim.state() == QVariantAnimation.State.Running
            else self._position
        )
        self.snap(round(base) + delta, 115)

    def _side_width(self) -> int:
        return max(124, min(156, int(self.width() * 0.24)))

    def _spacing(self) -> float:
        drum_w = max(80, self.width() - self._side_width() * 2)
        return max(26.0, min(50.0, drum_w / 8.5))

    def wheelEvent(self, event) -> None:
        if not self._paths:
            event.ignore()
            return
        amount = event.angleDelta().y() or event.angleDelta().x()
        if not amount:
            amount = 3 * (event.pixelDelta().y() or event.pixelDelta().x())
        self._wheel_remainder -= amount
        delta = int(self._wheel_remainder / 120)
        if delta:
            self._wheel_remainder -= 120 * delta
            self.step(delta)
        event.accept()

    def keyPressEvent(self, event) -> None:
        if not self._paths:
            super().keyPressEvent(event)
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step(-1)
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.step(1)
        elif event.key() == Qt.Key.Key_Home:
            self.setCurrentIndex(0, animate=True)
        elif event.key() == Qt.Key.Key_End:
            self.setCurrentIndex(len(self._paths) - 1, animate=True)
        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._paths:
            self._anim.stop()
            self._drag = (event.position().x(), self._position)
            self._last_time = monotonic()
            self._velocity = 0.0
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.setFocus(Qt.FocusReason.MouseFocusReason)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            return
        now = monotonic()
        dx = self._drag[0] - event.position().x()
        target = self._drag[1] + dx / self._spacing()
        self._velocity = (target - self._position) / max(0.015, now - self._last_time)
        self._last_time = now
        self._apply_position(target)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        x = event.position().x()
        start_x = self._drag[0]
        side = self._side_width()
        if abs(x - start_x) < 4:
            if side < x < self.width() - side:
                shift = (x - self.width() * 0.5) / self._spacing()
                target = round(self._position + shift)
            else:
                target = round(self._position)
        else:
            extra = (
                self._velocity * 0.085
                if self._motion_enabled and (monotonic() - self._last_time) < 0.09
                else 0.0
            )
            target = round(self._position + max(-4.0, min(4.0, extra)))
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.snap(float(target), 210)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        light = self._theme == "light"
        w, h = self.width(), self.height()
        n = len(self._paths)

        fg = QColor("#2a374b" if light else "#dde5f0")
        muted = QColor("#6e7f96" if light else "#8996aa")
        tick_color = QColor("#94a3b8" if light else "#6d7a8e")
        accent = QColor("#2563eb" if light else "#5ca8ff")
        dot_color = QColor("#10b981" if light else "#2dd49a")

        side = self._side_width()
        drum_left = side + 6
        drum_right = w - side - 6
        drum_w = drum_right - drum_left
        center_x = w * 0.5
        digits = max(2, len(str(n))) if n else 2

        # Left minimal readout: "当前帧  06 / 24" / "对比帧  06 / 24"
        label = self._label_en if self._language == "en" else self._label_zh
        counter = f"{self._index + 1:0{digits}d} / {n:0{digits}d}" if n else "00 / 00"
        left_font = QFont(p.font())
        left_font.setPointSizeF(9.5)
        left_font.setWeight(QFont.Weight.Medium)
        p.setFont(left_font)
        p.setPen(fg if n else muted)
        left_text = p.fontMetrics().elidedText(f"{label}  {counter}", Qt.TextElideMode.ElideRight, side - 8)
        p.drawText(
            QRect(4, 0, side - 8, h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            left_text,
        )

        # Right minimal filename
        name_font = QFont(p.font())
        name_font.setPointSizeF(9.0)
        name_font.setWeight(QFont.Weight.Normal)
        p.setFont(name_font)
        p.setPen(muted)
        if n and 0 <= self._index < n:
            name = p.fontMetrics().elidedText(self._paths[self._index].name, Qt.TextElideMode.ElideMiddle, side - 6)
            p.drawText(
                QRect(w - side, 0, side - 4, h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                name,
            )
        else:
            empty_text = "No frames" if self._language == "en" else "未加载序列"
            p.drawText(
                QRect(w - side, 0, side - 4, h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                empty_text,
            )

        if drum_w <= 24:
            p.end()
            return

        p.save()
        clip_path = QPainterPath()
        clip_path.addRect(QRectF(drum_left, 0, drum_w, h))
        p.setClipPath(clip_path)

        if not n:
            # Subtle empty tick baseline so the control still reads as a ruler.
            gap = 28.0
            half = drum_w * 0.5
            count = int(drum_w / gap) + 2
            for k in range(-count // 2, count // 2 + 1):
                x = center_x + k * gap
                norm = min(1.0, abs(x - center_x) / max(1.0, half))
                p.setOpacity(max(0.0, (1.0 - norm) * 0.35))
                p.setPen(QPen(tick_color, 1.0))
                p.drawLine(QPointF(x, 15), QPointF(x, 22))
            p.setOpacity(0.55)
            p.setPen(QPen(tick_color, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(center_x, 11), QPointF(center_x, 24))
            p.restore()
            p.end()
            return

        gap = self._spacing()
        half_drum = max(1.0, drum_w * 0.5)
        mid = round(self._position)

        num_font = QFont(p.font())
        num_font.setPointSizeF(8.5)
        active_font = QFont(p.font())
        active_font.setPointSizeF(9.0)
        active_font.setWeight(QFont.Weight.DemiBold)

        # Draw subtle minor half-ticks between frames for a crisp camera-dial look.
        visible_span = min(n, 2 * math.ceil(half_drum / gap) + 3)
        start_i = mid - (visible_span - 1) // 2
        stop_i = start_i + visible_span

        for i in range(start_i, stop_i):
            x = center_x + (i - self._position) * gap
            if x < drum_left - gap or x > drum_right + gap:
                continue
            norm = min(1.0, abs(x - center_x) / half_drum)
            alpha = max(0.0, 1.0 - norm ** 1.5)
            is_active = i == mid
            idx = i % n

            # Subtle half-step minor tick to the right (skip at outer end if non-wrapping small n).
            if i < stop_i - 1:
                mx = x + gap * 0.5
                if drum_left <= mx <= drum_right:
                    m_norm = min(1.0, abs(mx - center_x) / half_drum)
                    m_alpha = max(0.0, 1.0 - m_norm ** 1.5)
                    p.setOpacity(m_alpha * 0.48)
                    p.setPen(QPen(tick_color, 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    p.drawLine(QPointF(mx, 17.5), QPointF(mx, 22.5))

            # Major frame tick
            p.setOpacity(1.0 if is_active else max(0.08, alpha * 0.85))
            if is_active:
                p.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x, 12.0), QPointF(x, 24.5))
            else:
                p.setPen(QPen(tick_color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x, 14.5), QPointF(x, 22.5))

            # Frame number below tick
            p.setFont(active_font if is_active else num_font)
            p.setPen(accent if is_active else muted)
            p.drawText(
                QRectF(x - 18, 25.5, 36, 16),
                Qt.AlignmentFlag.AlignCenter,
                f"{idx + 1:0{digits}d}",
            )

            # Annotated keyframe green dot above tick
            if idx in self._marks:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(dot_color)
                p.drawEllipse(QPointF(x, 6.2), 2.3, 2.3)

        # Fixed slender center hairline indicator so dragging feels pinned to the center.
        p.setOpacity(0.95 if self.hasFocus() else 0.78)
        p.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(center_x, 12.0), QPointF(center_x, 24.5))

        p.restore()
        p.end()
