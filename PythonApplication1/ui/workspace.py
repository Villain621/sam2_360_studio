"""Compact controls for annotation and the task queue."""
import math
from time import monotonic
from PySide6.QtCore import Qt, QRect, QPointF, QSize, QTimer, Signal, QVariantAnimation, QEasingCurve
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget, QStyledItemDelegate, QStyle


def aperture():
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(32, 32)
    p.setPen(Qt.NoPen)
    for i in range(6):
        p.setBrush(QColor(["#549bff", "#377cff", "#2264e8", "#337ffa", "#4d9cff", "#62b8ff"][i]))
        p.drawPolygon([QPointF(-14, -26), QPointF(13, -26), QPointF(20, -14), QPointF(-6, -14)])
        p.rotate(60)
    p.end()
    pix.setDevicePixelRatio(2)
    return pix


class FrameDial(QWidget):
    changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(58)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)
        self.position = 0.
        self.index = -1
        self.paths = []
        self.marks = set()
        self.motion = True
        self.en = self.light = False
        self.drag = None
        self.remainder = 0
        self.anim = QVariantAnimation(self)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(self._move)

    def reset(self, paths):
        self.anim.stop()
        self.paths = paths
        self.position, self.index = 0., 0 if paths else -1
        self.drag = None
        self.remainder = 0
        self.marks.clear()
        self.update()

    def _move(self, value):
        if not self.paths:
            return
        self.position = float(value)
        index = round(self.position) % len(self.paths)
        if index != self.index:
            self.index = index
            self.changed.emit(index)
        self.update()

    def snap(self, target, duration=150):
        self.anim.stop()
        if not duration or not self.motion or abs(target-self.position) < .01:
            self._move(target)
            return
        self.anim.setDuration(duration)
        self.anim.setStartValue(self.position)
        self.anim.setEndValue(float(target))
        self.anim.start()

    def step(self, delta):
        base = self.anim.endValue() if self.anim.state() == QVariantAnimation.Running else self.position
        self.snap(round(base) + delta, 110)

    def wheelEvent(self, event):
        amount = event.angleDelta().y() or event.angleDelta().x()
        if not amount:
            amount = 3 * (event.pixelDelta().y() or event.pixelDelta().x())
        self.remainder -= amount
        delta = int(self.remainder / 120)
        if delta:
            self.remainder -= 120 * delta
            self.step(delta)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.step(1 if event.key() == Qt.Key_Right else -1)
        else:
            super().keyPressEvent(event)

    def spacing(self):
        return max(35, min(76, (self.width()-260)/9))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.paths:
            self.anim.stop()
            self.drag = (e.position().x(), self.position)
            self.last, self.velocity = monotonic(), 0.
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.drag:
            now = monotonic()
            target = self.drag[1] + (self.drag[0]-e.position().x())/self.spacing()
            self.velocity = (target-self.position)/max(.015, now-self.last)
            self.last = now
            self._move(target)

    def mouseReleaseEvent(self, e):
        if not self.drag:
            return
        x = e.position().x()
        if abs(x-self.drag[0]) < 4:
            shift = (x-self.width()/2)/self.spacing() if 128 < x < self.width()-128 else 0
            target = round(self.position+shift)
        else:
            extra = self.velocity*.09 if self.motion and monotonic()-self.last < .09 else 0
            target = round(self.position+max(-4, min(4, extra)))
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)
        self.snap(target, 220)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, n = self.width(), len(self.paths)
        fg = QColor("#35465d" if self.light else "#d6deec")
        blue = QColor("#1760dc" if self.light else "#63b0ff")
        p.setPen(fg)
        label = "Frame" if self.en else "当前帧"
        p.drawText(QRect(4, 0, 122, 58), Qt.AlignVCenter, f"{label}  {self.index+1:02} / {n:02}")
        if not n:
            return
        name = p.fontMetrics().elidedText(self.paths[self.index].name, Qt.ElideMiddle, 118)
        p.drawText(QRect(w-126, 0, 122, 58), Qt.AlignVCenter | Qt.AlignRight, name)
        p.setClipRect(126, 0, w-252, 58)
        gap = self.spacing()
        mid = round(self.position)
        count = min(n, 2*math.ceil(w/2/gap)+1)
        for i in range(mid-count//2, mid-count//2+count):
            x = round(w/2 + (i-self.position)*gap)
            if x < 113 or x > w-113:
                continue
            p.setOpacity(min(1., max(.12, (min(x, w-x)-117)/80)))
            idx = i % n
            p.setPen(QPen(blue if i == mid else fg, 2 if i == mid else 1))
            p.drawLine(x, 14, x, 26)
            p.drawText(QRect(x-24, 28, 48, 23), Qt.AlignCenter, f"{idx+1:02}")
            if idx in self.marks:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor("#1ac884"))
                p.drawEllipse(QPointF(x, 9), 3, 3)
        p.setOpacity(1)
        p.setPen(QPen(blue, 2))
        p.drawLine(w//2, 14, w//2, 26)


class QueueDelegate(QStyledItemDelegate):
    def __init__(self, tree):
        super().__init__(tree)
        self.tree = tree
        self.light = False
        self.motion = True
        self.values = {}
        self.timer = QTimer(self)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.tick)

    def progress(self, number, value):
        previous = self.values.get(number)
        if previous and previous[1] == value:
            return
        start = self.current(previous) if previous else value
        self.values[number] = (start, value, monotonic())
        self.tick()

    def current(self, entry):
        a, b, start = entry
        return a + (b-a)*min(1., (monotonic()-start)/.22) if self.motion else b

    def tick(self):
        active = any(self.tree.topLevelItem(i).data(1, Qt.UserRole) in ("running","restoring","cancelling")
                     for i in range(self.tree.topLevelItemCount()))
        active |= any(monotonic()-v[2] < .25 for v in self.values.values())
        if active and self.motion:
            if not self.timer.isActive():
                self.timer.start()
        else:
            self.timer.stop()
        self.tree.viewport().update()

    def sizeHint(self, option, index):
        return QSize(60, 45)

    def paint(self, p, opt, index):
        p.save()
        r = opt.rect
        p.setClipRect(r)
        p.setRenderHint(QPainter.Antialiasing)
        if opt.state & QStyle.State_Selected:
            p.fillRect(r, QColor(54, 126, 255, 48))
        elif opt.state & QStyle.State_MouseOver:
            p.fillRect(r, QColor(100, 150, 223, 24))
        p.fillRect(r.x(), r.bottom(), r.width(), 1, QColor(130, 148, 175, 42))
        status = index.siblingAtColumn(1).data(Qt.UserRole)
        fg = QColor("#23354b" if self.light else "#e4eaf4")
        green = "#008553" if self.light else "#41db93"
        amber = "#ad6500" if self.light else "#f7be49"
        color = QColor({"completed":green, "queued":amber, "failed":"#fa626b",
                        "cancelled":"#8894a8", "restored":"#aa85fc"}.get(status, "#398bff"))
        p.setPen(fg)
        if index.column() == 0:
            p.drawText(r.adjusted(10, 0, -3, 0), Qt.AlignVCenter,
                       p.fontMetrics().elidedText(index.data() or "", Qt.ElideMiddle, r.width()-14))
        elif index.column() == 1:
            p.translate(r.center())
            p.setPen(QPen(color, 1.8, Qt.SolidLine, Qt.RoundCap))
            if status in ("running", "restoring", "cancelling"):
                p.drawArc(-9,-9,18,18, int(-monotonic()*360*16) % 5760 if self.motion else 0, 4250)
            else:
                p.drawEllipse(-9,-9,18,18)
                if status == "queued":
                    p.drawLine(0,-5,0,0)
                    p.drawLine(0,0,4,2)
                elif status == "completed":
                    p.drawLine(-4,0,-1,3)
                    p.drawLine(-1,3,5,-3)
                elif status == "restored":
                    p.drawLine(-4,0,4,0)
                    p.drawLine(-4,0,0,-4)
                    p.drawLine(-4,0,0,4)
                else:
                    p.drawLine(-4,0,4,0) if status == "cancelled" else p.drawLine(-3,-3,3,3)
                    if status == "failed":
                        p.drawLine(-3,3,3,-3)
        else:
            number = index.siblingAtColumn(0).data(Qt.UserRole)
            value = self.current(self.values.get(number, (0,0,0)))
            p.drawText(r.adjusted(7,4,-6,-15), Qt.AlignVCenter, index.data() or "")
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(130,145,170,65))
            p.drawRoundedRect(r.left()+7,r.bottom()-12,r.width()-20,5,2,2)
            p.setBrush(color)
            p.drawRoundedRect(r.left()+7,r.bottom()-12,round((r.width()-20)*value/100),5,2,2)
        p.restore()
