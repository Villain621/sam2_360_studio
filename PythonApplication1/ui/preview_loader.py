"""On-demand preview decoding. Only the GUI thread creates QPixmaps."""
from collections import OrderedDict

from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap


def _extract_orig_size(image: QImage):
    w_text = image.text("orig_w")
    h_text = image.text("orig_h")
    if w_text and h_text:
        return int(w_text), int(h_text)
    return image.width(), image.height()


def decode_preview(path, limit):
    with Image.open(path) as source:
        orig_w, orig_h = source.size
        try:
            orientation = source.getexif().get(274)
        except Exception:
            orientation = None
        if orientation in (5, 6, 7, 8):
            orig_w, orig_h = orig_h, orig_w
        # Reduce JPEG decoding work before allocating full-resolution pixels.
        if source.format == "JPEG":
            source.draft("RGB", (limit, limit))
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        sampling = Image.Resampling.BILINEAR if limit <= 900 else Image.Resampling.LANCZOS
        image.thumbnail((limit, limit), sampling)
        data = image.tobytes()
        qimg = QImage(data, image.width, image.height, image.width * 3,
                      QImage.Format.Format_RGB888).copy()
        qimg.setText("orig_w", str(orig_w))
        qimg.setText("orig_h", str(orig_h))
        return qimg


class _Result(QObject):
    done = Signal(int, int, object, str)


class _Decode(QRunnable):
    def __init__(self, generation, index, paths, limit):
        super().__init__()
        self.generation, self.index = generation, index
        self.paths, self.limit = paths, limit
        self.result = _Result()

    def run(self):
        try:
            images = tuple(decode_preview(path, self.limit) for path in self.paths)
        except Exception as exc:
            self.result.done.emit(self.generation, self.index, (), str(exc))
        else:
            self.result.done.emit(self.generation, self.index, images, "")


class PreviewLoader(QObject):
    """One running decode per page. New requests replace pending work."""
    ready = Signal(int, object, str)

    def __init__(self, parent, capacity, offsets):
        super().__init__(parent)
        if capacity < len(set(offsets)) or not offsets or offsets[0] != 0:
            raise ValueError("Cache must fit the requested window, starting at the current frame")
        self.capacity = capacity
        self.offsets = offsets
        self.cache = OrderedDict()
        self.orig_sizes = {}
        self.generation = 0
        self.busy = False
        self.active = False
        self.groups = ()
        self.current = 0

    def orig_size(self, index, slot=0):
        sizes = self.orig_sizes.get(index)
        if sizes and 0 <= slot < len(sizes):
            return sizes[slot]
        return None

    def reset(self, groups, limit, start_index=0):
        self.generation += 1
        self.cache.clear()
        self.orig_sizes.clear()
        self.groups = groups
        self.limit = limit
        self.current = start_index if 0 <= start_index < len(groups) else 0
        self.request(self.current)

    def set_active(self, active):
        self.active = active
        if active:
            self.request(self.current)

    def request(self, index):
        if not 0 <= index < len(self.groups):
            return
        self.current = index
        if not self.active:
            return
        if index in self.cache:
            self.cache.move_to_end(index)
            self.ready.emit(index, *self.cache[index])
        else:
            self.ready.emit(index, (), "")
        self._schedule()

    def _schedule(self):
        if self.busy or not self.active or not self.groups:
            return
        for offset in self.offsets:
            index = (self.current + offset) % len(self.groups)
            if index in self.cache:
                continue
            job = _Decode(self.generation, index, self.groups[index], self.limit)
            job.result.done.connect(self._finish, Qt.ConnectionType.QueuedConnection)
            self.busy = True
            QThreadPool.globalInstance().start(job)
            return

    @Slot(int, int, object, str)
    def _finish(self, generation, index, images, error):
        self.busy = False
        if generation == self.generation and self.active:
            # Discard obsolete results from rapid scrubbing before pixmap conversion.
            wanted = {(self.current + n) % len(self.groups) for n in self.offsets}
            if index in wanted:
                sizes = tuple(_extract_orig_size(image) for image in images)
                pixels = tuple(QPixmap.fromImage(image) for image in images)
                self.cache[index] = (pixels, error)
                self.orig_sizes[index] = sizes
                if len(self.cache) > self.capacity:
                    victim = next(i for i in self.cache if i not in wanted)
                    del self.cache[victim]
                    self.orig_sizes.pop(victim, None)
                if index == self.current:
                    self.ready.emit(index, pixels, error)
        self._schedule()
