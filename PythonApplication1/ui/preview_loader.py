"""On-demand preview decoding. Only the GUI thread creates QPixmaps."""
from collections import OrderedDict

from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap


def decode_preview(path, limit):
    with Image.open(path) as source:
        # Reduce JPEG decoding work before allocating full-resolution pixels.
        if limit and source.format == "JPEG":
            source.draft("RGB", (limit, limit))
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        else:
            image = image.convert("RGB")
        if limit:
            sampling = Image.Resampling.BILINEAR if limit <= 900 else Image.Resampling.LANCZOS
            image.thumbnail((limit, limit), sampling)
        data = image.tobytes()
        return QImage(data, image.width, image.height, image.width * 3,
                      QImage.Format.Format_RGB888).copy()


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
        self.generation = 0
        self.busy = False
        self.active = False
        self.groups = ()
        self.current = 0

    def reset(self, groups, limit, index=0):
        self.generation += 1
        self.cache.clear()
        self.groups = groups
        self.limit = limit
        self.current = index
        self.request(index)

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
                pixels = tuple(QPixmap.fromImage(image) for image in images)
                self.cache[index] = (pixels, error)
                if len(self.cache) > self.capacity:
                    victim = next(i for i in self.cache if i not in wanted)
                    del self.cache[victim]
                if index == self.current:
                    self.ready.emit(index, pixels, error)
        self._schedule()
