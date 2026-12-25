"""Background loading, so the window keeps painting while a scene or SAM2 comes up."""

from PySide6.QtCore import QThread, Signal
from threading import Event
from ..ply import load_ply
from .orbit import Orbit, estimate_up, frame_scene


class SceneLoadJob(QThread):
    """Read a Gaussian PLY, put it on the GPU, estimate the up axis and frame the scene.

    Everything the first frame needs happens here, so the window keeps answering
    while a scene of several million Gaussians comes up.
    """

    progress = Signal(str)  # the stage now running
    read = Signal()  # the file is a valid scene; the window frees the old one, then calls release()
    succeeded = Signal(object, object, object, object)  # scene, renderer, estimated up axis, first view
    failed = Signal(str)

    def __init__(self, path, chosen_up=None, parent=None):
        super().__init__(parent)
        self.path = path
        self.chosen_up = chosen_up  # None follows the estimate, as the Auto up axis does
        self._released = Event()

    def release(self):
        self._released.set()

    def run(self):
        from ..renderer import GsplatRenderer
        try:
            self.progress.emit("Reading the PLY")
            scene = load_ply(self.path)
            self.read.emit()  # a file that fails to read never costs the user the scene that is open
            while not self._released.wait(.05):
                if self.isInterruptionRequested():
                    return
            if self.isInterruptionRequested():
                return
            self.progress.emit("Uploading to the GPU")
            renderer = GsplatRenderer(scene)
            if self.isInterruptionRequested():
                return
            self.progress.emit("Framing the scene")
            up = estimate_up(scene.means)
            orbit = frame_scene(renderer, scene.means, up=up if self.chosen_up is None else self.chosen_up)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.succeeded.emit(scene, renderer, up, orbit)


class SegmenterLoadJob(QThread):
    """Build the SAM2 model ahead of the first click, and warm it while we are here.

    A freshly built model spends several times as long on its first embedding as on
    the ones after it, so the warmup belongs on this thread rather than in the first
    click. See ``Segmenter.warm`` for what that came to when it was measured.
    """

    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, segmenter, parent=None):
        super().__init__(parent)
        self.segmenter = segmenter

    def run(self):
        def report(line):
            if self.isInterruptionRequested():  # raising here is what stops a download when the window closes
                raise InterruptedError("cancelled")
            self.progress.emit(line)

        try:
            self.segmenter.progress = report
            self.segmenter.warm()
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.segmenter.progress = None  # this job is deleted once it finishes
