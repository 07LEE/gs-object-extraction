"""3D view widget: renders the scene on the GPU, turns mouse input into orbit moves and collects mask prompts.

The camera moves as in Isaac Sim: with Alt held, the left button orbits and the right
button zooms; the middle button pans and the right button looks around from where the
camera stands, Alt or not for the middle one; the wheel zooms too, toward the orbit
centre. A plain left drag belongs to the tool: a double-click on the scene makes that point
the orbit centre, and in select mode a left click adds an object point and a right click a
background point; SAM2 turns the points into a mask on the view on screen, and in the
object preview a left drag selects Gaussians in a box. Moving the view drops points that
were not confirmed.
"""

import time
from dataclasses import dataclass
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QToolButton, QWidget
from .orbit import unproject
from .pick import EDGES, project

BACKGROUND = (.13, .13, .14)
MIN_PICK_ALPHA = .5
CLICK_SLOP = 4  # pixels a press may move and still count as a click
ZOOM_DRAG = 8  # pixels of an Alt+right drag that make one step of the wheel
PICK_RADIUS = 12  # pixels around a click in the object preview that are selected with it
HIGHLIGHT_RGBA = (255, 40, 40, 255)
CLOUD_RGBA = (40, 130, 255, 255)  # the kept Gaussians' centres, one pixel each
CLOUD_LIMIT = 300_000  # more points than this are thinned, so a frame stays quick
MAP_RGBA = (110, 175, 255, 150)  # the whole scene's Gaussians, fainter than the kept ones so the render still reads through
MAP_LIMIT = 60_000  # ... and fewer of them, for the same reason
BOX_COLOR = QColor(255, 190, 0)
OVERLAY_MARGIN = 10  # pixels between the corner of the view and the controls drawn over it
OVERLAY_STYLE = ("QToolButton, QLabel { background: rgba(0, 0, 0, 120); color: white; border-radius: 4px; padding: 4px; }"
                 "QToolButton:checked { background: rgba(230, 150, 0, 210); }"
                 "QToolButton:disabled { background: rgba(0, 0, 0, 50); }")
BUSY_RETRY_MS = 16  # wait this long before asking again for a renderer a background job is using
MASK_RGBA = (255, 140, 0, 110)
OUTLINE_RGBA = (255, 255, 255, 230)
OUTLINE = 2  # pixels
PARTIAL = 2.  # a candidate this much larger than the mask means the click probably caught a part
POINT_COLORS = {1: QColor(60, 220, 90), 0: QColor(235, 60, 60)}
FLY_KEYS = {  # (ahead, aside, rise): W A S D walk, Q E go down and up, as in Isaac Sim; the arrow keys and Page Up / Down do the same
    Qt.Key_W: (1, 0, 0), Qt.Key_S: (-1, 0, 0), Qt.Key_D: (0, 1, 0), Qt.Key_A: (0, -1, 0), Qt.Key_E: (0, 0, 1), Qt.Key_Q: (0, 0, -1),
    Qt.Key_Up: (1, 0, 0), Qt.Key_Down: (-1, 0, 0), Qt.Key_Right: (0, 1, 0), Qt.Key_Left: (0, -1, 0),
    Qt.Key_PageUp: (0, 0, 1), Qt.Key_PageDown: (0, 0, -1)}
FLY_SPEED = .8  # distances to the orbit centre covered in a second
FLY_FAST = 3.  # ... with Shift held
FLY_TICK_MS = 16
SETTLE_MS = 250  # the camera has to rest this long before the marks are worked out again on the new frame
OCCLUDED = .12  # a mark is hidden when what is drawn there lies this much nearer than the mark, in relative depth


@dataclass
class Anchor:
    """One click, held where it hit the surface, so it survives the camera moving.

    ``world`` is None where the click hit nothing solid: such a mark exists only on the frame it was made on.
    ``pixel`` is where it is on the frame on screen, or None while something hides it.
    """

    world: object
    label: int
    pixel: object


def _mask_image(mask):
    """The mask as a translucent fill with a solid outline, which shows on an object of any colour."""
    inner = mask.copy()
    for _ in range(OUTLINE):  # peel one pixel per pass, so what is left of the mask is its outline
        peeled = inner.copy()
        peeled[1:] &= inner[:-1]
        peeled[:-1] &= inner[1:]
        peeled[:, 1:] &= inner[:, :-1]
        peeled[:, :-1] &= inner[:, 1:]
        peeled[0] = peeled[-1] = False
        peeled[:, 0] = peeled[:, -1] = False
        inner = peeled
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = MASK_RGBA
    rgba[mask & ~inner] = OUTLINE_RGBA
    return QImage(rgba.data, mask.shape[1], mask.shape[0], 4 * mask.shape[1], QImage.Format_RGBA8888).copy()


def _view_to_frame(saved, frame):
    """3 x 3 matrix taking a pixel of the camera ``saved`` to the pixel of ``frame`` that looks along the same ray.

    A saved view is shown from where it was taken, so the two cameras share an eye and
    differ only by a rotation (another up axis rolls the frame) and by their intrinsics
    (a window of another shape or size). That is a homography, exact at any depth.
    """
    def intrinsics(camera):
        return np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1.]])

    rotation = frame.world_to_camera[:3, :3] @ saved.world_to_camera[:3, :3].T
    return intrinsics(frame) @ rotation @ np.linalg.inv(intrinsics(saved))


def _stretch(saved, frame):
    """What drawing an image of ``saved``'s size over ``frame``'s whole area does to a pixel, as ``_view_to_frame`` does."""
    sx, sy = frame.width / saved.width, frame.height / saved.height
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])


def _warp_mask(mask, matrix, shape, strip=64):
    """``mask`` seen through ``matrix`` (saved pixel to frame pixel) on a frame of ``shape``; what falls outside the mask's image is empty.

    The frame is worked a strip of rows at a time, so the temporaries stay small on a large window.
    """
    height, width = shape
    (a, b, c), (d, e, f), (g, h, i) = np.linalg.inv(matrix)  # a frame pixel (x, y) came from ((a x + b y + c) / w, (d x + e y + f) / w), w = g x + h y + i
    xs = np.arange(width, dtype=float)
    warped = np.zeros((height, width), bool)
    for top in range(0, height, strip):
        ys = np.arange(top, min(top + strip, height), dtype=float)[:, None]
        w = g * xs + h * ys + i
        with np.errstate(divide="ignore", invalid="ignore"):
            sx, sy = np.rint((a * xs + b * ys + c) / w), np.rint((d * xs + e * ys + f) / w)
        inside = (w > 0) & (sx >= 0) & (sx < mask.shape[1]) & (sy >= 0) & (sy < mask.shape[0])
        rows = warped[top:top + len(ys)]
        rows[inside] = mask[sy[inside].astype(int), sx[inside].astype(int)]
    return warped


def _icon(draw, size=22):
    """An icon drawn in white (or as ``draw`` chooses) rather than loaded, so there is no file to ship."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor(255, 255, 255), 1.6))
    draw(painter, size)
    painter.end()
    return QIcon(pixmap)


def _draw_cube(painter, size):
    a, b, c = size * .12, size * .38, size * .88  # the back square is up and to the right of the front one
    front = [QPointF(a, b), QPointF(c - (b - a), b), QPointF(c - (b - a), c), QPointF(a, c)]
    back = [QPointF(p.x() + (b - a), p.y() - (b - a)) for p in front]
    for square in (front, back):
        painter.drawPolygon(square)
    for near, far in zip(front, back):
        painter.drawLine(near, far)


def _draw_object_only(painter, size):
    """A dashed frame for the scene with the object solid inside it."""
    painter.setPen(QPen(QColor(255, 255, 255, 170), 1.3, Qt.DashLine))
    painter.drawRoundedRect(QRectF(size * .08, size * .08, size * .84, size * .84), 3, 3)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(255, 255, 255))
    painter.drawRoundedRect(QRectF(size * .32, size * .32, size * .36, size * .36), 2, 2)


def _draw_points(painter, size):
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(90, 160, 255))
    for x, y in ((.25, .3), (.6, .2), (.8, .55), (.4, .6), (.2, .8), (.65, .82)):
        painter.drawEllipse(QPointF(size * x, size * y), size * .09, size * .09)


def _draw_background(painter, size, black):
    painter.setPen(QPen(QColor(255, 255, 255) if black else QColor(70, 70, 70), 1.6))
    painter.setBrush(QColor(0, 0, 0) if black else QColor(255, 255, 255))
    painter.drawEllipse(QRectF(size * .18, size * .18, size * .64, size * .64))


class Viewport(QWidget):
    rendered = Signal(float)  # milliseconds spent on the last frame
    render_failed = Signal(str)
    prompts_changed = Signal()
    failed = Signal(str)
    model_needed = Signal()  # a click before SAM2 is built: it is loaded in the background, not under this click
    add_requested = Signal()  # Space over the view: the mask on screen is the one to keep
    select_requested = Signal(float, float, float, float, int)  # a box in the frame's own pixels; 0 replaces, 1 adds to, 2 takes from the selection

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.StrongFocus)
        self.renderer = None
        self.active = None  # None for the scene, boolean selection for object preview
        self.background = BACKGROUND
        self.suspended = False
        self.orbit = None
        self.segmenter = None
        self.selecting = False
        self.highlight = None  # world points of the Gaussians selected in the object preview, drawn as red dots
        self._highlight_image = None  # (frame, image) of those dots on the frame on screen
        self.cloud = None  # world points: the centres of the kept Gaussians, drawn as blue dots
        self.map_cloud = None  # ... and of the scene's Gaussians, thinned, over the scene
        self.show_cloud = False  # off until asked for: dots over the render make the scene hard to read
        self._cloud_image = None
        self._map_image = None
        self.box = None  # corners of the box round the object shown on its own
        self.show_box = True
        # Drawn over the view, top right: the object on its own or the scene, the background it stands on, the box round it and its size
        self.cloud_button = self._overlay_button(_icon(_draw_points), "Show the Gaussians as blue points: over the scene a thinned sample of "
                                                 "all of them, and the ones kept by extraction, darker, over both")
        self.cloud_button.toggled.connect(self.set_cloud_visible)
        self.object_button = self._overlay_button(_icon(_draw_object_only), "Show the object on its own. Off: the whole scene")
        self.background_button = self._overlay_button(_icon(lambda p, s: _draw_background(p, s, False)), "")
        self.background_button.toggled.connect(self._show_background)
        self._show_background(False)
        self.box_button = self._overlay_button(_icon(_draw_cube), "Bounding box round the Gaussians that are left, so stray ones "
                                               "show as extra room. Its size is in the scene's own units")
        self.box_button.setChecked(True)
        self.box_button.toggled.connect(self.set_box_visible)
        self.box_label = QLabel(self)
        self.box_label.setStyleSheet(OVERLAY_STYLE)
        self.box_label.hide()
        self._box = None  # (start, current) of the selection box being dragged, in widget pixels
        self.image = None
        self.render_error = None  # message of the last failed render, shown instead of a stale frame
        self.pixels = None  # uint8 RGB of the frame on screen
        self.camera = None  # camera of the frame on screen
        self.frame = 0  # increments with every rendered frame; keys the SAM2 embedding
        self.points, self.labels = [], []  # the marks on the frame on screen, as pixels: those of the anchors that can be seen
        self._anchors = []  # every mark, held on the surface it hit
        self.kept = False  # the marks and mask on screen were just added as a view: they stay to be seen, and the next click starts afresh
        self._keep_prompts = False  # the camera moved: the anchors go onto the next frame instead of being dropped
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(SETTLE_MS)
        self._settle_timer.timeout.connect(self._settle)
        self.mask = self.score = self._overlay = None
        self.bigger = self.bigger_score = None  # a larger mask SAM2 offered for the same click
        self.reviewing = None  # (MaskedView, its overlay) while a saved view's mask is shown; moving the view ends it
        self.editing = None  # the marked view whose points and mask are being corrected; the prompts on screen are its own plus the new ones
        self._press = None
        self._dragging = False
        self._flying = False  # the right button is down: the keys walk the camera
        self._fly_keys = set()
        self._fly_fast = False
        self._fly_clock = None
        self._fly_timer = QTimer(self)
        self._fly_timer.setInterval(FLY_TICK_MS)
        self._fly_timer.timeout.connect(self._fly_tick)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self.render_now)

    def _overlay_button(self, icon, tip):
        button = QToolButton(self)
        button.setIcon(icon)
        button.setCheckable(True)
        button.setToolTip(tip)
        button.setStyleSheet(OVERLAY_STYLE)
        button.hide()
        return button

    def _show_background(self, black):
        self.background_button.setIcon(_icon(lambda p, s: _draw_background(p, s, black)))
        self.background_button.setToolTip("Background of the object on its own: " + ("black" if black else "white") +
                                          " (click for " + ("white" if black else "black") + ")")

    def _sync_overlay(self):
        """The three controls stay where they are once a scene is open; the ones that mean nothing for what is on screen are greyed out."""
        opened = self.renderer is not None
        for button in (self.cloud_button, self.object_button, self.background_button, self.box_button):
            button.setVisible(opened)
        self.cloud_button.setEnabled(self.cloud is not None or self.map_cloud is not None)
        self.background_button.setEnabled(self.active is not None)
        self.box_button.setEnabled(self.box is not None)
        self.box_label.setVisible(self.box is not None and self.show_box)
        self._place_overlay()

    def set_scene(self, renderer, orbit):
        self.renderer, self.orbit = renderer, orbit
        self.active, self.background = None, BACKGROUND
        self._sync_overlay()
        self.view_changed()

    def clear(self):
        self._timer.stop()
        self.renderer = self.orbit = self.image = self.pixels = self.camera = self.render_error = None
        self.active, self.background = None, BACKGROUND
        self.selecting, self.highlight, self._highlight_image, self._box, self.box = False, None, None, None, None
        self.cloud, self._cloud_image, self.map_cloud, self._map_image = None, None, None, None
        self._sync_overlay()
        self.clear_prompts()

    def set_preview(self, active=None, background=BACKGROUND, renderer=None):
        """Render and pick only the selection while keeping the current camera.

        ``renderer`` swaps in another renderer, which is how the object is shown
        on its own: it is drawn from Gaussians of its own, not from the scene.
        """
        if renderer is not None:
            self.renderer = renderer
        if active is not None:
            active = np.asarray(active)
            if self.renderer is None or active.shape != (self.renderer.n,) or active.dtype != np.bool_:
                raise ValueError("preview selection must be a boolean array of shape N")
        if (active is not None) != (self.active is not None):  # the scene and the object are marked and selected differently
            self.set_selecting(False)
            self.set_highlight(None)
        self.active, self.background = active, background
        self._sync_overlay()
        self.view_changed()

    def set_suspended(self, on):
        """A background job is running: the view can still be moved, but not marked.

        The job and this widget share one renderer, which hands out exclusive use per
        call, so the view keeps drawing between the job's own renders. What stops is
        marking: the job reads the views marked so far and appends to them.
        """
        self.suspended = bool(on)
        self._press, self._dragging = None, False
        self.clear_prompts()
        self.request()

    def request(self, delay=0):
        """Render on the next event-loop turn; repeated requests collapse into one frame."""
        self._timer.start(delay)

    def view_changed(self, keep_prompts=False):
        """The camera or the widget size changed: the frame is drawn again.

        Marks on the old frame no longer sit where they did, so they are dropped, unless the camera
        merely moved (``keep_prompts``) and they were held on the surface: they are then put back on
        the new frame, and the mask is worked out again once the camera has come to rest.
        The mask of a saved view belongs to the frame it was made on and to no other, so it goes.
        """
        self.pixels = self.camera = self.reviewing = None
        self._keep_prompts = keep_prompts and any(a.world is not None for a in self._anchors)
        if self._keep_prompts:
            self.editing = None  # what is marked now belongs to a camera of its own, not to the view that was being corrected
            self.mask = self.score = self._overlay = None
            self.bigger = self.bigger_score = None
            self.update()
            self.prompts_changed.emit()
        else:
            self.clear_prompts()
        self.request()

    def _depth_under(self):
        """Depth and alpha of what is drawn on the frame on screen, or None while nothing can say."""
        renderer = self.renderer
        if renderer is None or self.camera is None or not hasattr(renderer, "depth_image"):
            return None
        with renderer.held(blocking=False) as free:
            if not free:
                return None
            return renderer.depth_image(self.camera, active=self.active)

    def _anchor(self, pixel, label, depth):
        """A mark on ``pixel`` of the frame on screen, held on the surface under it when there is one."""
        world = None
        if depth is not None:
            surface, alpha = depth
            x, y = pixel
            if alpha[y, x] >= MIN_PICK_ALPHA:
                world = unproject(self.camera, x, y, float(surface[y, x]))
        return Anchor(world, int(label), pixel)

    def _sync_prompts(self):
        seen = [a for a in self._anchors if a.pixel is not None]
        self.points, self.labels = [a.pixel for a in seen], [a.label for a in seen]

    def _reproject(self):
        """Put the anchors on the frame just drawn; the ones that were on no surface are let go."""
        camera = self.camera
        kept = []
        for anchor in self._anchors:
            if anchor.world is None:
                continue
            x, y, depth = project(camera, np.asarray(anchor.world)[None])
            px, py = int(round(float(x[0]))), int(round(float(y[0])))
            inside = depth[0] > camera.near and 0 <= px < camera.width and 0 <= py < camera.height
            anchor.pixel = (px, py) if inside else None
            kept.append(anchor)
        self._anchors = kept
        self._sync_prompts()
        self._settle_timer.start()
        self.update()
        self.prompts_changed.emit()

    def _settle(self):
        """The camera has rested: hide the marks that something now stands in front of, and mask again from the rest."""
        if not self._anchors or self.camera is None or self.pixels is None or self.active is not None or self.segmenter is None:
            return
        depth = self._depth_under()
        if depth is not None:
            surface, alpha = depth
            for anchor in self._anchors:
                if anchor.pixel is None:
                    continue
                x, y = anchor.pixel
                own = float(project(self.camera, np.asarray(anchor.world)[None])[2][0])
                # Drawn depth is an alpha-weighted mean over translucent layers, so it wanders a little either way;
                # only a surface clearly nearer than the mark stands in front of it. Further off is just that wander.
                if alpha[y, x] >= MIN_PICK_ALPHA and own - float(surface[y, x]) > OCCLUDED * own:
                    anchor.pixel = None
        self._sync_prompts()
        if self.kept:
            self.update()
            self.prompts_changed.emit()
        elif 1 in self.labels:
            self._segment()
        else:
            self.mask = self.score = self._overlay = None
            self.bigger = self.bigger_score = None
            self.update()
            self.prompts_changed.emit()

    def show_view(self, view):
        """Stand where a marked view was taken and draw its mask and points over the frame.

        The frame is the viewer's own: its up axis and the window's shape, not the saved
        camera's. The mask and points are carried onto it along the rays they were made on.
        Moving the camera afterwards, or resizing the widget, puts the frame back to a plain one.
        """
        if self.orbit is None or self.renderer is None:
            return False
        camera = view.camera
        forward = camera.world_to_camera[2, :3]
        self.orbit.fov_y = float(np.rad2deg(2 * np.arctan(camera.height / 2 / camera.fy)))
        self.orbit.look_from(camera.eye, camera.eye + forward * self.orbit.distance)
        self.view_changed()
        coming = self.orbit.camera(*self._frame_size())  # the frame the next render draws
        matrix = _view_to_frame(camera, coming)
        if np.allclose(matrix, _stretch(camera, coming), atol=1e-6):  # the window's shape and up axis are the saved ones
            mask = view.mask
        else:
            mask = _warp_mask(view.mask, matrix, (coming.height, coming.width))
        self.reviewing = (view, _mask_image(mask))
        return True

    def _frame_size(self):
        ratio = self.devicePixelRatioF()
        return max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)

    def _review_marks(self, view):
        """The marks of a saved view as pixels of the frame on screen, with their labels; the ones that fall off the frame are left out."""
        points = np.array(view.points, dtype=float).reshape(-1, 2)
        moved = _view_to_frame(view.camera, self.camera) @ np.vstack([points.T, np.ones(len(points))])
        with np.errstate(divide="ignore", invalid="ignore"):
            x, y = moved[0] / moved[2], moved[1] / moved[2]
        on = (moved[2] > 0) & (x > -.5) & (x < self.camera.width - .5) & (y > -.5) & (y < self.camera.height - .5)
        return [(float(a), float(b)) for a, b in zip(x[on], y[on])], [mark for mark, kept in zip(view.labels, on) if kept]

    def render_now(self):
        if self.renderer is None or self.orbit is None:
            return
        width, height = self._frame_size()
        start = time.perf_counter()
        camera = self.orbit.camera(width, height)
        try:
            with self.renderer.held(blocking=False) as free:
                if not free:  # a job has the renderer; keep the frame on screen and ask again
                    self.request(BUSY_RETRY_MS)
                    return
                pixels = self.renderer.render_image(camera, active=self.active, background=self.background)
        except Exception as exc:  # e.g. CUDA out of memory: show why instead of a stale frame
            self.image = self.pixels = self.camera = None
            self.render_error = str(exc)
            self.clear_prompts()
            self.render_failed.emit(self.render_error)
            return
        self.camera, self.pixels, self.render_error = camera, pixels, None
        self.image = QImage(self.pixels.data, width, height, 3 * width, QImage.Format_RGB888).copy()
        self.frame += 1
        if self._keep_prompts:
            self._reproject()
        else:
            self.clear_prompts()
        self._keep_prompts = False
        self.rendered.emit((time.perf_counter() - start) * 1000)
        self.update()

    def pick(self, x, y):
        """World point under widget position (x, y), or None where nothing solid is drawn."""
        if self.renderer is None or self.camera is None:
            return None
        with self.renderer.held(blocking=False) as free:
            if not free:  # a job has the renderer; a double-click is not worth waiting for
                return None
            depth, alpha = self.renderer.depth_image(self.camera, active=self.active)
        px, py = self._to_pixels(x, y)
        if alpha[py, px] < MIN_PICK_ALPHA:
            return None
        return unproject(self.camera, px, py, float(depth[py, px]))

    def _to_pixels(self, x, y):
        scale = self.camera.width / max(self.width(), 1)
        return min(max(int(x * scale), 0), self.camera.width - 1), min(max(int(y * scale), 0), self.camera.height - 1)

    # Prompts

    def add_point(self, x, y, label):
        """Add a prompt at widget position (x, y) and update the mask.

        Over a marked view that is on screen the point goes on top of that view's own: the
        mask is worked out again from all of them, and the view is what gets corrected.
        Each point is held on the surface it hit, so it stays there as the camera moves.
        """
        if self.suspended or self.active is not None or self.pixels is None or self.camera is None or self.segmenter is None:
            return
        if not getattr(self.segmenter, "loaded", True):  # building it here would freeze the window for the whole download
            self.model_needed.emit()
            return
        before = (self.reviewing, self.editing, list(self._anchors), self.kept)
        depth = self._depth_under()
        if self.kept:  # what was on screen is already a view of its own; this click is the first of another, not a correction of it
            self._anchors, self.editing, self.kept = [], None, False
        elif self.reviewing is not None:
            self.editing = self.reviewing[0]
            points, labels = self._review_marks(self.editing)  # the frame on screen is not necessarily the saved camera's
            self._anchors = [self._anchor((int(round(x)), int(round(y))), mark, depth) for (x, y), mark in zip(points, labels)]
        self.reviewing = None
        self._anchors.append(self._anchor(self._to_pixels(x, y), label, depth))
        self._sync_prompts()
        if not self._segment():
            self.reviewing, self.editing, self._anchors, self.kept = before  # back to what was on screen, untouched
            self._sync_prompts()
            self.update()
            self.prompts_changed.emit()

    def undo_point(self):
        if not self._anchors or self.kept:
            return
        last = self._anchors.pop()
        self._sync_prompts()
        if not self.points:
            self.clear_prompts()
        elif not self._segment():
            self._anchors.append(last)  # keep the prompts that match the mask on screen
            self._sync_prompts()
            self.update()
            self.prompts_changed.emit()

    def keep_marks(self, view):
        """``view`` has just been added: its mask stays on screen, and its marks with it, following the camera. The next click starts a new mark."""
        self.kept = True
        self.mask = self.score = self._overlay = None  # what was live is now the saved view's, shown as it was made
        self.bigger = self.bigger_score = None
        self.reviewing = (view, _mask_image(view.mask))
        self.update()
        self.prompts_changed.emit()

    def clear_prompts(self):
        if self.kept:
            self.reviewing = None  # the saved view that was left on screen goes with the marks
        self.points, self.labels, self.editing, self._anchors, self.kept = [], [], None, [], False
        self.mask = self.score = self._overlay = None
        self.bigger = self.bigger_score = None
        self.update()
        self.prompts_changed.emit()

    def take_bigger(self):
        """Swap in the larger mask SAM2 offered for the same click."""
        if self.bigger is None:
            return False
        self.mask, self.score = self.bigger, self.bigger_score
        self.bigger = self.bigger_score = None
        self._show_mask()
        self.prompts_changed.emit()
        return True

    def _show_mask(self):
        self._overlay = _mask_image(self.mask)
        self.update()

    def _segment(self):
        """Mask for the current points; False when SAM2 fails, leaving points and mask for the caller to restore.

        A lone click on a plant or a box often comes back with one leaf or one face.
        SAM2 offers other candidates for the same click, and a much larger one is the
        sign of that, so it is kept aside for the user to take in one go.
        """
        if 1 not in self.labels:  # background points alone do not describe an object
            self.mask = self.score = self._overlay = None
            self.bigger = self.bigger_score = None
            self.update()
            self.prompts_changed.emit()
            return True
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            masks, scores = self.segmenter.candidates(self.pixels, self.frame, self.points, self.labels)
        except Exception as exc:
            error = str(exc)
        else:
            error = None
        finally:
            QApplication.restoreOverrideCursor()  # before any dialog, so it does not show a wait cursor
        if error is not None:
            self.failed.emit(error)
            return False
        best = int(np.argmax(scores))
        self.mask, self.score = masks[best], float(scores[best])
        areas = np.array([mask.sum() for mask in masks], dtype=float)
        widest = int(np.argmax(areas))
        self.bigger = self.bigger_score = None
        if areas[widest] > PARTIAL * max(areas[best], 1):
            self.bigger, self.bigger_score = masks[widest], float(scores[widest])
        self._show_mask()
        self.prompts_changed.emit()
        return True

    def set_selecting(self, on):
        """Click the scene to mark the object, or box-select Gaussians of the object shown on its own."""
        self.selecting = bool(on) and not self.suspended
        self._box = None
        self.setCursor(Qt.CrossCursor if self.selecting else Qt.ArrowCursor)
        self.update()

    def set_box(self, corners, size=None):
        """The box round the extracted object, drawn over the scene or the object alone as twelve lines, and its size; ``None`` for no box."""
        self.box = None if corners is None else np.asarray(corners, dtype=float)
        self.box_label.setText("" if size is None else " × ".join(f"{v:.2f}" for v in size))
        self._sync_overlay()
        self.update()

    def set_map_cloud(self, points):
        """A thinned sample of every Gaussian of the scene, drawn faintly over the scene itself; ``None`` for none."""
        if points is not None and len(points) > MAP_LIMIT:
            points = points[::-(-len(points) // MAP_LIMIT)]
        self.map_cloud = None if points is None or not len(points) else np.asarray(points, dtype=float)
        self._map_image = None
        self._sync_overlay()
        self.update()

    def set_cloud(self, points):
        """The centres of the kept Gaussians, drawn as blue dots over the scene or the object alone; ``None`` for none."""
        if points is not None and len(points) > CLOUD_LIMIT:
            points = points[::-(-len(points) // CLOUD_LIMIT)]
        self.cloud = None if points is None or not len(points) else np.asarray(points, dtype=float)
        self._cloud_image = None
        self._sync_overlay()
        self.update()

    def set_cloud_visible(self, on):
        self.show_cloud = bool(on)
        self.update()

    def set_box_visible(self, on):
        self.show_box = bool(on)
        self.box_label.setVisible(self.box is not None and self.show_box)
        self.update()

    def _place_overlay(self):
        """Top right corner, from the right: the box, the background, the object or scene, the points, and the box's size."""
        x = self.width() - OVERLAY_MARGIN
        top = OVERLAY_MARGIN
        for button in (self.box_button, self.background_button, self.object_button, self.cloud_button):
            button.adjustSize()
            if button.isVisibleTo(self):
                x -= button.width()
                button.move(x, top)
                x -= 6
        self.box_label.adjustSize()
        self.box_label.move(x - self.box_label.width(), top + (self.box_button.height() - self.box_label.height()) // 2)

    def set_highlight(self, points):
        """Draw the selected Gaussians as red dots; ``None`` for no selection."""
        self.highlight = None if points is None or not len(points) else np.asarray(points, dtype=float)
        self._highlight_image = None
        self.update()

    def _dots(self, points, colour, radius):
        """The frame's pixels with a dot of ``radius`` at each point that lands on it; a cache is the caller's."""
        camera = self.camera
        x, y, depth = project(camera, points)
        near = depth > camera.near
        x, y = np.round(x[near]).astype(int), np.round(y[near]).astype(int)
        rgba = np.zeros((camera.height, camera.width, 4), np.uint8)
        keep = (x >= radius) & (x < camera.width - radius) & (y >= radius) & (y < camera.height - radius)
        x, y = x[keep], y[keep]
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                rgba[y + dy, x + dx] = colour
        return QImage(rgba.data, camera.width, camera.height, 4 * camera.width, QImage.Format_RGBA8888).copy()

    def _highlight_dots(self):
        if self._highlight_image is None or self._highlight_image[0] != self.frame:
            self._highlight_image = (self.frame, self._dots(self.highlight, HIGHLIGHT_RGBA, 1))
        return self._highlight_image[1]

    def _map_dots(self):
        if self._map_image is None or self._map_image[0] != self.frame:
            self._map_image = (self.frame, self._dots(self.map_cloud, MAP_RGBA, 0))
        return self._map_image[1]

    def _cloud_dots(self):
        if self._cloud_image is None or self._cloud_image[0] != self.frame:
            self._cloud_image = (self.frame, self._dots(self.cloud, CLOUD_RGBA, 0))
        return self._cloud_image[1]

    # Qt events

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor.fromRgbF(*self.background))
        if self.image is None:
            painter.setPen(QColor(170, 170, 170))
            message = f"Render failed: {self.render_error}" if self.render_error else "Open a Gaussian PLY file (Ctrl+O)"
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, message)
            return
        painter.drawImage(self.rect(), self.image)
        if self.map_cloud is not None and self.show_cloud and self.camera is not None and self.active is None:
            painter.drawImage(self.rect(), self._map_dots())
        if self.cloud is not None and self.show_cloud and self.camera is not None:
            painter.drawImage(self.rect(), self._cloud_dots())
        if self.box is not None and self.show_box and self.camera is not None:
            x, y, depth = project(self.camera, self.box)
            scale = self.width() / self.camera.width
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(QPen(BOX_COLOR, 1.5))
            for i, j in EDGES:
                if depth[i] > self.camera.near and depth[j] > self.camera.near:  # a corner behind the camera has no place on screen
                    painter.drawLine(QPointF(x[i] * scale, y[i] * scale), QPointF(x[j] * scale, y[j] * scale))
        if self.highlight is not None and self.camera is not None:
            painter.drawImage(self.rect(), self._highlight_dots())
        if self._overlay is not None:
            painter.drawImage(self.rect(), self._overlay)
        if self.reviewing is not None and self.camera is not None:  # the saved mask is laid for the frame being drawn, not for the old one
            view, overlay = self.reviewing
            painter.drawImage(self.rect(), overlay)
            if not self.points:  # a view just added has its marks held as anchors, drawn below
                points, labels = self._review_marks(view)
                self._draw_points(painter, points, labels, self.camera.width)
        if self.points and self.camera is not None:  # while the camera moves the marks wait for the frame they belong on
            self._draw_points(painter, self.points, self.labels, self.camera.width)
        if self._box is not None:
            start, end = self._box
            painter.setPen(QPen(QColor(255, 255, 255), 1, Qt.DashLine))
            painter.setBrush(QColor(235, 60, 60, 60))
            painter.drawRect(QRectF(start, end).normalized())

    def _draw_points(self, painter, points, labels, width):
        scale = self.width() / width
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(255, 255, 255), 1.5))
        for (px, py), label in zip(points, labels):
            painter.setBrush(POINT_COLORS[label])
            painter.drawEllipse(QPointF((px + .5) * scale, (py + .5) * scale), 5, 5)

    def resizeEvent(self, event):
        self._place_overlay()
        self.view_changed(keep_prompts=True)

    def event(self, event):
        # S selects and X deletes, as window shortcuts; with the right button down the keys are for walking, and the view takes them.
        if event.type() == QEvent.ShortcutOverride and self._flying and event.key() in FLY_KEYS:
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        """Space adds the view whose mask is on screen, right where the clicks were made.

        This is the view's own key rather than a window shortcut on purpose: as a shortcut it would
        also reach a panel button that still has the focus from an earlier click.
        With the right button down, W A S D Q E (or the arrows, Page Up and Down) walk the camera.
        """
        if self._flying and event.key() in FLY_KEYS:
            if not event.isAutoRepeat():
                self._fly_keys.add(event.key())
                self._fly_fast = bool(event.modifiers() & Qt.ShiftModifier)
                if not self._fly_timer.isActive():
                    self._fly_clock = time.perf_counter()
                    self._fly_timer.start()
            return
        if event.key() == Qt.Key_Space and not event.modifiers() and not event.isAutoRepeat():
            self.add_requested.emit()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() in FLY_KEYS and not event.isAutoRepeat():
            self._fly_keys.discard(event.key())
            if not self._fly_keys:
                self._fly_timer.stop()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._stop_flying()  # a key let go while another window had the focus would never be seen to be
        super().focusOutEvent(event)

    def _stop_flying(self):
        self._flying = False
        self._fly_keys.clear()
        self._fly_timer.stop()

    def _fly_tick(self, seconds=None):
        """Walk the camera for ``seconds`` (the time since the last tick) in the directions of the keys held."""
        now = time.perf_counter()
        if seconds is None:
            seconds = min(now - (self._fly_clock or now), .1)  # a stall does not become a leap
        self._fly_clock = now
        if self.orbit is None or not self._fly_keys:
            return
        ahead, aside, rise = (sum(FLY_KEYS[k][i] for k in self._fly_keys) for i in range(3))
        if not (ahead or aside or rise):
            return
        step = seconds * FLY_SPEED * self.orbit.distance * (FLY_FAST if self._fly_fast else 1.)
        self.orbit.walk(ahead * step, aside * step, rise * step)
        self._dragging = True  # the button was held to fly: letting go of it is not a click
        self.view_changed(keep_prompts=True)

    def mousePressEvent(self, event):
        self._press = (event.button(), event.position(), event.position(), bool(event.modifiers() & Qt.AltModifier))
        self._dragging = False
        if event.button() == Qt.RightButton and not event.modifiers() & Qt.AltModifier and self.orbit is not None:
            self._flying = True  # the keys walk the camera for as long as the button is held
            self.setFocus()

    def mouseMoveEvent(self, event):
        if self._press is None or self.orbit is None:
            return
        button, start, last, alt = self._press
        if not self._dragging and (event.position() - start).manhattanLength() <= CLICK_SLOP:
            return
        self._dragging = True
        delta = event.position() - last
        self._press = (button, start, event.position(), alt)
        if button == Qt.LeftButton and alt:
            self.orbit.rotate(delta.x(), delta.y())
        elif button == Qt.RightButton and alt:
            self.orbit.zoom(-delta.y() / ZOOM_DRAG)  # up is closer
        elif button == Qt.RightButton:
            self.orbit.look(delta.x(), delta.y())
        elif button == Qt.MiddleButton:
            self.orbit.pan(delta.x(), delta.y(), self.height())
        elif button == Qt.LeftButton and self.selecting and self.active is not None:
            self._box = (start, event.position())
            self.update()
            return
        else:
            return
        self.view_changed(keep_prompts=True)

    def mouseReleaseEvent(self, event):
        press, self._press = self._press, None
        if press is not None and press[0] == Qt.RightButton:
            self._stop_flying()
        if press is None or press[3] or press[0] == Qt.MiddleButton:  # Alt or the middle button: the camera's, never a click
            return
        if press[0] == Qt.LeftButton and self.selecting and self.active is not None and self.camera is not None:
            self._pick(press[1], event.position(), self._dragging, event.modifiers())
            return
        if self._dragging or not self.selecting:  # a right drag looked around; only a right click marks the background
            return
        if press[0] in (Qt.LeftButton, Qt.RightButton):
            self.add_point(event.position().x(), event.position().y(), 1 if press[0] == Qt.LeftButton else 0)

    def _pick(self, start, end, dragged, modifiers):
        """A drag selects inside its box, a click selects around the point; Shift adds, Ctrl takes away."""
        self._box = None
        self.update()
        if not dragged:
            start = QPointF(end.x() - PICK_RADIUS, end.y() - PICK_RADIUS)
            end = QPointF(end.x() + PICK_RADIUS, end.y() + PICK_RADIUS)
        mode = 1 if modifiers & Qt.ShiftModifier else 2 if modifiers & Qt.ControlModifier else 0
        scale = self.camera.width / max(self.width(), 1)
        self.select_requested.emit(start.x() * scale, start.y() * scale, end.x() * scale, end.y() * scale, mode)

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.LeftButton or self.orbit is None or self.selecting:
            return
        point = self.pick(event.position().x(), event.position().y())
        if point is not None:
            self.orbit.look_from(self.orbit.eye, point)
            self.view_changed(keep_prompts=True)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120
        if self.orbit is not None and steps:  # sideways scrolling does not zoom, so the points stay
            self.orbit.zoom(steps)
            self.view_changed(keep_prompts=True)
