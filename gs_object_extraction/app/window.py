"""Mark an object in several views, extract it, preview it and export a Gaussian PLY."""

from pathlib import Path
import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QListWidget, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QScrollArea, QSizePolicy, QVBoxLayout, QWidget)
from ..extract import OFF_MASK, TRIM, trim_scales
from .autoviews import AutoMarkJob, VIEWS
from .pick import bounding_box, inside_box
from .export import ExportDialog, ExportJob
from .extraction import ExtractionJob
from .refining import RefineJob
from .loading import SceneLoadJob, SegmenterLoadJob
from .orbit import AXES, DEFAULT_UP, Orbit
from .segmenter import DEFAULT_CHECKPOINT, Segmenter
from .settings import load_export_options, load_folder, make_settings, save_export_options, save_folder
from .viewport import BACKGROUND, Viewport
from .widgets import Choice, Collapsible
from .views import MaskedView

ON_STYLE = "QPushButton:checked { background: palette(highlight); color: palette(highlighted-text); }"
TITLE = "3D Gaussian Splatting Object Extraction"
NAVIGATE_HINT = ("Alt + left drag: orbit   Middle drag: pan   Right drag: look   Right drag + WASD QE: fly   "
                 "Alt + right drag or wheel: zoom   Double-click: rotation centre   S: select")
SELECT_HINT = ("Left click: object point   Right click: background point   Backspace: undo   Esc: clear   "
               "Enter or Space: add view   S: navigate")
PREVIEW_HINT = ("Object preview   Alt + left drag: orbit   Middle drag: pan   Right drag: look   Alt + right drag or wheel: zoom   "
                "S: select Gaussians   Ctrl+Shift+S: export")
PICK_HINT = ("Drag: select inside the box   Click: select around the point   Shift: add   Ctrl: take away   "
             "Delete or X: delete the selection   Esc: clear   S: navigate")
DELETE_HISTORY = 20  # deletions that can be undone



class MainWindow(QMainWindow):
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, settings=None):
        super().__init__()
        self.settings = settings or make_settings()
        self.setWindowTitle(TITLE)
        self.resize(1280, 800)
        self.scene = None
        self.scene_renderer = None
        self.object_scene = None  # the trimmed object on screen while previewing it
        self.renderer_factory = None  # tests put a renderer of their own here
        self.source_path = None
        self.auto_up = None
        self.views = []
        self._unreviewed = set()  # ids of the automatic views the user has not yet looked at
        self._auto = set()  # ids of every automatic view still in the list, looked at or not
        self.stages = None
        self.extraction_job = None
        self.refine_job = None
        self.auto_job = None
        self.export_job = None
        self.export_options = load_export_options(self.settings)
        self.load_job = None
        self._shown_file = ("-", "")
        self._kept = None  # the open work, set aside while a new scene goes up
        self.model_job = None
        self._close_pending = False
        self._unsaved = False  # views or a result that no export holds yet
        self._extracted = None  # the object as extraction left it, before anything was deleted by hand
        self._deleted = []  # the object before each deletion, newest last
        self._refine_index = None
        self._refined = None  # {"index", "opacities", "sh"}: the object's Gaussians as refit, keyed by their place in the scene
        self._picked = None  # boolean over the object on screen: the Gaussians selected to delete
        self._frame_result = False  # a fresh extraction is framed when it first goes on screen
        self.viewport = Viewport(self)
        self.viewport.segmenter = Segmenter(checkpoint)
        self.setCentralWidget(self.viewport)
        self.viewport.rendered.connect(lambda ms: self.statusBar().showMessage(f"Render {ms:.0f} ms"))
        self.viewport.render_failed.connect(lambda message: self.statusBar().showMessage(f"Render failed: {message}"))
        self.viewport.prompts_changed.connect(self.update_prompt_state)
        self.viewport.select_requested.connect(self.pick_region)
        self.viewport.add_requested.connect(self.add_view)
        self.viewport.model_needed.connect(self.wait_for_segmenter)
        self.preview_box = Choice(self.viewport.object_button, ("Scene", "Object only"))  # the two on-screen toggles, read like combo boxes
        self.preview_box.currentIndexChanged.connect(self.update_preview)
        self.background_box = Choice(self.viewport.background_button, ("White", "Black"))
        self.background_box.currentIndexChanged.connect(self.update_background)
        self.viewport.failed.connect(lambda message: QMessageBox.warning(self, "Cannot make a mask", message))

        self._make_actions()
        panel = QWidget()
        column = QVBoxLayout(panel)
        self.scene_box = self._scene_box()
        column.addWidget(self.scene_box)
        column.addWidget(self._mark_box())
        column.addWidget(self._clean_box())
        column.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(panel)
        side = QWidget()
        rows = QVBoxLayout(side)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        rows.addWidget(scroll, 1)
        rows.addWidget(self._footer())
        dock = QDockWidget("Scene", self)
        dock.setMinimumWidth(320)
        dock.setWidget(side)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setTitleBarWidget(QWidget())  # the panel's first group already says Scene
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

        self.file_menu = self.menuBar().addMenu("&File")
        self.file_menu.addActions([self.open_action, self.export_action, self.quit_action])
        self.select_menu = self.menuBar().addMenu("&Select")
        self.select_menu.addActions([self.select_action, self.add_view_action, self.undo_action, self.clear_action,
                                     self.review_action])
        self.menuBar().addMenu("&Extract").addAction(self.extract_action)
        self.edit_menu = self.menuBar().addMenu("&Edit")
        self.edit_menu.addActions([self.delete_action, self.undo_delete_action])
        self.hint = QLabel(NAVIGATE_HINT)
        self.statusBar().addPermanentWidget(self.hint)
        self.statusBar().showMessage("Open a Gaussian PLY file")
        self.update_prompt_state()
        self.update_extraction_state()

    def _extracting(self):
        """Extracting or refining: the object is being worked on, so it must not change under the job."""
        return self.extraction_job is not None or self.refine_job is not None

    def _confirm(self, question):
        return QMessageBox.question(self, TITLE, question, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def _keep_hand_work(self):
        """True when something deleted or refined by hand is about to go and the user wants to keep it."""
        by_hand = self.stages is not None and (self._refined is not None or not np.array_equal(self.stages["cleaned"], self._extracted))
        return by_hand and not self._confirm("This discards what you deleted and refined by hand. Continue?")

    def _working(self):
        return self._extracting() or self.auto_job is not None

    def _action(self, text, shortcut, slot, checkable=False):
        action = QAction(text, self)
        shortcuts = shortcut if isinstance(shortcut, tuple) else (shortcut,)
        action.setShortcuts([QKeySequence(s) for s in shortcuts])
        action.setCheckable(checkable)
        action.triggered.connect(slot)
        self.addAction(action)
        return action

    def _make_actions(self):
        self.open_action = self._action("&Open PLY...", QKeySequence.Open, self.choose_ply)
        self.quit_action = self._action("&Quit", QKeySequence.Quit, self.close)
        self.select_action = self._action("&Select mode", "S", self.set_selecting, checkable=True)
        self.add_view_action = self._action("&Add view", ("Return", "Enter"), self.add_view)  # main and keypad Enter
        self.undo_action = self._action("&Undo point", "Backspace", self.viewport.undo_point)
        self.clear_action = self._action("&Clear points", "Esc", self.clear_points)
        self.review_action = self._action("&Next view to review", "N", self.review_next)
        self.extract_action = self._action("&Extract object", "Ctrl+E", self.start_extraction)
        self.export_action = self._action("&Export object PLY...", "Ctrl+Shift+S", self.choose_export)
        self.delete_action = self._action("&Delete selection", ("Delete", "X"), self.delete_selection)
        self.undo_delete_action = self._action("&Undo delete", "Ctrl+Z", self.undo_delete)

    def _scene_box(self):
        """The open file and the way up, on two thin lines."""
        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        self.file_label = QLabel("-")
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # a long name is cut, not a wider panel
        self.file_label.setStyleSheet("font-weight: bold;")
        self.count_label = QLabel("-")
        self.up_box = QComboBox()
        self.up_box.addItems(["Auto", *AXES])
        self.up_box.currentTextChanged.connect(self.set_up)
        reset = QPushButton("Reset view")
        reset.clicked.connect(self.reset_view)
        title = QHBoxLayout()
        title.addWidget(self.file_label, 1)
        title.addWidget(self.count_label)
        title.addWidget(QLabel("Gaussians"))
        up = QHBoxLayout()
        up.addWidget(QLabel("Up axis"))
        up.addWidget(self.up_box, 1)
        up.addWidget(reset)
        column.addLayout(title)
        column.addLayout(up)
        return box

    def _mark_box(self):
        box = QGroupBox("Object")
        column = QVBoxLayout(box)
        self.mark_button = QPushButton("Select mode")
        self.mark_button.setCheckable(True)
        self.mark_button.setStyleSheet(ON_STYLE)
        self.mark_button.setToolTip("Click the object to mask it (S)")
        self.mark_button.clicked.connect(self.set_selecting)
        self.prompt_label = QLabel()
        self.prompt_label.setWordWrap(True)
        self.prompt_label.setMinimumHeight(2 * self.prompt_label.fontMetrics().height())  # room for the mask line
        self.add_button = QPushButton("Add view")
        self.add_button.clicked.connect(self.add_view)
        self.bigger_button = QPushButton("Take the bigger mask")
        self.bigger_button.setToolTip("SAM2 offered a much larger mask for the same click, "
                                      "which is usually the whole object rather than one part of it")
        self.bigger_button.clicked.connect(self.take_bigger)
        self.bigger_button.hide()
        self.view_list = QListWidget()
        self.view_list.setMaximumHeight(4 * self.view_list.fontMetrics().height() + 12)
        self.view_list.currentRowChanged.connect(self.update_extraction_state)
        self.view_list.currentRowChanged.connect(self.review_view)
        self.view_list.itemClicked.connect(lambda item: self.review_view(self.view_list.row(item)))
        self.remove_button = QPushButton("Remove view")
        self.remove_button.setToolTip("Remove the view chosen in the list")
        self.remove_button.clicked.connect(self.remove_view)
        self.review_label = QLabel()
        self.review_label.hide()
        self.review_button = QPushButton("Next view to review (N)")
        self.review_button.setToolTip("Go to the next automatic view you have not looked at yet")
        self.review_button.clicked.connect(self.review_next)
        self.review_button.hide()
        self.auto_button = QPushButton("Mark around (experimental)")
        self.auto_button.setToolTip("Mark one view first, then this marks a ring of views from it. "
                                    "Check the result: pressing it again keeps what is marked and adds another ring")
        self.auto_button.clicked.connect(self.start_auto_mark)
        marking = QHBoxLayout()
        marking.addWidget(self.mark_button)
        marking.addWidget(self.add_button, 1)
        managing = QHBoxLayout()
        managing.addWidget(self.remove_button, 1)
        managing.addWidget(self.auto_button, 1)
        self.extract_button = QPushButton("Extract object")
        self.extract_button.setStyleSheet("font-weight: bold;")
        self.extract_button.clicked.connect(self.start_extraction)
        self.result_label = QLabel("Add views, then extract the object")
        self.result_label.setWordWrap(True)
        self.off_threshold_box = QDoubleSpinBox()
        self.off_threshold_box.setRange(.05, .95)
        self.off_threshold_box.setSingleStep(.05)
        self.off_threshold_box.setValue(OFF_MASK)
        self.off_threshold_box.setToolTip("Lower removes more pieces that stray outside the mask, at the cost of thinner edges")
        self.trim_box = QDoubleSpinBox()
        self.trim_box.setRange(.5, 1.)
        self.trim_box.setSingleStep(.05)
        self.trim_box.setValue(TRIM)
        self.trim_box.setToolTip("Pulls in the Gaussians that reach past the masks, which is what haloes the object; "
                                 "1.00 leaves them as they are")
        self.trim_box.valueChanged.connect(self.update_trim)
        advanced = Collapsible("Advanced")
        form = QFormLayout(advanced.body())
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Off-mask limit", self.off_threshold_box)
        form.addRow("Edge trim", self.trim_box)
        column.addLayout(marking)
        column.addWidget(self.prompt_label)
        column.addWidget(self.bigger_button)
        column.addWidget(self.review_label)
        column.addWidget(self.view_list)
        column.addWidget(self.review_button)
        column.addLayout(managing)
        column.addWidget(self.extract_button)  # straight under the views it works from
        column.addWidget(self.result_label)
        column.addWidget(advanced)
        return box

    def _clean_box(self):
        """What is left to do to the extracted object: take strays out by hand, and refit it so it stands solid."""
        box = QGroupBox("Clean up")
        column = QFormLayout(box)
        self.pick_button = QPushButton("Select")
        self.pick_button.setCheckable(True)
        self.pick_button.setStyleSheet(ON_STYLE)
        self.pick_button.setToolTip("Select Gaussians in the object preview to delete (S)")
        self.pick_button.clicked.connect(self.set_selecting)
        self.delete_button = QPushButton("Delete")
        self.delete_button.setToolTip("Delete the selected Gaussians (Delete or X)")
        self.delete_button.clicked.connect(self.delete_selection)
        self.undo_delete_button = QPushButton("Undo")
        self.undo_delete_button.setToolTip("Undo the last delete (Ctrl+Z)")
        self.undo_delete_button.clicked.connect(self.undo_delete)
        self.refine_button = QPushButton("Refine")
        self.refine_button.setToolTip("Refit the opacity, colour and size of the kept Gaussians, so the object stands solid on its own. "
                                      "Fits them to the scene's own renders of the marked views; positions stay and no photos are read. "
                                      "Set Edge trim first: it is part of what is fitted")
        self.refine_button.clicked.connect(self.start_refine)
        self.revert_button = QPushButton("Revert")
        self.revert_button.setToolTip("Go back to the opacity, colour and size extraction left")
        self.revert_button.clicked.connect(self.revert_refine)
        self.pick_label = QLabel()
        self.pick_label.setWordWrap(True)
        self.pick_label.hide()  # only while there is something to say about the selection
        strays, refit = QHBoxLayout(), QHBoxLayout()
        for button in (self.pick_button, self.delete_button, self.undo_delete_button):
            strays.addWidget(button, 1)
        for button in (self.refine_button, self.revert_button):
            refit.addWidget(button, 1)
        column.addRow("Strays", strays)
        column.addRow(self.pick_label)
        column.addRow("Solidity", refit)
        return box

    def _footer(self):
        """What must stay in reach whatever the panel is scrolled to: progress, cancel and export."""
        footer = QWidget()
        column = QVBoxLayout(footer)
        column.setContentsMargins(8, 4, 8, 8)
        self.progress = QProgressBar()
        self.progress.hide()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_job)
        self.cancel_button.hide()
        self.export_button = QPushButton("Export object PLY...")
        self.export_button.setStyleSheet("font-weight: bold;")
        self.export_button.clicked.connect(self.choose_export)
        working = QHBoxLayout()
        working.addWidget(self.progress, 1)
        working.addWidget(self.cancel_button)
        column.addLayout(working)
        column.addWidget(self.export_button)
        return footer

    def choose_ply(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Gaussian PLY", load_folder(self.settings), "PLY files (*.ply)")
        if path:
            self.open_ply(path)

    def open_ply(self, path):
        """Start loading in the background; the scene is replaced only once it is read."""
        if self._extracting() or self.load_job is not None:
            return False
        if self._unsaved and not self._confirm("The object has not been exported. Discard it and open another file?"):
            return False
        self._shown_file = (self.file_label.text(), self.file_label.toolTip())  # what a failed read puts back
        self.file_label.setText(Path(path).name)
        self.file_label.setToolTip(str(path))
        chosen = None if self.up_box.currentText() == "Auto" else self.up_vector()
        job = SceneLoadJob(path, chosen, self)
        self.load_job = job
        job.progress.connect(lambda stage: self.statusBar().showMessage(f"{stage}..."))
        job.read.connect(lambda: self.release_scene(job))
        job.succeeded.connect(self.scene_loaded)
        job.failed.connect(lambda message: self.scene_load_failed(path, message))
        job.finished.connect(self.load_finished)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.update_extraction_state()
        job.start()
        return True

    def release_scene(self, job):
        """The file read fine: drop the open scene so its GPU memory is free before the new one goes up."""
        if self.scene is not None:
            # Only the GPU side is dropped; the CPU data and the work stay here in case the upload fails.
            self._kept = dict(scene=self.scene, source_path=self.source_path, views=list(self.views), unreviewed=set(self._unreviewed), auto=set(self._auto),
                              items=[self.view_list.item(row).text() for row in range(self.view_list.count())],
                              row=self.view_list.currentRow(), stages=self.stages, extracted=self._extracted, refined=self._refined, deleted=list(self._deleted), auto_up=self.auto_up,
                              orbit=self.viewport.orbit or (self._kept or {}).get("orbit"), count=self.count_label.text(),
                              result=self.result_label.text(), preview=self.preview_box.currentIndex())
        self.scene = self.scene_renderer = self.source_path = None
        self.invalidate_result()
        self.views.clear()
        self._unreviewed.clear()
        self._auto.clear()
        self.view_list.clear()
        self.viewport.clear()
        self.count_label.setText("-")
        job.release()

    def restore_kept(self):
        """The new scene did not fit or could not be uploaded: bring the previous work back."""
        kept = self._kept
        # The CPU side comes back first: if the GPU still cannot hold the scene, the work can still be exported.
        self.scene, self.source_path, self.auto_up = kept["scene"], kept["source_path"], kept["auto_up"]
        self.views.extend(kept["views"])
        self._unreviewed, self._auto = set(kept["unreviewed"]), set(kept["auto"])
        self.view_list.addItems(kept["items"])
        self.view_list.setCurrentRow(kept["row"])
        self.count_label.setText(kept["count"])
        self.stages, self._extracted, self._deleted = kept["stages"], kept["extracted"], kept["deleted"]
        self._refined = kept["refined"]
        self.result_label.setText(kept["result"])
        self.update_extraction_state()
        renderer = self._renderer_for(kept["scene"])  # raises while the GPU cannot take it; _kept stays for the next try
        self._kept = None
        self.scene_renderer = renderer
        self.viewport.set_scene(renderer, kept["orbit"])
        self.viewport.set_map_cloud(kept["scene"].means)
        self.preview_box.setCurrentIndex(kept["preview"])  # shows the object again when it was on screen
        self.refresh_box()
        self.update_extraction_state()

    def scene_loaded(self, scene, renderer, up, orbit):
        self._kept = None
        self._unsaved = False
        self.scene = scene
        self.source_path = Path(self.load_job.path).resolve()
        save_folder(self.settings, self.source_path.parent)
        self.count_label.setText(f"{len(scene.means):,}")
        self.auto_up = up
        self.scene_renderer = renderer
        self.viewport.set_scene(renderer, orbit)
        self.viewport.set_map_cloud(scene.means)
        self.statusBar().showMessage(f"Opened {self.source_path.name}: {len(scene.means):,} Gaussians")

    def scene_load_failed(self, path, message):
        self.file_label.setText(self._shown_file[0])
        self.file_label.setToolTip(self._shown_file[1])
        self.statusBar().showMessage("Could not open the file")
        if self._kept is not None and self.scene is None:  # None: it was released, so it has to come back
            try:
                self.restore_kept()
            except Exception as exc:  # the old scene no longer fits either: keep its data, drop its view
                message += (f" (the previous scene could not be shown again: {exc}. "
                            "Its views and result are kept; open a file to try again, or export the object.)")
        if not self._close_pending:
            QMessageBox.critical(self, "Cannot open file", f"{Path(path).name}: {message}")

    def load_finished(self):
        job, self.load_job = self.load_job, None
        job.deleteLater()
        self.progress.hide()
        self.update_extraction_state()
        if self._close_pending:
            self.close()

    def up_vector(self):
        choice = self.up_box.currentText()
        if choice == "Auto":
            return DEFAULT_UP if self.auto_up is None else self.auto_up
        return AXES[choice]

    def set_up(self, choice):
        if self._extracting():
            return
        if self.viewport.orbit is not None:
            self.viewport.orbit.set_up(self.up_vector())
            self.viewport.view_changed()
        self.refresh_box()  # the box stands on the up axis

    def reset_view(self):
        if self.extraction_job is None and self.scene is not None:
            if self.viewport.active is None:
                self.viewport.orbit = Orbit.framing(self.scene.means, up=self.up_vector())
            else:
                self.frame_object()
            self.viewport.view_changed()

    def frame_object(self):
        """Fit the whole extracted object, including splat extents."""
        shown = self.object_scene if self.object_scene is not None else self.scene.subset(self.viewport.active)
        means, scales = shown.means, shown.scales
        centre = np.median(means, axis=0)
        radius = float(np.max(np.linalg.norm(means - centre, axis=1) + 3 * scales.max(axis=1)))
        aspect = self.viewport.width() / max(self.viewport.height(), 1)
        half_fov = min(np.deg2rad(25), np.arctan(np.tan(np.deg2rad(25)) * aspect))
        self.viewport.orbit = Orbit(centre, max(1.1 * radius / np.sin(half_fov), 1e-6), up=self.up_vector())

    def set_selecting(self, on):
        self.viewport.set_selecting(on)
        self.select_action.setChecked(self.viewport.selecting)
        self.sync_select_buttons()
        self.update_hint()
        self.update_prompt_state()
        if self.viewport.selecting and self.viewport.active is None:
            self.load_segmenter()

    def load_segmenter(self):
        """Build SAM2 now, so the first click does not wait for it."""
        segmenter = self.viewport.segmenter
        if self.model_job is not None or segmenter is None or getattr(segmenter, "loaded", True):
            return
        job = SegmenterLoadJob(segmenter, self)
        self.model_job = job
        job.failed.connect(lambda message: self.statusBar().showMessage(f"SAM2 did not load: {message}"))
        job.progress.connect(self.statusBar().showMessage)
        job.finished.connect(self.segmenter_load_finished)
        self.statusBar().showMessage("Loading SAM2...")
        job.start()

    def wait_for_segmenter(self):
        self.load_segmenter()  # again, if the last attempt failed
        self.statusBar().showMessage("SAM2 is still loading. Click again when it is ready")

    def segmenter_load_finished(self):
        job, self.model_job = self.model_job, None
        job.deleteLater()
        if self.viewport.segmenter.loaded and self.viewport.selecting:
            self.statusBar().showMessage("Click the object")
        if self._close_pending:
            self.close()
        self.update_prompt_state()

    def update_prompt_state(self):
        view = self.viewport
        self.pick_label.setText("")
        if view.active is not None:
            picked = 0 if self._picked is None else int(self._picked.sum())
            text = "Show the Scene to mark more views"
            self.pick_label.setText(f"{picked:,} selected. Press X to delete them" if picked else
                                    "Drag a box or click to select strays" if view.selecting else "")
        elif view.kept:
            text = "Added to the views. Click to mark another"
        elif not view.points:
            text = "Click the object" if view.selecting else "Press S to mark the object"
        else:
            objects = sum(view.labels)
            text = f"{objects} object / {len(view.labels) - objects} background points"
            if view.editing is not None:
                text = "Correcting a view: " + text
            if view.mask is not None:
                text += f", mask {int(view.mask.sum()):,} px (score {view.score:.2f})"
                if view.bigger is not None:
                    text += ". This looks like part of the object"
            elif not objects:
                text += ", add an object point"
        self.prompt_label.setText(text)
        self.bigger_button.setVisible(view.bigger is not None)
        ready = (self.extraction_job is None and view.active is None and not view.kept and 1 in view.labels
                 and view.mask is not None and bool(view.mask.any()))
        self.add_button.setText("Update view" if view.editing is not None else "Add view")
        self.add_button.setEnabled(ready)
        self.add_view_action.setEnabled(ready)
        self.pick_label.setVisible(bool(self.pick_label.text()))

    def take_bigger(self):
        """Replace the mask with the larger one SAM2 offered for the same click."""
        if self.viewport.take_bigger():
            self.statusBar().showMessage(f"Mask is now {int(self.viewport.mask.sum()):,} px")

    @staticmethod
    def view_label(index, view, unreviewed=False):
        """The line a marked view has in the list: an automatic view is asked to be looked at, and checked if it looks off."""
        return (f"View {index + 1}: {int(view.mask.sum()):,} px" + (" (review)" if unreviewed else "")
                + (" (check)" if view.suspect else ""))

    def _label(self, index, view):
        return self.view_label(index, view, id(view) in self._unreviewed)

    def add_view(self):
        """Keep the mask on screen: as a new view, or in place of the marked view it corrects."""
        view = self.viewport
        if (self._extracting() or view.active is not None or view.kept or 1 not in view.labels
                or view.mask is None or not view.mask.any()):
            return
        if self._keep_hand_work():
            return
        self._unsaved = True
        editing = next((i for i, marked in enumerate(self.views) if marked is view.editing), None)
        if editing is not None:
            marked = MaskedView(view.camera, view.mask.copy(), tuple(view.points), tuple(view.labels))  # the camera of the frame it was corrected on
            self.invalidate_result()
            old = id(self.views[editing])
            self._unreviewed.discard(old)  # the user has been through it
            if old in self._auto:  # and it still counts among the automatic views, looked at
                self._auto.discard(old)
                self._auto.add(id(marked))
            self.views[editing] = marked
            self.view_list.item(editing).setText(self._label(editing, marked))
            view.editing = None
            view.keep_marks(marked)  # the corrected view stays on screen
            self.update_extraction_state()
            self.statusBar().showMessage(f"View {editing + 1} updated")
            return
        marked = MaskedView(view.camera, view.mask.copy(), tuple(view.points), tuple(view.labels))
        self.invalidate_result()
        self.views.append(marked)
        self.view_list.addItem(self._label(len(self.views) - 1, marked))
        view.keep_marks(marked)  # it stays on screen, so what was just added can be seen while the camera moves
        self.update_extraction_state()
        self.statusBar().showMessage(f"{len(self.views)} view(s) marked")

    def review_view(self, row):
        """Stand where a marked view was taken, with its mask drawn over it."""
        busy = self._working() or self.load_job is not None
        if busy or not 0 <= row < len(self.views):
            return
        if self.viewport.show_view(self.views[row]):
            view = self.views[row]
            if id(view) in self._unreviewed:
                self._unreviewed.discard(id(view))
                self.view_list.item(row).setText(self._label(row, view))
                self.update_extraction_state()
            left = f" {len(self._unreviewed)} left to look at." if self._unreviewed else ""
            self.statusBar().showMessage(f"View {row + 1} of {len(self.views)}. Press S and click to correct it.{left}")

    def review_next(self):
        """Go to the next automatic view not yet looked at, after the one on screen and round to the start."""
        busy = self._working() or self.load_job is not None
        pending = [row for row, view in enumerate(self.views) if id(view) in self._unreviewed]
        if busy or not pending:
            if not busy:
                self.statusBar().showMessage("Every automatic view has been looked at")
            return
        row = next((r for r in pending if r > self.view_list.currentRow()), pending[0])
        if row == self.view_list.currentRow():
            self.review_view(row)
        else:
            self.view_list.setCurrentRow(row)  # shows the view, and the list scrolls to it

    def remove_view(self):
        if self._extracting():
            return
        row = self.view_list.currentRow()
        if 0 <= row < len(self.views) and not self._keep_hand_work():
            self._unsaved = True
            reviewing = self.viewport.reviewing  # asked before anything is invalidated, which puts a plain frame back
            was_shown = reviewing is not None and reviewing[0] is self.views[row]
            self.invalidate_result()
            self._unreviewed.discard(id(self.views[row]))
            self._auto.discard(id(self.views[row]))
            del self.views[row]
            with QSignalBlocker(self.view_list):  # the row that takes its place is not a view to go and look at, unless this one was on screen
                self.view_list.takeItem(row)
                if self.views:
                    self.view_list.setCurrentRow(min(row, len(self.views) - 1))
            for i, marked in enumerate(self.views):
                self.view_list.item(i).setText(self._label(i, marked))
            if was_shown:
                # The removed view's mask is still drawn over the frame: go on to the next view, or to a plain frame when none is left.
                if self.views:
                    self.review_view(self.view_list.currentRow())
                else:
                    self.viewport.view_changed()
            self.update_extraction_state()

    def update_extraction_state(self, *_):
        busy = (self._working()
                or self.load_job is not None or self.export_job is not None)
        ready = self.scene is not None and self.scene_renderer is not None and bool(self.views) and not busy
        self.auto_button.setEnabled(ready and self.viewport.active is None)
        result = self.stages is not None and bool(self.stages["cleaned"].any())
        preview = self.viewport.active is not None
        looked = not self._unreviewed  # every automatic view has been looked at
        self.extract_action.setEnabled(ready and looked)
        self.extract_button.setEnabled(ready and looked)
        self.extract_button.setToolTip("" if looked else "Look at each automatic view first: click it in the list.")
        self.review_label.setVisible(bool(self._auto))
        self.review_label.setText(f"Looked at {len(self._auto) - len(self._unreviewed)} of {len(self._auto)} automatic views")
        self.review_button.setVisible(bool(self._unreviewed))
        self.review_action.setEnabled(not busy and bool(self._unreviewed))
        self.export_action.setEnabled(result and not busy)
        self.export_button.setEnabled(result and not busy)
        self.preview_box.setEnabled(result and not busy)
        self.background_box.setEnabled(result and preview and not busy)
        self.refine_button.setEnabled(result and bool(self.views) and not busy)
        self.revert_button.setEnabled(self._refined is not None and not busy)
        picked = self._picked is not None and bool(self._picked.any())
        self.delete_action.setEnabled(picked and preview and not busy)
        self.delete_button.setEnabled(self.delete_action.isEnabled())
        self.undo_delete_action.setEnabled(bool(self._deleted) and preview and not busy)
        self.undo_delete_button.setEnabled(self.undo_delete_action.isEnabled())
        self.open_action.setEnabled(not busy)
        self.scene_box.setEnabled(not busy)
        self.off_threshold_box.setEnabled(not busy)
        self.view_list.setEnabled(not busy)
        self.remove_button.setEnabled(not busy and self.view_list.currentRow() >= 0)
        self.select_action.setEnabled(not busy)
        self.clear_action.setEnabled(not busy)
        self.undo_action.setEnabled(not busy and not preview)
        self.sync_select_buttons()
        self.update_prompt_state()

    def invalidate_result(self):
        self.stages = self._extracted = self._picked = self._refined = None
        self.viewport.set_box(None)
        self.viewport.set_cloud(None)
        self._deleted.clear()
        self.object_scene = None
        self.preview_box.setCurrentIndex(0)
        if self.viewport.active is not None:
            self.viewport.set_preview(renderer=self.scene_renderer)
        self.result_label.setText("Add views, then extract the object")
        self.update_extraction_state()

    def trimmed_object(self, refined=True):
        """The object as it will be exported: the selected Gaussians, edges pulled in, and as refit."""
        if self.scene is None or self.stages is None or not self.stages["cleaned"].any():
            return None
        cleaned = self.stages["cleaned"]
        object_scene = self.scene.subset(cleaned)
        object_scene.scales = self.trimmed_scales(refined)
        if refined and self._refined is not None:
            fitted, at = self._refit_lookup(cleaned)
            opacities, sh = object_scene.opacities.copy(), object_scene.sh.copy()
            opacities[fitted] = self._refined["opacities"][at[fitted]]
            sh[fitted] = self._refined["sh"][at[fitted]]
            object_scene.opacities, object_scene.sh = opacities, sh
        return object_scene

    def trimmed_scales(self, refined=True):
        """Always trim from the source sizes so repeated adjustments do not accumulate; a refit's size factors go on top."""
        cleaned = self.stages["cleaned"]
        factors = trim_scales(self.stages["off"][cleaned], factor=self.trim_box.value())
        scales = self.scene.scales[cleaned] * factors[:, None]
        if refined and self._refined is not None:
            fitted, at = self._refit_lookup(cleaned)
            scales[fitted] *= self._refined["scale_factors"][at[fitted]]
        return scales

    def refresh_box(self):
        """The box and the blue points for what is kept, for the scene and the object alone alike; none while there is no result."""
        if self.scene is None or self.stages is None or not self.stages["cleaned"].any():
            self.viewport.set_box(None)
            self.viewport.set_cloud(None)
            return
        kept = self.scene.means[self.stages["cleaned"]]
        corners, size = bounding_box(kept, self.up_vector())
        self.viewport.set_box(corners, size)
        self.viewport.set_cloud(kept)

    def _refit_lookup(self, cleaned):
        """Which of the object's Gaussians have a refit, and where it is kept: what was deleted since simply has no entry left."""
        saved, index = self._refined["index"], np.flatnonzero(cleaned)
        at = np.minimum(np.searchsorted(saved, index), len(saved) - 1)
        return saved[at] == index, at

    def _renderer_for(self, scene):
        if self.renderer_factory is not None:
            return self.renderer_factory(scene)
        from ..renderer import GsplatRenderer
        return GsplatRenderer(scene)

    def update_background(self, *_):
        """Redraw the existing object without copying or uploading its Gaussians."""
        if self._working() or self.viewport.active is None:
            return
        background = (1., 1., 1.) if self.background_box.currentIndex() == 0 else (0., 0., 0.)
        self.viewport.set_preview(self.viewport.active, background)

    def update_trim(self, *_):
        """Update only the displayed object's sizes, keeping its renderer and attributes."""
        if (self._working()
                or self.load_job is not None or self.object_scene is None):
            return
        scales = self.trimmed_scales()
        try:
            self.viewport.renderer.update_scales(scales)
        except Exception as exc:
            self.preview_box.setCurrentIndex(0)
            self.statusBar().showMessage(f"Cannot update object sizes: {exc}")
            return
        self.object_scene.scales = scales
        self.viewport.view_changed()

    def update_preview(self, *_):
        """Show the scene, or the object on its own as the export will hold it."""
        if self._working():
            return
        showing = (self.preview_box.currentIndex() == 1 and self.stages is not None
                   and self.stages["cleaned"].any() and self.scene_renderer is not None)
        selecting = self.viewport.selecting and self.viewport.active is not None  # swapping the object out below must not end it
        if showing:
            if self.viewport.active is None:
                self.set_selecting(False)
            self._picked = None
            object_scene = self.trimmed_object()
            self.viewport.set_preview(renderer=self.scene_renderer)  # the old object's GPU copy goes before the new one comes
            try:
                renderer = self._renderer_for(object_scene)
            except Exception as exc:  # a scene that fits the GPU can still fail to make room for a copy
                self.statusBar().showMessage(f"Cannot show the object on its own: {exc}")
                showing = False
            else:
                self.object_scene = object_scene
                background = (1., 1., 1.) if self.background_box.currentIndex() == 0 else (0., 0., 0.)
                self.viewport.set_preview(np.ones(len(object_scene), bool), background, renderer=renderer)
                self.viewport.set_selecting(selecting)
                if self._frame_result:
                    self.frame_object()
                    self.viewport.view_changed()
                self._frame_result = False
        if not showing:
            self.object_scene = None
            self.viewport.set_preview(renderer=self.scene_renderer)
        if not showing:
            self._picked = None
        self.refresh_box()
        self.select_action.setChecked(self.viewport.selecting)
        self.update_hint()
        self.update_extraction_state()

    def start_auto_mark(self):
        """Mark a ring of views around the object, using the views marked so far to find it."""
        if self._working() or not self.views or self.scene_renderer is None or self._keep_hand_work():
            return
        self.set_selecting(False)
        self.viewport.clear_prompts()
        self.viewport.set_suspended(True)  # the job needs the renderer and SAM2 to itself
        camera = self.views[0].camera
        job = AutoMarkJob(self.scene_renderer, self.viewport.segmenter, self.scene.means, tuple(self.views),
                          self.up_vector(), (camera.width, camera.height), self)
        self.auto_job = job
        job.progress.connect(self.auto_mark_progress)
        job.succeeded.connect(self.auto_marked)
        job.failed.connect(self.auto_mark_failed)
        job.cancelled.connect(lambda: self.statusBar().showMessage("Marking cancelled"))
        job.finished.connect(self.auto_mark_finished)
        self.progress.setRange(0, VIEWS)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.statusBar().showMessage("Marking views around the object...")
        self.update_extraction_state()
        job.start()

    def auto_mark_progress(self, done, total):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if self.cancel_button.isEnabled():
            self.statusBar().showMessage(f"Marking views: {done}/{total}")

    def auto_marked(self, marked, skipped):
        for view in marked:
            self.views.append(view)
            self._unreviewed.add(id(view))
            self._auto.add(id(view))
            self.view_list.addItem(self._label(len(self.views) - 1, view))
        if marked:
            self._unsaved = True
            self.invalidate_result()
        missed = f", {skipped} view(s) could not be marked" if skipped else ""
        missed += f", {sum(view.suspect for view in marked)} to check" if any(view.suspect for view in marked) else ""
        missed += ". Look at each one in the list before extracting" if marked else ""
        self.statusBar().showMessage(f"Marked {len(marked)} view(s) around the object{missed}"
                                     if marked else f"No view could be marked{missed}")

    def auto_mark_failed(self, message):
        self.statusBar().showMessage("Marking failed")
        if not self._close_pending:
            QMessageBox.warning(self, "Cannot mark views", message)

    def auto_mark_finished(self):
        job, self.auto_job = self.auto_job, None
        job.deleteLater()
        self.progress.hide()
        self.cancel_button.hide()
        self.viewport.set_suspended(False)
        self.update_extraction_state()
        if self._close_pending:
            self.close()

    def start_extraction(self):
        if self._extracting() or self.scene is None or self.scene_renderer is None or not self.views or self._keep_hand_work():
            return
        self.set_selecting(False)
        self.viewport.clear_prompts()
        self.viewport.set_suspended(True)
        job = ExtractionJob(self.scene_renderer, tuple(self.views), self,
                            off_threshold=self.off_threshold_box.value())
        self.extraction_job = job
        job.progress.connect(self.extraction_progress)
        job.succeeded.connect(self.extraction_succeeded)
        job.failed.connect(self.extraction_failed)
        job.cancelled.connect(self.extraction_cancelled)
        job.finished.connect(self.extraction_finished)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.statusBar().showMessage("Extracting object...")
        self.update_extraction_state()
        job.start()

    def extraction_progress(self, done, total, stage):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if self.cancel_button.isEnabled():
            self.statusBar().showMessage(f"{stage}: {done}/{total}")

    def extraction_succeeded(self, stages):
        self.stages = stages
        self._unsaved = True
        self._refined = None
        self._extracted = stages["cleaned"]
        self._deleted.clear()
        self._frame_result = True
        self.show_counts()
        self.preview_box.setCurrentIndex(1 if stages["cleaned"].any() else 0)
        self.statusBar().showMessage(f"Extraction complete: {int(stages['cleaned'].sum()):,} object Gaussians")

    def show_counts(self):
        selected, cleaned = int(self.stages["selected"].sum()), int(self.stages["cleaned"].sum())
        if not cleaned:
            self.result_label.setText("No object Gaussians remain. Add or revise the marked views and extract again.")
            return
        extracted = int(self._extracted.sum())
        text = f"{cleaned:,} Gaussians kept · {selected - extracted:,} removed"
        text += f" · {extracted - cleaned:,} deleted by hand" if extracted != cleaned else ""
        if self._refined is not None:
            text += f"\nRefined: masks filled {self._refined['before']:.1%} → {self._refined['after']:.1%}"
        self.result_label.setText(text)

    def sync_select_buttons(self):
        """The scene is marked with one button and the object's Gaussians selected with another; only the right one is live."""
        preview = self.viewport.active is not None
        on, ready = self.viewport.selecting, self.select_action.isEnabled()
        self.mark_button.setEnabled(ready and not preview)
        self.mark_button.setChecked(on and not preview)
        self.pick_button.setEnabled(ready and preview)
        self.pick_button.setChecked(on and preview)

    def update_hint(self):
        preview = self.viewport.active is not None
        self.hint.setText(PICK_HINT if preview and self.viewport.selecting else PREVIEW_HINT if preview else
                          SELECT_HINT if self.viewport.selecting else NAVIGATE_HINT)

    def clear_points(self):
        """Escape: drop the points of the view being marked, or the Gaussians selected in the object."""
        editing = next((i for i, marked in enumerate(self.views) if marked is self.viewport.editing), None)
        self.viewport.clear_prompts()
        if editing is not None:
            self.review_view(editing)  # the corrections are dropped: the view as it was kept is back on screen
        if self._picked is not None:
            self.set_picked(None)

    def set_picked(self, picked):
        """The Gaussians selected to delete, drawn on the object as red dots."""
        self._picked = picked if picked is not None and picked.any() else None
        self.viewport.set_highlight(None if self._picked is None else self.object_scene.means[self._picked])
        self.update_extraction_state()

    def pick_region(self, x0, y0, x1, y1, mode):
        """Select the object's Gaussians inside a box drawn on the frame on screen."""
        camera = self.viewport.camera
        busy = self._working() or self.export_job is not None
        if busy or camera is None or self.object_scene is None or self.viewport.active is None:
            return
        hit = inside_box(camera, self.object_scene.means, (x0, y0, x1, y1))
        before = np.zeros(len(hit), bool) if self._picked is None or mode == 0 else self._picked
        self.set_picked(before | hit if mode != 2 else before & ~hit)
        count = 0 if self._picked is None else int(self._picked.sum())
        self.statusBar().showMessage(f"{count:,} Gaussians selected. Press X to delete them" if count
                                     else "Nothing selected there")

    def delete_selection(self):
        """Take the selected Gaussians out of the object; the preview, the counts and the export follow."""
        busy = self._working() or self.export_job is not None
        if busy or self._picked is None or self.stages is None or self.viewport.active is None:
            return
        if self._picked.all():
            self.statusBar().showMessage("That would delete the whole object")
            return
        cleaned = self.stages["cleaned"]
        kept = cleaned.copy()
        kept[np.flatnonzero(cleaned)[self._picked]] = False
        count = int(self._picked.sum())
        self._deleted = self._deleted[-(DELETE_HISTORY - 1):] + [cleaned]
        self._apply_delete(kept, f"Deleted {count:,} Gaussians")

    def undo_delete(self):
        if not self._deleted or self._extracting() or self.export_job is not None or self.stages is None:
            return
        self._apply_delete(self._deleted.pop(), "Delete undone")

    def _apply_delete(self, cleaned, message):
        self._unsaved = True
        self.stages = {**self.stages, "cleaned": cleaned}  # the earlier array stays as it was, for undo
        self.update_preview()  # rebuilds the object, which drops the selection
        self.show_counts()
        self.statusBar().showMessage(message)

    def extraction_failed(self, message):
        self.statusBar().showMessage("Extraction failed")
        if not self._close_pending:
            QMessageBox.warning(self, "Cannot extract object", message)

    def extraction_cancelled(self):
        self.statusBar().showMessage("Extraction cancelled")

    def extraction_finished(self):
        job, self.extraction_job = self.extraction_job, None
        job.deleteLater()
        self.progress.hide()
        self.cancel_button.hide()
        self.update_preview()
        self.viewport.set_suspended(False)
        self.update_extraction_state()
        if self._close_pending:
            self.close()

    def start_refine(self):
        """Refit the kept Gaussians' opacity and colour to the scene's own renders of the marked views."""
        if (self._working() or self.stages is None or not self.stages["cleaned"].any() or not self.views
                or self.scene_renderer is None):
            return
        self.set_selecting(False)
        self.viewport.clear_prompts()
        self.viewport.set_suspended(True)
        self._refine_index = np.flatnonzero(self.stages["cleaned"])
        job = RefineJob(self.scene_renderer, self.trimmed_object(refined=False), tuple(self.views), self._renderer_for, self)
        self.refine_job = job
        job.progress.connect(self.refine_progress)
        job.succeeded.connect(self.refine_succeeded)
        job.failed.connect(self.refine_failed)
        job.cancelled.connect(lambda: self.statusBar().showMessage("Refining cancelled"))
        job.finished.connect(self.refine_finished)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.statusBar().showMessage("Refining the object...")
        self.update_extraction_state()
        job.start()

    def refine_progress(self, done, total, stage):
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        if self.cancel_button.isEnabled():
            self.statusBar().showMessage(f"{stage}: {done}/{total}")

    def refine_succeeded(self, result):
        self._unsaved = True
        self._refined = {"index": self._refine_index, "opacities": result["opacities"], "sh": result["sh"],
                         "scale_factors": result["scale_factors"], "before": result["before"], "after": result["after"]}
        self.preview_box.setCurrentIndex(1)  # the refit is on the object, so show the object
        self.show_counts()
        self.statusBar().showMessage("Refined the object")

    def refine_failed(self, message):
        self.statusBar().showMessage("Refining failed")
        if not self._close_pending:
            QMessageBox.warning(self, "Cannot refine object", message)

    def refine_finished(self):
        job, self.refine_job = self.refine_job, None
        job.deleteLater()
        self.progress.hide()
        self.cancel_button.hide()
        self.update_preview()
        self.viewport.set_suspended(False)
        self.update_extraction_state()
        if self._close_pending:
            self.close()

    def revert_refine(self):
        if self._working() or self._refined is None:
            return
        self._unsaved = True
        self._refined = None
        self.update_preview()
        self.show_counts()
        self.statusBar().showMessage("Back to the opacity, colour and size extraction left")

    def cancel_job(self):
        """Stop whichever of extraction, refining or marking is running, after its current step."""
        job = self.extraction_job or self.refine_job or self.auto_job
        if job is not None:
            job.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage("Cancelling after the current step...")

    cancel_extraction = cancel_job

    def choose_export(self):
        if not self.export_action.isEnabled():
            return
        dialog = ExportDialog(self.export_options, self)
        if not dialog.exec():
            return
        self.export_options = dialog.options()
        save_export_options(self.settings, self.export_options)
        default = self.source_path.with_name(f"{self.source_path.stem}_object.ply") if self.source_path else Path("object.ply")
        dialog = QFileDialog(self, "Export object PLY", str(default.parent), "PLY files (*.ply)")
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setDefaultSuffix("ply")
        dialog.selectFile(default.name)
        if dialog.exec():
            self.export_ply(dialog.selectedFiles()[0])

    def export_ply(self, path):
        """Start saving the cleaned subset, retaining Gaussian IDs and all attributes.

        Returns whether the export began; ``save_ply`` replaces the target atomically,
        so a failure on the worker leaves whatever was there before untouched.
        """
        if (self._extracting() or self.export_job is not None or self.scene is None
                or self.stages is None or not self.stages["cleaned"].any()):
            return False
        path = Path(path)
        try:
            if path.suffix.lower() != ".ply":
                raise ValueError("Use the .ply file extension for the object export.")
            if self.source_path is not None and (path.resolve() == self.source_path
                    or (path.exists() and self.source_path.exists() and path.samefile(self.source_path))):
                raise ValueError("Choose a different file from the source scene.")
        except Exception as exc:
            QMessageBox.warning(self, "Cannot export object", str(exc))
            return False
        saved = self.trimmed_object()  # a private copy of the object
        saved = self.export_options.apply(saved, self.up_vector())
        job = ExportJob(saved, path, self)
        self.export_job = job
        self._unsaved = False  # anything changed while it is written sets this again
        job.succeeded.connect(self.export_succeeded)
        job.failed.connect(self.export_failed)
        job.finished.connect(self.export_finished)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.statusBar().showMessage(f"Saving to {path}...")
        self.update_extraction_state()
        job.start()
        return True

    def export_succeeded(self, written, path):
        self.statusBar().showMessage(f"Saved {written:,} Gaussians to {path}")

    def export_failed(self, message):
        self.statusBar().showMessage("Export failed")
        self._unsaved, self._close_pending = True, False  # nothing was saved, so a close that was waiting is called off
        QMessageBox.warning(self, "Cannot export object", message)

    def export_finished(self):
        job, self.export_job = self.export_job, None
        job.deleteLater()
        self.progress.hide()
        self.update_extraction_state()
        if self._close_pending:
            self.close()

    def closeEvent(self, event):
        """Let a running thread finish first: Qt cannot destroy one that is still working."""
        if not self._close_pending and self._unsaved and not self._confirm("The object has not been exported. Quit and discard it?"):
            event.ignore()
            return
        if self._working():
            self._close_pending = True
            self.cancel_job()
            event.ignore()
            return
        if self.load_job is not None or self.model_job is not None:
            self._close_pending = True
            for job in (self.load_job, self.model_job):
                if job is not None:
                    job.requestInterruption()
            self.statusBar().showMessage("Finishing the current step before closing...")
            event.ignore()
            return
        if self.export_job is not None:
            # Let it finish rather than interrupt it: a half-written export is no use,
            # and the write is short next to the extraction that produced it.
            self._close_pending = True
            self.statusBar().showMessage("Finishing the export before closing...")
            event.ignore()
            return
        super().closeEvent(event)
