"""The main window: a Qt window with menus, a PyVista 3D view and a help strip."""

import platform
from pathlib import Path

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from .. import APP_NAME, APP_URL, __version__
from .. import deviation as dev
from ..files import MESH_FILTER, output_paths, read_mesh, save_matrix, save_stl
from ..flatten import flatten_to_plane, suggest_flatten_depth
from ..geometry import (apply_to_points, centering_transform, face_data, fit_plane_lsq,
                        leveling_transform, orient_normal, plane_from_points, ransac_plane,
                        rotate_z_transform, scale_transform, tilt_degrees, translation,
                        yaw_transform)
from ..history import History
from ..measure import circle_from_points, circle_polyline, describe
from ..reduce import MB, meshlab_available, reduce_command, stl_mb, triangles_for_mb, \
    worker_env
from ..repair import (fill_holes, fix_damage, mesh_report, needs_fixing,
                      piece_labels, small_piece_mask, submesh)
from . import dialogs
from .text import ABOUT_BODY, CONTROLS, HELP_VIEW, QUICK_START
from .spacemouse import SpaceMouseControl
from .common import ButtonRow, RecentFiles, dropped_meshes
from .worker import run_process, run_task

PICK_COLORS = ["#e6194b", "#3cb44b", "#4363d8"]
DEFAULT_MODEL_COLOR = "#c9ccd1"
GROUND_ACTORS = ("ground", "origin_x", "origin_y", "origin_z")
STRIP_STYLE = (
    "QFrame#strip { background: #1f2023; border-top: 1px solid #3a3c42; }"
    " QLabel { color: #d6d8dc; padding: 2px 10px; }"
    " QPushButton { color: #e8e9eb; background: #3a3c42; border: 1px solid #50535a;"
    "   border-radius: 4px; padding: 5px 12px; }"
    " QPushButton:hover { background: #4a4d55; }"
    " QPushButton[primary='true'] { background: #2e7d32; border-color: #43a047;"
    "   font-weight: bold; }"
    " QPushButton[primary='true']:hover { background: #388e3c; }"
    " QPushButton[save='true'] { background: #1565c0; border-color: #1e88e5;"
    "   font-weight: bold; }"
    " QPushButton:disabled { background: #2b2d31; color: #6b6e75; border-color: #3a3c42; }")


class AlignWindow(QtWidgets.QMainWindow):
    """
    State:
      base      the mesh in its own coordinates (changes only when its shape changes:
                flatten, reduce, repairs). base_id identifies it in the undo history.
      M_total   every transform applied since loading, as one 4x4 matrix.
      mesh      what's displayed = base transformed by M_total.
    """

    def __init__(self, path=None, out=None):
        super().__init__()
        self.out = out
        self.path = None
        self.mesh = None
        self.history = None
        self.resize(1400, 900)
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings("3DMeshTools", "3DMeshTools")
        self.model_color = self.settings.value("model_color", DEFAULT_MODEL_COLOR)
        self.tol = None
        self.picks, self.plane, self.plane_source = [], None, ""
        self.dev_on = False

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        # auto_update=False: no timed redraws. Redrawing millions of triangles several
        # times a second slowed long operations (like Reduce) to half speed.
        self.p = QtInteractor(central, auto_update=False)
        lay.addWidget(self.p.interactor, 1)
        lay.addWidget(self._build_help_strip())
        self.setCentralWidget(central)

        self.p.set_background("#2b2d31", top="#4a4d55")
        self.p.enable_surface_point_picking(callback=self.on_pick, show_message=False,
                                            show_point=False, left_clicking=False)
        self.spacemouse = SpaceMouseControl(self, self.p)  # 3D mouse, if there is one
        try:  # PyVista binds Q to "close the render window" - not wanted inside an app
            self.p.clear_events_for_key("q")
        except Exception:
            pass

        self._build_menus()
        shortcut_cls = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
        for key in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            sc = shortcut_cls(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ApplicationShortcut)
            sc.activated.connect(self._on_enter)
        self._update_hint()
        if path:
            self._load_checked(path)
        else:
            self.status("File > Open (Ctrl+O) to load an STL.")
            QtCore.QTimer.singleShot(0, self.on_open)

    # =====================================================================================
    # Help strip
    # =====================================================================================

    def _build_help_strip(self):
        frame = QtWidgets.QFrame()
        frame.setObjectName("strip")
        frame.setStyleSheet(STRIP_STYLE)
        v = QtWidgets.QVBoxLayout(frame)
        v.setContentsMargins(0, 4, 0, 6)
        v.setSpacing(2)
        view = QtWidgets.QLabel(HELP_VIEW)
        view.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(view)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 10, 0)
        self.hint_label = QtWidgets.QLabel()
        self.hint_label.setTextFormat(QtCore.Qt.RichText)
        self.hint_label.setWordWrap(True)
        row.addWidget(self.hint_label, 1)
        self.btn_box = QtWidgets.QHBoxLayout()
        self.btn_box.setSpacing(6)
        self.btn_row = ButtonRow(self.btn_box)
        row.addLayout(self.btn_box)
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        sep.setStyleSheet("color: #3a3c42;")
        row.addSpacing(8)
        row.addWidget(sep)
        self.save_label = QtWidgets.QLabel()
        self.save_label.setTextFormat(QtCore.Qt.RichText)
        row.addWidget(self.save_label)
        self.save_btn = QtWidgets.QPushButton("Save  (Ctrl+S)")
        self.save_btn.setProperty("save", True)
        self.save_btn.clicked.connect(self.on_save)
        self.save_btn.setToolTip("Writes <name>_aligned.stl and <name>_aligned_matrix.txt")
        row.addWidget(self.save_btn)
        v.addLayout(row)
        return frame

    def _set_buttons(self, specs):
        """specs: list of (label, slot, primary?, tooltip)."""
        self.btn_row.set(specs)

    def _dirty(self):
        return self.mesh is not None and (not np.allclose(self.M_total, self.saved_M)
                                          or self.base_id != self.saved_base_id)

    def _update_hint(self):
        """Bottom strip: what to do next, buttons to do it, and the save state."""
        k = "<span style='color:#f5c542'><b>%s</b></span>"
        cancel = ("Cancel  (Esc)", self.on_clear, False, "Discard the picks / preview")
        if self.mesh is None:
            t = "<b>Start:</b> open an STL, PLY or OBJ file."
            b = [("Open...  (Ctrl+O)", self.on_open, True, None)]
        elif self.plane is not None:
            t = (k % "Preview only - not applied yet." + " Yellow = the plane, arrow = the new +Z"
                 " (the part ends up on the arrow side). Press " + k % "Level" + " to apply it.")
            b = [("✔  Level on this plane  (Enter)", self.on_apply, True,
                  "Rotate and move the part so this plane becomes Z=0"),
                 ("Flip", self.on_flip, False, "Swap which side the part ends up on (Ctrl+F)"),
                 ("Refine", self.on_refine, False,
                  "Least-squares fit to the whole face for better accuracy (Ctrl+E)"),
                 ("Flatten face...", self.on_flatten, False,
                  "Make the rough scanned face perfectly flat on this plane (Ctrl+G)")]
            if np.hypot(*self.plane[0][:2]) > 0.9:  # a side face: offer axis alignment
                b += [("Align face to X", lambda: self.on_align_axis("X"), False, None),
                      ("Align face to Y", lambda: self.on_align_axis("Y"), False, None)]
            b.append(cancel)
        elif len(self.picks) == 0:
            t = ("<b>Pick points:</b> " + k % "right-click on the model"
                 + " (or hover and press P). &nbsp;3 points = a plane to level on (or a circle"
                 " to measure) &nbsp;·&nbsp; 2 points = an edge to align, or a distance.")
            b = [("Find plane automatically", self.on_ransac, False,
                  "Find the largest flat area; press again for the next one (Ctrl+R)"),
                 ("Check mesh", self.on_check, False,
                  "Holes, loose pieces and other problems (Ctrl+I)")]
        elif len(self.picks) == 1:
            t = "<b>P1 picked.</b> Right-click P2 for an edge or distance, or two more for a plane."
            b = [("Put P1 at origin", self.on_p1_origin, False, None), cancel]
        else:
            d = np.linalg.norm(self.picks[1] - self.picks[0])
            t = (f"<b>P1-P2 = {d:.4f}.</b> Choose what to do with it, or right-click P3"
                 " for a plane.")
            b = [("Scale to distance...", self.on_scale_distance, False,
                  "Type what P1-P2 should measure; the part scales to match (Ctrl+K)"),
                 ("Align edge to X", lambda: self.on_align_axis("X"), False, "Ctrl+1"),
                 ("Align edge to Y", lambda: self.on_align_axis("Y"), False, "Ctrl+2"),
                 cancel]
        self.hint_label.setText(t)
        self._set_buttons(b)

        dirty = self._dirty()
        steps = len(self.history) if self.history is not None else 0
        if self.mesh is None:
            self.save_label.setText("")
        elif dirty:
            self.save_label.setText("<span style='color:#ffb74d'>● Changes applied, not"
                                    " saved</span>")
        elif steps:
            self.save_label.setText("<span style='color:#81c784'>✔ Saved</span>")
        else:
            self.save_label.setText("<span style='color:#9a9da3'>No changes yet</span>")
        self.save_btn.setEnabled(dirty)
        if self.mesh is not None:
            self.setWindowTitle(f"{APP_NAME} - {Path(self.path).name}{' *' if dirty else ''}")

    def _on_enter(self):
        if self.mesh is not None and self.plane is not None:
            self.on_apply()

    # =====================================================================================
    # Menus
    # =====================================================================================

    def _act(self, menu, text, slot, shortcut=None, checkable=False, tip=None):
        a = QtGui.QAction(text, self) if hasattr(QtGui, "QAction") else \
            QtWidgets.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        if tip:
            a.setToolTip(tip)
        a.setCheckable(checkable)
        if checkable:
            a.toggled.connect(slot)
        else:
            a.triggered.connect(lambda _=False: slot())
        menu.addAction(a)
        return a

    def _menu(self, title):
        m = self.menuBar().addMenu(title)
        m.setToolTipsVisible(True)
        return m

    def _build_menus(self):
        m = self._menu("&File")
        self._act(m, "&Open...", self.on_open, "Ctrl+O")
        self.recent = RecentFiles(self.settings)
        self.recent.attach(m.addMenu("Open &recent"), self.open_path)
        self._act(m, "&Save", self.on_save, "Ctrl+S",
                  tip="Writes <name>_aligned.stl and <name>_aligned_matrix.txt")
        self._act(m, "Save &As...", self.on_save_as, "Ctrl+Shift+S")
        m.addSeparator()
        self._act(m, "&Quit", self.close, "Ctrl+Q")

        m = self._menu("&Edit")
        self._act(m, "&Undo", self.on_undo, "Ctrl+Z")
        self._act(m, "&Reset to original", self.on_reset)
        m.addSeparator()
        self._act(m, "&Clear picks", self.on_clear, "Esc")
        self._act(m, "Copy &measurements", self.on_copy_measurements, "Ctrl+Shift+C",
                  tip="Coordinates, distance, angle and circle for the picked points")

        m = self._menu("&Plane")
        self._act(m, "Find plane (&RANSAC) - repeat for next", self.on_ransac, "Ctrl+R",
                  tip="Auto-find the largest flat area; run again for the next-largest")
        self._act(m, "R&efine fit to nearby surface", self.on_refine, "Ctrl+E",
                  tip="Least-squares fit to every vertex near the plane - more accurate")
        self._act(m, "&Flip normal", self.on_flip, "Ctrl+F",
                  tip="Swap which side of the plane the part ends up on")
        self._act(m, "Fla&tten face onto plane...", self.on_flatten, "Ctrl+G",
                  tip="Snap a rough scanned face perfectly flat onto the current plane")
        m.addSeparator()
        self._act(m, "&Level on plane", self.on_apply, "Ctrl+L", tip="Make the current plane Z=0")
        self.datum_action = self._act(
            m, "&Datum mode (P1 = origin, P1->P2 = +X)", self.on_datum, checkable=True,
            tip="When levelling on 3 picked points, also fix the origin and X direction")
        m.addSeparator()
        self.tol_action = self._act(m, "Plane &tolerance...", self.on_set_tol, "Ctrl+T",
                                    tip="How close (model units) a vertex must be to count as"
                                        " on the plane. Raise it for noisy scans.")

        m = self._menu("&Align")
        self._act(m, "Edge/face parallel to &X", lambda: self.on_align_axis("X"), "Ctrl+1",
                  tip="Use 2 picks along an edge, or a plane on a side face")
        self._act(m, "Edge/face parallel to &Y", lambda: self.on_align_axis("Y"), "Ctrl+2",
                  tip="Use 2 picks along an edge, or a plane on a side face")
        self._act(m, "Rotate &90 deg about Z", self.on_rot90, "Ctrl+3")

        m = self._menu("&Origin")
        self._act(m, "Center of extents - &XY (keep Z=0)", lambda: self.on_center("xy"), "Ctrl+4")
        self._act(m, "Center of extents - XY&Z", lambda: self.on_center("xyz"), "Ctrl+5")
        self._act(m, "Put &P1 at origin", self.on_p1_origin)
        self._act(m, "Put &circle centre (P1-P3) at origin - XY", self.on_circle_origin,
                  tip="Pick 3 points round a hole or boss; its centre goes to X=0, Y=0 and"
                      " Z is left alone")

        m = self._menu("&Scale")
        self._act(m, "Set &distance P1-P2...", self.on_scale_distance, "Ctrl+K",
                  tip="Pick 2 points, then type what that distance should be")
        self._act(m, "Scale by &factor...", self.on_scale_factor)
        m.addSeparator()
        self._act(m, "&Inches -> mm (x25.4)", lambda: self._scale(25.4, "inches -> mm"))
        self._act(m, "&mm -> inches (/25.4)", lambda: self._scale(1 / 25.4, "mm -> inches"))

        m = self._menu("&Mesh")
        self._act(m, "&Check mesh...", self.on_check, "Ctrl+I",
                  tip="Watertight? Holes, loose pieces, non-manifold edges, flipped triangles")
        self.problems_action = self._act(m, "Show &problems in view", self.on_show_problems,
                                         checkable=True,
                                         tip="Mark holes and non-manifold edges on the model")
        m.addSeparator()
        self._act(m, "Remove small &pieces...", self.on_remove_pieces,
                  tip="Delete loose bits of scanner debris")
        self._act(m, "&Fill holes...", self.on_fill_holes,
                  tip="Close small holes so the mesh is watertight")
        m.addSeparator()
        self._act(m, "&Reduce file size...", self.on_reduce, "Ctrl+D",
                  tip="Decimate the mesh to a target STL file size, keeping the shape")

        m = self._menu("&View")
        self._act(m, "&Fit to window", self._fit, "Ctrl+0")
        self._act(m, "&Top (looking down Z)", lambda: self._view(self.p.view_xy))
        self._act(m, "&Front (looking along Y)", lambda: self._view(self.p.view_xz))
        self._act(m, "&Right (looking along X)", lambda: self._view(self.p.view_yz))
        self._act(m, "&Isometric", lambda: self._view(self.p.view_isometric))
        m.addSeparator()
        self._act(m, "3D &mouse settings...", lambda: self.spacemouse.show_settings())
        m.addSeparator()
        self.dev_action = self._act(m, "&Deviation map", self.on_deviation, "Ctrl+Shift+D",
                                    checkable=True,
                                    tip="Colour the part by how far each point has moved from"
                                        " the original scan")
        m.addSeparator()
        self._act(m, "Model &colour...", self.on_model_color)
        self._act(m, "Reset model colour", lambda: self._set_model_color(DEFAULT_MODEL_COLOR))

        m = self._menu("&Help")
        self._act(m, "&Quick start", lambda: self._info_box("Quick start", QUICK_START), "F1")
        self._act(m, "Mouse && &keyboard controls",
                  lambda: self._info_box("Controls", CONTROLS))
        m.addSeparator()
        self._act(m, f"&About {APP_NAME}", self.on_about)

    def _info_box(self, title, html):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} - {title}")
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(html)
        box.setStandardButtons(QtWidgets.QMessageBox.Ok)
        box.exec_() if hasattr(box, "exec_") else box.exec()

    def on_about(self):
        from qtpy import API_NAME, QT_VERSION

        vtk_version = ".".join(map(str, pv.vtk_version_info))
        html = (f"<h2>{APP_NAME} {__version__}</h2>{ABOUT_BODY}"
                f"<p><a href='{APP_URL}'>{APP_URL.split('//')[1]}</a></p>"
                f"<p style='color:gray'>Python {platform.python_version()} &nbsp;·&nbsp; "
                f"PyVista {pv.__version__} &nbsp;·&nbsp; VTK {vtk_version}"
                f" &nbsp;·&nbsp; {API_NAME} / Qt {QT_VERSION} &nbsp;·&nbsp;"
                f" NumPy {np.__version__}</p>")
        QtWidgets.QMessageBox.about(self, f"About {APP_NAME}", html)

    # =====================================================================================
    # Loading, state, drawing
    # =====================================================================================

    def load(self, path):
        mesh = read_mesh(path)
        if self.history is not None:
            self.history.close()
        self.history = History()
        self.path = path
        self.base, self.base_id = mesh, History.ORIGINAL
        self.mesh = mesh.copy()
        self.diag = self.mesh.length
        self.M_total = np.eye(4)
        self.saved_M, self.saved_base_id = np.eye(4), self.base_id
        self.picks, self.plane, self.plane_source = [], None, ""
        self.ransac_excluded, self._faces, self._report = None, None, None
        self.dev_on = False
        self.dev_action.blockSignals(True)
        self.dev_action.setChecked(False)
        self.dev_action.blockSignals(False)
        self.problems_action.blockSignals(True)
        self.problems_action.setChecked(False)
        self.problems_action.blockSignals(False)
        self._set_tol(self.diag * 0.003)

        self.p.clear()
        self.p.enable_lightkit()  # clear() also removes the default lights
        self.p.add_axes(viewport=(0.9, 0.0, 1.0, 0.12))
        self._show_mesh()
        self.p.reset_camera()
        self.status("Loaded.")

    def _need_mesh(self):
        if self.mesh is None:
            self.status("Open a file first (Ctrl+O).")
            return True
        return False

    def _orient(self, n, c):
        if self._faces is None:
            self._faces = face_data(self.mesh)
        return orient_normal(n, c, self.mesh, max(self.tol, self.diag * 0.002), self._faces)

    def status(self, msg):
        if self.mesh is not None:
            bb = self.mesh.bounds
            info = (f"{Path(self.path).name}   {self.mesh.n_cells:,} triangles"
                    f" ({stl_mb(self.mesh.n_cells):.1f} MB as STL)   "
                    f"size {bb[1] - bb[0]:.4g} x {bb[3] - bb[2]:.4g} x {bb[5] - bb[4]:.4g}")
        else:
            info = "No file loaded"
        self.p.add_text(f"{info}\n{msg}", position="upper_left", font_size=10,
                        color="white", name="status", render=False)
        if hasattr(self, "hint_label"):
            self._update_hint()
        self.p.render()

    def _view(self, fn):
        fn()
        self.p.render()

    def _fit(self):
        self.p.reset_camera()
        self.p.render()

    def _show_mesh(self):
        """(Re)draw the model, coloured by deviation when the map is on."""
        if self.dev_on and "deviation" in self.mesh.point_data:
            d = np.asarray(self.mesh.point_data["deviation"])
            lim = float(np.percentile(np.abs(d), 99)) if d.size else 0.0
            lim = max(lim, self.diag * 1e-6)
            self.mesh_actor = self.p.add_mesh(
                self.mesh, scalars="deviation", cmap="coolwarm", clim=(-lim, lim),
                specular=0.2, name="mesh", reset_camera=False, render=False,
                scalar_bar_args={"title": "Deviation from original\n", "fmt": "%.3g",
                                 "vertical": True, "position_x": 0.88, "position_y": 0.2,
                                 "height": 0.6, "color": "white", "title_font_size": 14,
                                 "label_font_size": 12, "n_labels": 5})
        else:
            try:
                self.p.remove_scalar_bar(render=False)
            except Exception:
                pass
            self.mesh_actor = self.p.add_mesh(self.mesh, color=self.model_color, specular=0.3,
                                              name="mesh", reset_camera=False, render=False, scalars=None)

    def _clear_overlays(self):
        for name in ("plane", "normal", "inliers", "picklabels", "measure", "circle",
                     "preview", "preview_pts"):
            self.p.remove_actor(name, render=False)
        for i in range(3):
            self.p.remove_actor(f"pick{i}", render=False)

    def _draw_picks(self):
        r = self.diag * 0.006
        for i, pt in enumerate(self.picks):
            self.p.add_mesh(pv.Sphere(radius=r, center=pt), color=PICK_COLORS[i],
                            name=f"pick{i}", pickable=False, reset_camera=False, render=False)
        if self.picks:
            self.p.add_point_labels(
                np.array(self.picks), [f"P{i + 1}" for i in range(len(self.picks))],
                font_size=14, text_color="white", shape_opacity=0.5, name="picklabels",
                always_visible=True, show_points=False, pickable=False, reset_camera=False, render=False)
        if len(self.picks) >= 2:
            self.p.add_mesh(pv.Line(self.picks[0], self.picks[1]), color="#ffffff",
                            line_width=2, name="measure", pickable=False, reset_camera=False, render=False)
        self.p.remove_actor("circle", render=False)
        if len(self.picks) == 3:
            try:
                cen, rad, nrm = circle_from_points(*self.picks)
                if rad < self.diag:
                    self.p.add_mesh(pv.lines_from_points(circle_polyline(cen, rad, nrm)),
                                    color="#4dd0e1", line_width=2, name="circle",
                                    pickable=False, reset_camera=False, render=False)
            except ValueError:
                pass

    def _draw_plane(self, inlier_pts=None):
        n, c = self.plane
        size = self.diag * 0.7
        self.p.add_mesh(pv.Plane(center=c, direction=n, i_size=size, j_size=size),
                        color="#f5c542", opacity=0.35, name="plane", pickable=False,
                        reset_camera=False, render=False)
        self.p.add_mesh(pv.Arrow(start=c, direction=n, scale=self.diag * 0.25),
                        color="#f5c542", name="normal", pickable=False, reset_camera=False, render=False)
        if inlier_pts is not None and len(inlier_pts):
            if len(inlier_pts) > 60000:
                inlier_pts = inlier_pts[
                    np.random.default_rng(0).choice(len(inlier_pts), 60000, False)]
            self.p.add_mesh(pv.PolyData(inlier_pts), color="#33d17a", point_size=3,
                            name="inliers", pickable=False, reset_camera=False, render=False)
        else:
            self.p.remove_actor("inliers", render=False)

    def _draw_ground(self):
        bb = self.mesh.bounds
        span = max(bb[1] - bb[0], bb[3] - bb[2]) * 1.3
        cx, cy = (bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2
        grid = pv.Plane(center=(cx, cy, 0), direction=(0, 0, 1), i_size=span, j_size=span,
                        i_resolution=20, j_resolution=20)
        self.p.add_mesh(grid, style="wireframe", color="#8a8f99", opacity=0.5,
                        name="ground", pickable=False, reset_camera=False, render=False)
        L = self.mesh.length * 0.12
        for ax, vec, col in (("x", (L, 0, 0), "#ff5555"), ("y", (0, L, 0), "#55dd55"),
                             ("z", (0, 0, L), "#5599ff")):
            self.p.add_mesh(pv.Line((0, 0, 0), vec), color=col, line_width=5,
                            name=f"origin_{ax}", pickable=False, reset_camera=False, render=False)

    def _remove_ground(self):
        for name in GROUND_ACTORS:
            self.p.remove_actor(name, render=False)

    def _plane_summary(self):
        n, c = self.plane
        near = np.abs((self.mesh.points - c) @ n) <= self.tol
        return (f"{self.plane_source}: tilt from horizontal {tilt_degrees(n):.3f} deg, "
                f"{near.sum():,} vertices within tol.\n"
                "Arrow = new +Z: the part will sit on the arrow side (Ctrl+F to flip).")

    # =====================================================================================
    # Changing the mesh (everything goes through these, so undo always works)
    # =====================================================================================

    def _reset_selection(self):
        self.picks, self.plane, self.ransac_excluded, self._faces = [], None, None, None
        self._clear_overlays()

    def _apply(self, M, reset_view=False, label=""):
        """Apply a transform to the displayed mesh and remember it."""
        self.history.push(self.M_total, self.base_id, label)
        self.mesh.transform(M, inplace=True)  # keeps per-vertex data, e.g. the deviation map
        self.M_total = M @ self.M_total
        self.diag = self.mesh.length
        if not np.isclose(abs(np.linalg.det(M[:3, :3])), 1.0):
            self._report = None  # scaled: hole sizes etc. changed (moves don't change them)
        self._reset_selection()
        self._refresh_problems()
        self._draw_ground()
        if reset_view:
            self.p.reset_camera()
            self.p.view_isometric()

    def _replace_shape(self, new_display_mesh, label):
        """
        A step changed the mesh shape. `new_display_mesh` is in displayed coordinates;
        convert it back into base coordinates so the saved matrix stays correct.
        The old base goes to disk for undo, so it doesn't stay in memory.
        """
        base = new_display_mesh.copy()
        if "deviation" in base.point_data:
            del base.point_data["deviation"]
        base.points = apply_to_points(np.linalg.inv(self.M_total), new_display_mesh.points)
        new_id = self.history.push_new_base(self.M_total, self.base_id, self.base, label)
        self.base, self.base_id = base, new_id
        self._rebuild_display()

    def _rebuild_display(self):
        self.mesh = self.base.transform(self.M_total, inplace=False)
        self.diag = self.mesh.length
        self._report = None
        self._reset_selection()
        self._show_mesh()
        if self.dev_on:
            self._compute_deviation(quiet=True)
        self._refresh_problems()
        if len(self.history):
            self._draw_ground()
        else:
            self._remove_ground()

    def _pivot(self):
        """Scale/rotate about the XY center of the part at Z=0 so a levelled base stays put."""
        bb = self.mesh.bounds
        return np.array([(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, 0.0])

    # =====================================================================================
    # Picking, measuring and planes
    # =====================================================================================

    def on_pick(self, point):
        if point is None or self.mesh is None:
            return
        if len(self.picks) == 3:
            self.picks, self.plane = [], None
            self._clear_overlays()
        self.picks.append(np.asarray(point, float))
        self._draw_picks()
        if len(self.picks) < 3:
            return self.status("\n".join(describe(self.picks, self.plane)))
        meas = describe(self.picks)[3:]
        try:
            n, c = plane_from_points(*self.picks)
        except ValueError as e:
            return self.status(str(e))
        self.plane, self.plane_source = (self._orient(n, c), c), "3-point plane"
        self._draw_plane()
        self.status(self._plane_summary() + ("\n" + "\n".join(meas) if meas else ""))

    def on_copy_measurements(self):
        if not self.picks:
            return self.status("Pick 1-3 points first; their measurements are copied.")
        text = "\n".join(describe(self.picks, self.plane if len(self.picks) < 3 else None))
        QtWidgets.QApplication.clipboard().setText(text)
        self.status("Copied to clipboard:\n" + text)

    def on_clear(self):
        if self._need_mesh():
            return
        self.picks, self.plane = [], None
        self._clear_overlays()
        self.status("Cleared. Pick points, or Plane > Find plane.")

    def on_flip(self):
        if self.mesh is None or self.plane is None:
            return self.status("No plane yet.")
        n, c = self.plane
        self.plane = (-n, c)
        self._draw_plane()
        self.status("Flipped. " + self._plane_summary())

    def on_ransac(self):
        if self._need_mesh():
            return
        pts = np.asarray(self.mesh.points)
        if self.ransac_excluded is None or len(self.ransac_excluded) != len(pts):
            self.ransac_excluded = np.zeros(len(pts), bool)
        avail = ~self.ransac_excluded
        if avail.sum() < 3:
            self.ransac_excluded[:] = False
            avail[:] = True
        res = self._task("Finding the largest flat area...",
                       lambda t: ransac_plane(pts[avail], self.tol))
        if res is None or res[2].sum() < 10:
            self.ransac_excluded[:] = False
            return self.status("No further plane found - cycled back. Run it again.")
        n, c, mask_sub = res
        idx = np.flatnonzero(avail)[mask_sub]
        self.ransac_excluded[idx] = True
        self.picks = []
        self._clear_overlays()
        self.plane, self.plane_source = (self._orient(n, c), c), "Found plane"
        self._draw_plane(pts[idx])
        rms = fit_plane_lsq(pts[idx])[2]
        self.status(self._plane_summary() + f"  RMS {rms:.4g}"
                    "\nGreen = supporting vertices. Ctrl+R again for the next-largest plane.")

    def on_refine(self):
        if self.mesh is None or self.plane is None:
            return self.status("No plane yet.")
        n0, c0 = self.plane
        pts = np.asarray(self.mesh.points)
        near = np.abs((pts - c0) @ n0) <= self.tol
        if near.sum() < 3:
            return self.status("Too few vertices within tolerance - raise it (Plane > Plane"
                               " tolerance, Ctrl+T).")
        sel = pts[near]
        if self.picks:
            radius = max(np.linalg.norm(p - c0) for p in self.picks) * 1.5 + self.tol
            local = sel[np.linalg.norm(sel - c0, axis=1) <= radius]
            if len(local) >= 3:
                sel = local
        n, c, rms = fit_plane_lsq(sel)
        if n @ n0 < 0:
            n = -n
        change = np.degrees(np.arccos(np.clip(n @ n0, -1, 1)))
        self.plane, self.plane_source = (n, c), "Refined plane"
        self._draw_plane(sel)
        self.status(self._plane_summary() + f"\nRefit on {len(sel):,} vertices, RMS {rms:.4g},"
                    f" normal moved {change:.3f} deg.")

    def on_datum(self, state):
        self.status(f"Datum mode {'ON: P1 -> origin, P1->P2 -> +X' if state else 'OFF'}"
                    " (applies when levelling a 3-point plane).")

    def _set_tol(self, value):
        self.tol = float(value)
        self.tol_action.setText(f"Plane &tolerance... (now {self.tol:.4g})")

    def on_set_tol(self):
        if self._need_mesh():
            return
        val, ok = QtWidgets.QInputDialog.getDouble(
            self, "Plane tolerance",
            "How close (model units) a vertex must be to count as on the plane.\n"
            f"Default for this part: {self.diag * 0.003:.4g}. Raise it for noisy scans.",
            self.tol, self.diag * 1e-6, self.diag, 4)
        if ok and val > 0:
            self._set_tol(val)
            self.status(f"Plane tolerance set to {val:.4g}.")

    def on_apply(self):
        if self.mesh is None or self.plane is None:
            return self.status("No plane yet - pick 3 points or use Find plane.")
        n, c = self.plane
        datum = None
        if self.datum_action.isChecked() and len(self.picks) == 3:
            datum = (self.picks[0], self.picks[1])
        tilt = tilt_degrees(n)
        self._apply(leveling_transform(n, c, datum), reset_view=True, label="Level")
        self.status(f"Levelled: corrected {tilt:.3f} deg of tilt{' with datum' if datum else ''}."
                    " Plane is now Z=0.\nNext: align an edge or side face to X/Y, center,"
                    " or scale.")

    # =====================================================================================
    # Align, origin, scale
    # =====================================================================================

    def on_align_axis(self, axis):
        if self._need_mesh():
            return
        if self.plane is not None:
            n = self.plane[0]
            if np.hypot(n[0], n[1]) < 0.17:
                return self.status("That face is (nearly) horizontal, so it can't set a"
                                   " direction. Use a side face, or 2 points along an edge.")
            note = (f"  (face is {90 - tilt_degrees(n):.1f} deg off vertical; only its heading"
                    " was used)") if abs(n[2]) > 0.26 else ""
            direction, what = np.array([n[1], -n[0], 0.0]), "Face"
        elif len(self.picks) == 2:
            direction = self.picks[1] - self.picks[0]
            if np.hypot(direction[0], direction[1]) < self.diag * 1e-4:
                return self.status("P1 and P2 are stacked vertically - pick along a"
                                   " horizontal edge.")
            note, what = "", "Edge P1->P2"
        else:
            return self.status(f"To align to {axis}: pick 2 points along an edge, or make a"
                               " plane on a side face (3 picks / Find plane).")
        M, ang = yaw_transform(direction, axis, self._pivot())
        self._apply(M, label=f"Align to {axis}")
        self.status(f"{what} is now parallel to {axis} (rotated {ang:+.3f} deg about Z).{note}")

    def on_rot90(self):
        if self._need_mesh():
            return
        self._apply(rotate_z_transform(90, self._pivot()), label="Rotate 90")
        self.status("Rotated 90 deg about Z.")

    def on_center(self, mode):
        if self._need_mesh():
            return
        M = centering_transform(self.mesh.bounds, mode)
        t = M[:3, 3] + 0.0
        self._apply(M, label="Centre")
        where = ("center of extents is at 0,0,0" if mode == "xyz"
                 else "XY center of extents is at 0,0 (Z unchanged)")
        self.status(f"Moved by ({t[0]:.4g}, {t[1]:.4g}, {t[2]:.4g}): {where}.")

    def on_p1_origin(self):
        if self._need_mesh():
            return
        if not self.picks:
            return self.status("Pick a point first.")
        self._apply(translation(-self.picks[0]), label="P1 to origin")
        self.status("P1 is now at 0,0,0.")

    def on_circle_origin(self):
        if self._need_mesh():
            return
        if len(self.picks) != 3:
            return self.status("Pick 3 points round the edge of a hole or boss first.")
        try:
            cen, r, _ = circle_from_points(*self.picks)
        except ValueError as e:
            return self.status(str(e))
        self._apply(translation([-cen[0], -cen[1], 0.0]), label="Circle centre to origin")
        self.status(f"Circle centre (diameter {2 * r:.4f}) is now at X=0, Y=0. Z unchanged.")

    def _scale(self, factor, label):
        if self._need_mesh():
            return
        self._apply(scale_transform(factor, self._pivot()), label="Scale")
        self.p.reset_camera()
        self.status(f"Scaled x{factor:.6g} ({label}). Scaled about the part's XY center at Z=0,"
                    " so a levelled base stays on Z=0.")

    def on_scale_distance(self):
        if self._need_mesh():
            return
        if len(self.picks) < 2:
            return self.status("Pick 2 points first (right-click or P), then Scale > Set"
                               " distance (Ctrl+K).")
        cur = float(np.linalg.norm(self.picks[1] - self.picks[0]))
        if cur <= 0:
            return self.status("P1 and P2 are the same point.")
        val, ok = QtWidgets.QInputDialog.getDouble(
            self, "Scale to distance",
            f"Current P1-P2 distance: {cur:.4f}\nNew distance:", cur, 1e-9, 1e9, 4)
        if ok and val > 0:
            self._scale(val / cur, f"P1-P2 {cur:.4f} -> {val:.4f}")

    def on_scale_factor(self):
        if self._need_mesh():
            return
        val, ok = QtWidgets.QInputDialog.getDouble(
            self, "Scale by factor", "Uniform scale factor:", 1.0, 1e-9, 1e9, 6)
        if ok and val > 0 and val != 1.0:
            self._scale(val, "by factor")

    # =====================================================================================
    # Flatten
    # =====================================================================================

    def on_flatten(self):
        if self.mesh is None or self.plane is None:
            return self.status("Flatten needs a plane: pick 3 points on the face or use"
                               " Find plane, then Refine (recommended), then Flatten.")
        n, c = self.plane
        default = suggest_flatten_depth(self.mesh.points, n, c, self.tol)
        res = dialogs.ask_flatten(self, default, self.diag)
        if res is None:
            return
        depth, blend, only = res
        plane, source, picks = self.plane, self.plane_source, list(self.picks)
        mesh = self.mesh

        def work(task):
            return flatten_to_plane(mesh, n, c, depth, blend, seed_points=picks or None,
                                    whole_plane=not only)
        new_pts, snapped, eased = self._task("Flattening the face...", work)
        new = self.mesh.copy()
        new.points = new_pts
        self._replace_shape(new, "Flatten")
        # Points only moved along the normal, so the plane is still valid: keep it shown.
        self.plane, self.plane_source, self.picks = plane, source, picks
        self._draw_picks()
        self._draw_plane()
        self.status(f"Flattened: {snapped:,} vertices snapped onto the plane, {eased:,} eased"
                    f" in (depth {depth:.3g}, blend {blend:.3g}).\nThe plane is still"
                    " selected - press Enter to level the part on it. Ctrl+Z to undo.")

    # =====================================================================================
    # Mesh check and repairs
    # =====================================================================================

    def _task(self, label, fn, cancellable=False):
        """Background work with a progress dialog; the 3D view doesn't redraw meanwhile."""
        return run_task(self, label, fn, cancellable=cancellable, freeze=self.p.interactor)

    def _get_report(self):
        if self._report is None:
            mesh = self.mesh
            self._report = self._task("Checking the mesh...", lambda t: mesh_report(mesh))
        return self._report

    def on_check(self):
        if self._need_mesh():
            return
        r = self._get_report()
        if not self.problems_action.isChecked() and (r["holes"] or r["nonmanifold_edges"]):
            self.problems_action.setChecked(True)  # draws the markers
        choice = dialogs.show_report(self, r)
        if choice == "pieces":
            self.on_remove_pieces()
        elif choice == "holes":
            self.on_fill_holes()

    def on_show_problems(self, state):
        if self.mesh is None:
            return
        self._refresh_problems()
        if state:
            r = self._report
            if r is not None:
                n = len(r["holes"]) + (1 if r["nonmanifold_edges"] else 0)
                self.status("Problem labels: red = holes (with their size), purple = non-manifold edges."
                            if n else "No holes or non-manifold edges to show.")
        else:
            self.status("Problem markers hidden.")

    def _refresh_problems(self):
        for name in ("problem_lines", "problem_holes", "problem_nm"):
            self.p.remove_actor(name, render=False)
        if not self.problems_action.isChecked() or self.mesh is None:
            return
        r = self._get_report()
        pts = np.asarray(self.mesh.points)
        e = r["_edges"]
        if len(e["boundary_edges"]):
            lines = np.c_[np.full(len(e["boundary_edges"]), 2), e["boundary_edges"]].ravel()
            self.p.add_mesh(pv.PolyData(pts, lines=lines), color="#ff3b3b", line_width=3,
                            name="problem_lines", pickable=False, reset_camera=False, render=False)
            # Scan holes are often far too small to see (and may be round the back), so
            # label each one; labels are drawn on top of the model.
            holes = r["holes"][:60]
            self._label_points("problem_holes", [pts[h["ids"]].mean(0) for h in holes],
                               [f"hole {h['size']:.2g}" for h in holes], "#c62828")
        if len(e["nonmanifold_edges"]):
            mids = pts[e["nonmanifold_edges"][:40]].mean(axis=1)
            self._label_points("problem_nm", mids, ["non-manifold"] * len(mids), "#8e24aa")

    def _label_points(self, name, points, labels, color):
        self.p.add_point_labels(np.asarray(points, float), list(labels), name=name,
                                font_size=11, text_color="white", shape_color=color,
                                shape_opacity=0.85, point_color=color, point_size=10,
                                render_points_as_spheres=True, always_visible=True,
                                show_points=True, pickable=False, reset_camera=False,
                                render=False)

    def on_remove_pieces(self):
        if self._need_mesh():
            return
        mesh = self.mesh
        labels, counts = self._task("Finding separate pieces...",
                                  lambda t: piece_labels(mesh))
        if len(counts) < 2:
            return self.status("The mesh is a single piece - nothing to remove.")

        def preview(frac, largest_only):
            drop = small_piece_mask(labels, counts, frac, largest_only)
            self.p.remove_actor("preview", render=False)
            if drop.any():
                self.p.add_mesh(submesh(mesh, drop), color="#ff3b3b", name="preview",
                                pickable=False, reset_camera=False, render=False)
            self.p.render()
            return (len(np.unique(labels[drop])) if drop.any() else 0), int(drop.sum())

        res = dialogs.ask_pieces(self, counts.tolist(), preview)
        self.p.remove_actor("preview", render=False)
        if res is None:
            self.p.render()
            return
        frac, largest_only = res
        drop = small_piece_mask(labels, counts, frac, largest_only)
        if not drop.any():
            return self.status("Nothing removed at that setting.")
        n_pieces = len(np.unique(labels[drop]))
        self._replace_shape(submesh(mesh, ~drop), "Remove small pieces")
        self.status(f"Removed {n_pieces} small piece(s), {int(drop.sum()):,} triangles."
                    "  Ctrl+Z to undo.")

    def on_fill_holes(self):
        if self._need_mesh():
            return
        r = self._get_report()
        if not r["holes"]:
            return self.status("No holes - the mesh has no open edges.")
        mesh, fixed_note = self.mesh, ""
        if needs_fixing(r):
            # Non-manifold edges, flipped and zero-area triangles leave hole outlines that
            # can't be closed properly, so clear those up first (part of the same undo).
            mesh, removed, flipped = self._task("Fixing damaged triangles...",
                                                lambda t: fix_damage(self.mesh))
            r = self._task("Checking the mesh...", lambda t: mesh_report(mesh))
            bits = ([f"removed {removed:,} damaged triangle(s)"] if removed else []) + (
                [f"turned {flipped:,} flipped triangle(s) round"] if flipped else [])
            fixed_note = (" and ".join(bits) + " first.").capitalize() if bits else ""
        loops = r["holes"]
        if not loops:
            self._replace_shape(mesh, "Fix damaged triangles")
            return self.status(fixed_note + "  No holes left.  Ctrl+Z to undo.")
        pts = np.asarray(mesh.points)
        centers = np.array([pts[lp["ids"]].mean(0) for lp in loops])
        sizes = np.array([lp["size"] for lp in loops])

        def preview(limit):
            fill = sizes <= limit
            for nm in ("preview_pts", "preview_open"):
                self.p.remove_actor(nm, render=False)
            if fill.any():
                self._label_points("preview_pts", centers[fill][:60],
                                   [f"fill {s:.2g}" for s in sizes[fill][:60]], "#2e7d32")
            if (~fill).any():
                self._label_points("preview_open", centers[~fill][:60],
                                   [f"open {s:.2g}" for s in sizes[~fill][:60]], "#c62828")
            self.p.render()
            return int(fill.sum())

        limit = dialogs.ask_holes(self, loops, self.diag, preview, fixed_note)
        for nm in ("preview_pts", "preview_open"):
            self.p.remove_actor(nm, render=False)
        if limit is None:
            self.p.render()
            return
        new, filled, left = self._task("Filling holes...", lambda t: fill_holes(mesh, limit))
        if not filled:
            if mesh is not self.mesh:
                self._replace_shape(mesh, "Fix damaged triangles")
                return self.status(fixed_note + "  No holes were small enough to fill at"
                                   " that size.  Ctrl+Z to undo.")
            return self.status("No holes were small enough to fill at that size.")
        self._replace_shape(new, "Fill holes")
        rep = self._get_report()
        tail = (" The mesh is now watertight." if rep["watertight"]
                else f" {left} hole(s) left open." if left else "")
        self.status((fixed_note + "  " if fixed_note else "")
                    + f"Filled {filled} hole(s).{tail}  Ctrl+Z to undo.")

    # =====================================================================================
    # Reduce
    # =====================================================================================

    def on_reduce(self):
        if self._need_mesh():
            return
        cur = self.mesh.n_cells
        try:
            on_disk = Path(self.path).stat().st_size / MB
        except OSError:
            on_disk = None
        ml_ok = meshlab_available()
        res = dialogs.ask_reduce(self, cur, on_disk,
                                 float(self.settings.value("reduce_mb", 10.0)), ml_ok,
                                 self.settings.value("reduce_method", "meshlab") == "meshlab")
        if res is None:
            return
        mb, keep_edges, method = res
        self.settings.setValue("reduce_mb", mb)
        if ml_ok:
            self.settings.setValue("reduce_method", method)
        target = triangles_for_mb(mb)
        if target >= cur:
            return self.status(f"Already {stl_mb(cur):.1f} MB - nothing to reduce.")
        self._run_reduce(target, keep_edges, method)

    def _run_reduce(self, target, keep_edges=True, method="vtk"):
        """
        Reduce in a separate process (both methods): the window stays responsive and
        Cancel always works, however long it takes.
        """
        import pyvista as pv

        mesh = self.mesh
        d = self.history._dir
        src, dst = d / "reduce_in.npz", d / "reduce_out.npz"
        dst.unlink(missing_ok=True)
        np.savez(src, points=np.asarray(mesh.points), faces=np.asarray(mesh.regular_faces))
        how = "keeping the mesh intact" if method == "meshlab" else "fast method"
        try:
            res = run_process(self, f"Reducing {mesh.n_cells:,} -> {target:,} triangles ({how})",
                              reduce_command(src, dst, target, method, keep_edges),
                              env=worker_env())
            if res is None:
                return self.status("Reduction cancelled - mesh unchanged.")
            code, err = res
            if code != 0 or not dst.exists():
                tail = "\n".join(err.strip().splitlines()[-8:])
                QtWidgets.QMessageBox.warning(
                    self, APP_NAME, f"The reduction failed (exit code {code}).\n\n{tail}"
                    + ("\n\nTry the Fast method instead." if method == "meshlab" else ""))
                return self.status("Reduction failed - mesh unchanged.")
            with np.load(dst) as z:
                reduced = pv.PolyData.from_regular_faces(
                    z["points"], np.asarray(z["faces"], dtype=np.int64))
                mean, p95, mx = (float(x) for x in z["dev"])
                damage = str(z["damage"])
        finally:
            for f in (src, dst):
                f.unlink(missing_ok=True)
        if reduced.n_cells == 0:
            return self.status("Reduction failed - mesh unchanged.")
        n_before = mesh.n_cells
        self._replace_shape(reduced, "Reduce")
        note = ""
        if damage:
            note = (f"\nThe fast method left {damage}.\nSlicers usually repair"
                    " these. For a clean result: Ctrl+Z, then reduce with MeshLab"
                    " (python -m pip install pymeshlab).")
        self.status(f"Reduced {n_before:,} -> {reduced.n_cells:,} triangles ({how}): "
                    f"{stl_mb(n_before):.1f} MB -> {stl_mb(reduced.n_cells):.1f} MB as STL.\n"
                    f"Surface moved: mean {mean:.4g}, 95% of points < {p95:.4g},"
                    f" max {mx:.4g} (model units).  Ctrl+Z to undo.{note}")

    # =====================================================================================
    # Deviation map
    # =====================================================================================

    def _original_in_view(self):
        """The mesh as loaded, moved by the current transform (so only shape changes show)."""
        orig = self.base if self.base_id == History.ORIGINAL else \
            self.history.load(History.ORIGINAL)
        return orig.transform(self.M_total, inplace=False)

    def _compute_deviation(self, quiet=False):
        if self.base_id == History.ORIGINAL:
            self.mesh.point_data["deviation"] = np.zeros(self.mesh.n_points)
            self._show_mesh()
            if not quiet:
                self.status("No shape changes yet - transforms (level, align, scale, move) don't"
                            " count. Flatten, reduce or repair to see differences.")
            return
        ref = self._original_in_view()
        mesh = self.mesh
        d = self._task("Measuring how far the surface has moved...",
                     lambda t: dev.vertex_deviation(ref, mesh, t), cancellable=True)
        if d is None:
            self.dev_action.setChecked(False)
            return
        self.mesh.point_data["deviation"] = d
        self._show_mesh()
        s = dev.summary(d)
        if not quiet:
            self.status(f"Deviation from the original scan: mean {s['mean']:.4g}, 95% of points"
                        f" < {s['p95']:.4g}, max {s['max']:.4g} (model units).\n"
                        f"Red = {dev.SIGN_NOTE.split(', ')[0]}; blue ="
                        f" {dev.SIGN_NOTE.split(', ')[1].split('= ')[1]}.")

    def on_deviation(self, state):
        if self.mesh is None:
            self.dev_action.setChecked(False)
            return
        self.dev_on = bool(state)
        if state:
            self._compute_deviation()
        else:
            self._show_mesh()
            self.status("Deviation map off.")

    def on_model_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.model_color), self, "Model colour")
        if c.isValid():
            self._set_model_color(c.name())

    def _set_model_color(self, color):
        self.model_color = color
        self.settings.setValue("model_color", color)
        if self.mesh is not None and not self.dev_on:
            self.mesh_actor.prop.color = color
            self.p.render()

    # =====================================================================================
    # File, undo, reset
    # =====================================================================================

    def _confirm_discard(self):
        """True if it's OK to throw away the current (unsaved) result."""
        if not self._dirty():
            return True
        r = QtWidgets.QMessageBox.question(
            self, APP_NAME, "The processed part hasn't been saved. Save it first?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard
            | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Save)
        if r == QtWidgets.QMessageBox.Save:
            self.on_save()
            return True
        return r == QtWidgets.QMessageBox.Discard

    def on_open(self):
        if not self._confirm_discard():
            return
        start = self.settings.value("last_dir", "")
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open mesh", start, MESH_FILTER)
        if f:
            self.settings.setValue("last_dir", str(Path(f).parent))
            self._load_checked(f)

    def open_path(self, path):
        """Open from the recent list or a drag and drop (asks first if there's unsaved work)."""
        if self._confirm_discard():
            self._load_checked(path)

    def _load_checked(self, path):
        try:
            self.load(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Could not open", str(e))
            return
        self.recent.add(path)

    def dragEnterEvent(self, event):
        if dropped_meshes(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = dropped_meshes(event)
        if files:
            event.acceptProposedAction()
            # Open after the drop has finished: loading inside the drop (seconds for a big
            # file) left the 3D view unresponsive on macOS.
            QtCore.QTimer.singleShot(0, lambda f=files[0]: self.open_path(f))

    def _write(self, stl):
        stl = Path(stl)
        mtx = stl.with_name(stl.stem + "_matrix.txt")
        save_stl(self.mesh, stl)
        save_matrix(mtx, self.M_total, self.path)
        self.saved_M, self.saved_base_id = self.M_total.copy(), self.base_id
        self.status(f"Saved {stl.name} and {mtx.name} in {stl.parent}")

    def on_save(self):
        if self._need_mesh():
            return
        self._write(output_paths(self.path, self.out)[0])

    def on_save_as(self):
        if self._need_mesh():
            return
        default = str(output_paths(self.path, self.out)[0])
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save STL", default, "STL (*.stl)")
        if f:
            self._write(f if f.lower().endswith(".stl") else f + ".stl")

    def on_undo(self):
        if self._need_mesh():
            return
        entry = self.history.pop()
        if entry is None:
            return self.status("Nothing to undo.")
        M, base_id, label = entry
        if base_id != self.base_id:
            self.base, self.base_id = self.history.load(base_id), base_id
            self.history.prune(self.base_id)
        self.M_total = M
        self._rebuild_display()
        self.status(f"Undone{': ' + label if label else ''}. {len(self.history)} step(s)"
                    " remain.")

    def on_reset(self):
        if self._need_mesh():
            return
        if self.base_id != History.ORIGINAL:
            self.base, self.base_id = self.history.load(History.ORIGINAL), History.ORIGINAL
        self.history.clear()
        self.M_total = np.eye(4)
        self._rebuild_display()
        self.p.reset_camera()
        self.status("Reset to original.")

    def closeEvent(self, event):
        if not self._confirm_discard():
            event.ignore()
            return
        if self.history is not None:
            self.history.close()
        self.spacemouse.close()
        self.p.close()
        super().closeEvent(event)
