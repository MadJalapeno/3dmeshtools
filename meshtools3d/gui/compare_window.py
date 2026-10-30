"""
3D Mesh Compare: align a mesh (usually a scan) to a reference mesh and show
how far every point deviates, with a tolerance colour map, statistics, a histogram,
point callouts and an HTML report.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from .. import APP_URL, __version__
from .. import compare as C
from ..files import MESH_FILTER, output_paths, read_mesh, save_matrix, save_stl
from ..reduce import worker_env
from ..report import (build_html, colour_limit, draw_histogram, extreme_labels, histogram_png,
                      render_views)
from .common import RecentFiles, ask_job, dropped_meshes, edit_branding, load_branding
from .window import STRIP_STYLE
from .worker import run_process, run_task

APP_NAME = "3D Mesh Compare"
REF_COLOR = "#6f9be8"
TEST_COLOR = "#e8a23a"
PAIR_LABELS = "ABC"

HELP_VIEW = ("<b>View:</b> Rotate = left-drag &nbsp;·&nbsp; Pan = middle-drag or Shift+left-drag"
             " &nbsp;·&nbsp; Zoom = scroll wheel &nbsp;·&nbsp; Fit = Ctrl+0")

QUICK_START = """
<h3>Quick start</h3>
<ol>
<li><b>Open the reference</b> (Ctrl+1) - the design, exported from CAD as STL (or PLY /
    OBJ), or another scan. It's shown in <span style='color:#6f9be8'>
    <b>blue</b></span>.</li>
<li><b>Open the part to check</b> (Ctrl+2) - usually a scan. It's shown in
    <span style='color:#e8a23a'><b>orange</b></span>.</li>
<li><b>Align them</b>:
  <ul><li><b>Automatic best fit</b> (Ctrl+B) tries several starting positions and fits the
  surfaces together. Works for most parts.</li>
  <li><b>Pick 3 point pairs</b> (Ctrl+P) for symmetric parts or when the automatic fit picks
  the wrong way round: right-click 3 points on the reference, then the same 3 on the part.
  A best fit then refines it.</li>
  <li><b>As loaded</b> if both files are already in the same coordinates.</li></ul></li>
<li><b>Read the result</b>: green = within tolerance, yellow-red = extra material,
    cyan-blue = missing material. The panel on the right shows the statistics (by surface
    area) and a histogram. Change the tolerance with Ctrl+T.</li>
<li><b>Measure points</b>: right-click on the part to add a callout with the deviation there.
    Esc clears them. The largest + and &minus; deviations are labelled automatically
    (<i>Compare &gt; Label largest deviations</i> turns that off).</li>
<li><b>Export</b> an HTML report (Ctrl+E) to send to a client - with your logo and company
    details (<i>File &gt; Report branding</i>) and the job details you enter - or save the
    aligned part.</li>
</ol>
<p><b>Tip:</b> drag files onto the window to open them, and use the sliders on the right to
make either part see-through.</p>
<p>The best fit ignores the worst-fitting 10% of points (missing scan areas, fixtures),
so they don't pull the alignment around - change it under <i>Align &gt; Outliers</i>.</p>
"""


class CompareWindow(QtWidgets.QMainWindow):
    def __init__(self, ref_path=None, test_path=None):
        super().__init__()
        self.resize(1500, 920)
        self.setWindowTitle(APP_NAME)
        self.settings = QtCore.QSettings("3DMeshTools", "3DMeshCompare")
        self.tol = float(self.settings.value("tol", 0.1))
        self.keep = float(self.settings.value("keep", 90.0))
        self.ref = self.test = None
        self.ref_path = self.test_path = None
        self.M = np.eye(4)
        self.aligned = None
        self.dev = None
        self.weights = None
        self.how, self.rms, self.frac = "", float("nan"), float("nan")
        self.callouts = []
        self.pick_mode = None  # None | "ref" | "test" | "probe"
        self.pairs_ref, self.pairs_test = [], []
        self._tmp = Path(tempfile.mkdtemp(prefix="meshcompare_"))
        self.recent = RecentFiles(self.settings)
        self.setAcceptDrops(True)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(0)
        self.p = QtInteractor(left, auto_update=False)
        lv.addWidget(self.p.interactor, 1)
        lv.addWidget(self._build_strip())
        split.addWidget(left)
        split.addWidget(self._build_panel())
        split.setStretchFactor(0, 1)
        split.setSizes([1120, 380])
        self.setCentralWidget(split)

        self.p.set_background("#2b2d31", top="#4a4d55")
        self.p.enable_lightkit()
        self.p.add_axes(viewport=(0.88, 0.0, 1.0, 0.13))
        self.p.enable_surface_point_picking(callback=self.on_pick, show_message=False,
                                            show_point=False, left_clicking=False)
        try:
            self.p.clear_events_for_key("q")
        except Exception:
            pass
        self._build_menus()
        if ref_path:
            self.load_ref(ref_path)
        if test_path:
            self.load_test(test_path)
        self.status("Open a reference (Ctrl+1) and a part to compare (Ctrl+2).")

    # ---------------------------------------------------------------------------------
    # layout
    # ---------------------------------------------------------------------------------

    def _build_strip(self):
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
        self.hint = QtWidgets.QLabel()
        self.hint.setTextFormat(QtCore.Qt.RichText)
        self.hint.setWordWrap(True)
        row.addWidget(self.hint, 1)
        self.btn_box = QtWidgets.QHBoxLayout()
        self.btn_box.setSpacing(6)
        row.addLayout(self.btn_box)
        v.addLayout(row)
        return frame

    def _build_panel(self):
        panel = QtWidgets.QWidget()
        panel.setStyleSheet("QWidget { background: #1f2023; color: #d6d8dc; }"
                            " QLabel { padding: 2px 4px; }"
                            " QDoubleSpinBox { background: #2b2d31; color: #e8e9eb;"
                            "   border: 1px solid #50535a; padding: 2px; }")
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(10, 10, 10, 10)
        title = QtWidgets.QLabel("<b style='font-size:15px'>Deviation</b>")
        title.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(title)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Tolerance  ±"))
        self.tol_box = QtWidgets.QDoubleSpinBox()
        self.tol_box.setDecimals(3)
        self.tol_box.setRange(0.001, 1000)
        self.tol_box.setSingleStep(0.01)
        self.tol_box.setValue(self.tol)
        self.tol_box.setKeyboardTracking(False)
        self.tol_box.valueChanged.connect(self._set_tol)
        row.addWidget(self.tol_box)
        row.addStretch(1)
        v.addLayout(row)
        self.opacity = {}
        for key, label, default in (("ref", "Reference", 40), ("test", "Part", 100)):
            r = QtWidgets.QHBoxLayout()
            swatch = REF_COLOR if key == "ref" else TEST_COLOR
            lbl = QtWidgets.QLabel(f"<span style='color:{swatch}'>\u25a0</span> {label}"
                                   " opacity")
            lbl.setTextFormat(QtCore.Qt.RichText)
            lbl.setFixedWidth(150)
            r.addWidget(lbl)
            sl = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            sl.setRange(5, 100)
            sl.setValue(int(self.settings.value(f"opacity_{key}", default)))
            sl.setToolTip("Drag left to make it see-through")
            sl.valueChanged.connect(lambda v, k=key: self._set_opacity(k, v))
            r.addWidget(sl, 1)
            self.opacity[key] = sl
            v.addLayout(r)
        self.stats_label = QtWidgets.QLabel()
        self.stats_label.setTextFormat(QtCore.Qt.RichText)
        self.stats_label.setWordWrap(True)
        self.stats_label.setAlignment(QtCore.Qt.AlignTop)
        v.addWidget(self.stats_label)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        self.fig = Figure(figsize=(3.6, 2.6), dpi=96)
        self.fig.set_facecolor("#1f2023")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(220)
        v.addWidget(self.canvas)
        self.callout_label = QtWidgets.QLabel()
        self.callout_label.setTextFormat(QtCore.Qt.RichText)
        self.callout_label.setWordWrap(True)
        v.addWidget(self.callout_label)
        v.addStretch(1)
        self._update_panel()
        return panel

    def _set_buttons(self, specs):
        while self.btn_box.count():
            w = self.btn_box.takeAt(0).widget()
            if w:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        for label, slot, primary in specs:
            b = QtWidgets.QPushButton(label)
            b.setProperty("primary", bool(primary))
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            b.clicked.connect(lambda _=False, f=slot: f())
            self.btn_box.addWidget(b)

    def _update_hint(self):
        k = "<span style='color:#f5c542'><b>%s</b></span>"
        if self.pick_mode in ("ref", "test"):
            which = ("<span style='color:#6f9be8'><b>reference</b></span>" if
                     self.pick_mode == "ref" else
                     "<span style='color:#e8a23a'><b>part</b></span>")
            got = self.pairs_ref if self.pick_mode == "ref" else self.pairs_test
            extra = ("" if self.pick_mode == "ref" else
                     " - the <b>same</b> points as on the reference, in the same order")
            t = (f"<b>Point pairs:</b> {k % 'right-click'} point {PAIR_LABELS[len(got)]} on the"
                 f" {which}{extra}. Pick spread-out, easy to find spots (corners, hole edges).")
            b = [("Cancel  (Esc)", self.cancel_pairs, False)]
        elif self.ref is None or self.test is None:
            need = "reference" if self.ref is None else "part to compare"
            t = f"<b>Start:</b> open the {need}."
            b = [("Open reference...  (Ctrl+1)", self.on_open_ref, self.ref is None),
                 ("Open part...  (Ctrl+2)", self.on_open_test,
                  self.ref is not None and self.test is None)]
        elif self.dev is None:
            t = ("<b>Both loaded.</b> Blue = reference, orange = part. Align them to measure"
                 " the deviation.")
            b = [("✔  Automatic best fit  (Ctrl+B)", lambda: self.run_job("auto"), True),
                 ("Pick 3 point pairs...", self.start_pairs, False),
                 ("As loaded", lambda: self.run_job("asis"), False)]
        else:
            t = ("<b>Compared.</b> " + k % "Right-click" + " the part to measure a point; Esc"
                 " clears. Green = in tolerance, red = extra, blue = missing.")
            b = [("Export report...  (Ctrl+E)", self.on_report, True),
                 ("Refine fit", lambda: self.run_job("refine"), False),
                 ("Pick 3 point pairs...", self.start_pairs, False)]
        self.hint.setText(t)
        self._set_buttons(b)

    def status(self, msg):
        lines = []
        if self.ref is not None:
            lines.append(f"Reference: {Path(self.ref_path).name}  ({self.ref.n_cells:,}"
                         " triangles)")
        if self.test is not None:
            lines.append(f"Part: {Path(self.test_path).name}  ({self.test.n_cells:,}"
                         " triangles)")
        if self.how:
            lines.append(f"Alignment: {self.how}  -  fit RMS {self.rms:.4f}")
        self.p.add_text("\n".join(lines + [msg]), position="upper_left", font_size=10,
                        color="white", name="status", render=False)
        self._update_hint()
        self.p.render()

    # ---------------------------------------------------------------------------------
    # menus
    # ---------------------------------------------------------------------------------

    def _act(self, menu, text, slot, shortcut=None, checkable=False, checked=False, tip=None):
        a = QtGui.QAction(text, self) if hasattr(QtGui, "QAction") else \
            QtWidgets.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        if tip:
            a.setToolTip(tip)
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(slot)
        else:
            a.triggered.connect(lambda _=False: slot())
        menu.addAction(a)
        return a

    def _build_menus(self):
        mb = self.menuBar()

        def menu(t):
            m = mb.addMenu(t)
            m.setToolTipsVisible(True)
            return m
        m = menu("&File")
        self._act(m, "Open &reference...", self.on_open_ref, "Ctrl+1",
                  tip="The design (exported from CAD as STL) or another mesh")
        self._act(m, "Open &part to compare...", self.on_open_test, "Ctrl+2",
                  tip="Usually a scan: STL, PLY or OBJ")
        self.recent_ref_menu = m.addMenu("Open recent as re&ference")
        self.recent_test_menu = m.addMenu("Open recent as pa&rt")
        self.recent.attach(self.recent_ref_menu, self.load_ref)
        self.recent.attach(self.recent_test_menu, self.load_test)
        self._act(m, "S&wap reference and part", self.on_swap)
        m.addSeparator()
        self._act(m, "&Export report (HTML)...", self.on_report, "Ctrl+E")
        self._act(m, "Report &branding...", lambda: edit_branding(self, self.settings),
                  tip="Your logo, company name and contact details for reports")
        self._act(m, "&Save aligned part...", self.on_save_aligned, "Ctrl+S",
                  tip="The part moved into the reference's position, plus its 4x4 matrix")
        self._act(m, "Save deviations as &CSV...", self.on_csv)
        m.addSeparator()
        self._act(m, "&Quit", self.close, "Ctrl+Q")

        m = menu("&Align")
        self._act(m, "&Automatic best fit", lambda: self.run_job("auto"), "Ctrl+B")
        self._act(m, "Pick 3 point &pairs...", self.start_pairs, "Ctrl+P")
        self.refine_after_pairs = self._act(m, "  ...then refine with a best fit", lambda s: None,
                                            checkable=True, checked=True)
        self._act(m, "&Refine fit from here", lambda: self.run_job("refine"), "Ctrl+F")
        self._act(m, "As &loaded (no alignment)", lambda: self.run_job("asis"))
        m.addSeparator()
        self._act(m, "&Outliers...", self.on_keep,
                  tip="How much of the part is used for the fit; the rest is ignored")

        m = menu("&Compare")
        self._act(m, "&Tolerance...", lambda: (self.tol_box.setFocus(), self.tol_box.selectAll()),
                  "Ctrl+T")
        self._act(m, "&Clear measured points", self.clear_callouts, "Esc")
        self.auto_extremes = self._act(
            m, "&Label largest deviations", self._toggle_extremes, checkable=True,
            checked=str(self.settings.value("auto_extremes", "true")).lower() == "true",
            tip="Automatically label the worst + and - points, in the view and the report")

        m = menu("&View")
        self.show_ref = self._act(m, "Show &reference", lambda s: self._redraw(), "Ctrl+Shift+R",
                                  checkable=True, checked=True)
        self.show_test = self._act(m, "Show &part", lambda s: self._redraw(), "Ctrl+Shift+P",
                                   checkable=True, checked=True)
        self.show_map = self._act(m, "&Colour map", lambda s: self._redraw(), "Ctrl+Shift+M",
                                  checkable=True, checked=True)
        m.addSeparator()
        self._act(m, "&Fit to window", lambda: (self.p.reset_camera(), self.p.render()), "Ctrl+0")
        for name, fn in (("&Top", "view_xy"), ("F&ront", "view_xz"), ("Ri&ght", "view_yz"),
                         ("&Isometric", "view_isometric")):
            self._act(m, name, lambda fn=fn: (getattr(self.p, fn)(), self.p.render()))

        m = menu("&Help")
        self._act(m, "&Quick start", lambda: self._info("Quick start", QUICK_START), "F1")
        self._act(m, f"&About {APP_NAME}", self.on_about)

    def _toggle_extremes(self, state):
        self.settings.setValue("auto_extremes", "true" if state else "false")
        self._update_panel()
        self._redraw()

    def _info(self, title, html):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} - {title}")
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(html)
        box.exec_() if hasattr(box, "exec_") else box.exec()

    def on_about(self):
        QtWidgets.QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h2>{APP_NAME} {__version__}</h2><p>Part of 3D Mesh Tools. Aligns a scan or mesh"
            " to a reference mesh and maps the deviation, with statistics, point"
            " callouts and an HTML report.</p>"
            f"<p><a href='{APP_URL}'>{APP_URL.split('//')[1]}</a></p>")

    # ---------------------------------------------------------------------------------
    # loading
    # ---------------------------------------------------------------------------------

    def _ask_file(self, title):
        start = self.settings.value("last_dir", "")
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, title, start, MESH_FILTER)
        if f:
            self.settings.setValue("last_dir", str(Path(f).parent))
        return f

    def _read(self, path):
        try:
            return run_task(self, f"Opening {Path(path).name}...", lambda t: read_mesh(path),
                            freeze=self.p.interactor)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Could not open", str(e))
            return None

    def on_open_ref(self):
        f = self._ask_file("Open reference (STL, PLY, OBJ)")
        if f:
            self.load_ref(f)

    def on_open_test(self):
        f = self._ask_file("Open part to compare")
        if f:
            self.load_test(f)

    def load_ref(self, path):
        m = self._read(path)
        if m is None:
            return
        self.recent.add(path)
        self.ref, self.ref_path = m, path
        self._reset_result()
        self._after_load()

    def load_test(self, path):
        m = self._read(path)
        if m is None:
            return
        self.recent.add(path)
        self.test, self.test_path = m, path
        self._reset_result()
        self._after_load()

    def _after_load(self):
        self._redraw()
        self.p.reset_camera()
        if self.ref is not None and self.test is not None:
            hint = C.size_ratio_hint(self.test, self.ref)
            if hint:
                factor, text = hint
                r = QtWidgets.QMessageBox.question(
                    self, APP_NAME, f"The sizes don't match: {text}\n\nScale the part by"
                    f" {1 / factor:.6g} to fix it?")
                if r == QtWidgets.QMessageBox.Yes:
                    c = np.asarray(self.test.center)
                    self.test = self.test.scale(1 / factor, inplace=False)
                    self.test.translate(c - np.asarray(self.test.center), inplace=True)
                    self._redraw()
                    self.p.reset_camera()
        self.setWindowTitle(" vs ".join(Path(p).name for p in (self.ref_path, self.test_path)
                                        if p) + f" - {APP_NAME}")
        self.status("Loaded." if self.test is None or self.ref is None
                    else "Both loaded - align them next.")

    def dragEnterEvent(self, event):
        if dropped_meshes(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = dropped_meshes(event)
        if not files:
            return
        event.acceptProposedAction()
        if len(files) >= 2:
            names = [Path(f).name for f in files[:2]]
            pick, ok = QtWidgets.QInputDialog.getItem(
                self, APP_NAME, "Which one is the reference (the design)?", names, 0, False)
            if not ok:
                return
            ref = files[names.index(pick)]
            test = files[1 - names.index(pick)]
            self.load_ref(ref)
            self.load_test(test)
            return
        f = files[0]
        if self.ref is None:
            return self.load_ref(f)
        if self.test is None:
            return self.load_test(f)
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setText(f"Open {Path(f).name} as...")
        as_ref = box.addButton("Reference", QtWidgets.QMessageBox.AcceptRole)
        as_test = box.addButton("Part to compare", QtWidgets.QMessageBox.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec_() if hasattr(box, "exec_") else box.exec()
        if box.clickedButton() is as_ref:
            self.load_ref(f)
        elif box.clickedButton() is as_test:
            self.load_test(f)

    def on_swap(self):
        if self.ref is None or self.test is None:
            return
        self.ref, self.test = self.test, self.ref
        self.ref_path, self.test_path = self.test_path, self.ref_path
        self._reset_result()
        self._after_load()

    def _reset_result(self):
        self.M = np.eye(4)
        self.aligned = self.test
        self.dev = self.weights = None
        self.how, self.rms, self.frac = "", float("nan"), float("nan")
        self.callouts = []
        self.pick_mode = None
        self._update_panel()

    # ---------------------------------------------------------------------------------
    # drawing
    # ---------------------------------------------------------------------------------

    def _limit(self):
        return colour_limit(self.dev, self.tol)

    def _redraw(self):
        p = self.p
        for name in ("ref", "test", "pairs", "callouts"):
            p.remove_actor(name, render=False)
        try:
            p.remove_scalar_bar(render=False)
        except Exception:
            pass
        mode = self.pick_mode
        show_ref = self.ref is not None and (mode == "ref" or (mode != "test"
                                                             and self.show_ref.isChecked()))
        show_test = self.aligned is not None and (mode == "test" or (mode != "ref"
                                                                   and self.show_test.isChecked()))
        coloured = self.dev is not None and self.show_map.isChecked() and mode is None
        if show_ref:
            op = 1.0 if mode == "ref" else self.opacity["ref"].value() / 100.0
            p.add_mesh(self.ref, color=REF_COLOR, opacity=op, specular=0.2, name="ref",
                       pickable=mode != "test", reset_camera=False, render=False)
        if show_test:
            mesh = self.test if mode == "test" else self.aligned
            top = 1.0 if mode == "test" else self.opacity["test"].value() / 100.0
            if coloured:
                lim = self._limit()
                mesh = mesh.copy(deep=False)
                mesh.point_data["deviation"] = self.dev
                p.add_mesh(mesh, scalars="deviation", cmap=C.tolerance_colormap(self.tol, lim),
                           clim=(-lim, lim), specular=0.2, name="test", reset_camera=False,
                           opacity=top,
                           render=False, pickable=True,
                           scalar_bar_args={"title": "Deviation\n", "fmt": "%.3g",
                                            "vertical": True, "position_x": 0.88,
                                            "position_y": 0.2, "height": 0.6,
                                            "color": "white", "n_labels": 7})
            else:
                p.add_mesh(mesh, color=TEST_COLOR, specular=0.2, name="test", opacity=top,
                           pickable=mode != "ref", reset_camera=False, render=False)
        self._draw_pairs()
        self._draw_callouts()
        p.render()

    def _labels(self, name, pts, labels, color):
        if len(pts):
            self.p.add_point_labels(np.asarray(pts, float), list(labels), name=name,
                                    font_size=12, text_color="white", shape_color=color,
                                    shape_opacity=0.9, point_color=color, point_size=11,
                                    render_points_as_spheres=True, always_visible=True,
                                    pickable=False, reset_camera=False, render=False)

    def _draw_pairs(self):
        if self.pick_mode == "ref":
            self._labels("pairs", self.pairs_ref, PAIR_LABELS[:len(self.pairs_ref)], "#2f5fb3")
        elif self.pick_mode == "test":
            self._labels("pairs", self.pairs_test, PAIR_LABELS[:len(self.pairs_test)],
                         "#b36b00")

    def _extremes(self):
        if self.dev is None or not self.auto_extremes.isChecked():
            return []
        return C.extreme_points(self.aligned.points, self.dev)

    def _draw_callouts(self):
        self.p.remove_actor("extreme_pos", render=False)
        self.p.remove_actor("extreme_neg", render=False)
        if self.pick_mode is not None or self.dev is None:
            return
        if self.callouts:
            self._labels("callouts", [c[0] for c in self.callouts],
                         [f"{i}: {d:+.3f}" for i, (_, d) in enumerate(self.callouts, 1)],
                         "#202226")
        for pt, text, colour in extreme_labels(self._extremes()):
            self._labels("extreme_pos" if colour == "#c62828" else "extreme_neg", [pt],
                         [text], colour)

    def _update_panel(self):
        if self.dev is None:
            self.stats_label.setText("<span style='color:#9a9da3'>Align the part to the"
                                     " reference to see the deviation.</span>")
            self.fig.clf()
            self.canvas.draw_idle()
            self.callout_label.setText("")
            return
        s = C.statistics(self.dev, self.tol, self.weights)
        rows = [("Within tolerance", f"<b style='color:#5fd17a'>{s['within']:.1f}%</b>"),
                ("Above (extra)", f"<span style='color:#ff8a65'>{s['above']:.1f}%</span>"),
                ("Below (missing)", f"<span style='color:#7fc8ff'>{s['below']:.1f}%</span>"),
                ("Mean", f"{s['mean']:+.4f}"), ("Mean absolute", f"{s['mean_abs']:.4f}"),
                ("Std deviation", f"{s['std']:.4f}"), ("RMS", f"{s['rms']:.4f}"),
                ("95% within", f"±{s['p95_abs']:.4f}"),
                ("Largest +", f"{s['max']:+.4f}"), ("Largest −", f"{s['min']:+.4f}"),
                ("Fit RMS", f"{self.rms:.4f}")]
        self.stats_label.setText(
            "<table cellpadding='3'>" + "".join(f"<tr><td>{a}</td><td align='right'>{b}</td>"
                                                f"</tr>" for a, b in rows)
            + "</table><span style='color:#9a9da3'>Percentages are of surface area.</span>")
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        draw_histogram(ax, self.dev, self.tol, self._limit(), dark=True, weights=self.weights)
        ax.set_ylabel("% of surface", color="#d6d8dc", fontsize=8)
        ax.set_xlabel("deviation", color="#d6d8dc", fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        parts = []
        ext = self._extremes()
        if ext:
            parts.append("<b>Largest deviations</b><br>" + "<br>".join(
                f"{lbl}: <b>{d:+.4f}</b> at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                for lbl, p, d in ext))
        if self.callouts:
            parts.append("<b>Measured points</b><br>" + "<br>".join(
                f"{i}: <b>{d:+.4f}</b> at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
                for i, (p, d) in enumerate(self.callouts, 1)))
        self.callout_label.setText("<br><br>".join(parts))

    def _set_opacity(self, key, value):
        self.settings.setValue(f"opacity_{key}", int(value))
        actor = self.p.renderer.actors.get(key)
        if actor is not None and self.pick_mode is None:
            actor.prop.opacity = value / 100.0
            self.p.render()

    def _set_tol(self, v):
        self.tol = float(v)
        self.settings.setValue("tol", self.tol)
        self._update_panel()
        self._redraw()

    # ---------------------------------------------------------------------------------
    # picking: point pairs and callouts
    # ---------------------------------------------------------------------------------

    def start_pairs(self):
        if self.ref is None or self.test is None:
            return self.status("Open both files first.")
        self.pairs_ref, self.pairs_test = [], []
        self.pick_mode = "ref"
        self._redraw()
        self.p.reset_camera()
        self.status("Picking point pairs: reference first.")

    def cancel_pairs(self):
        self.pick_mode = None
        self.pairs_ref, self.pairs_test = [], []
        self._redraw()
        self.p.reset_camera()
        self.status("Point picking cancelled.")

    def on_pick(self, point):
        if point is None:
            return
        pt = np.asarray(point, float)
        if self.pick_mode == "ref":
            self.pairs_ref.append(pt)
            if len(self.pairs_ref) == 3:
                self.pick_mode = "test"
                self._redraw()
                self.p.reset_camera()
                return self.status("Now the same 3 points on the part.")
            self._redraw()
            return self.status(f"Reference point {PAIR_LABELS[len(self.pairs_ref) - 1]} picked.")
        if self.pick_mode == "test":
            self.pairs_test.append(pt)
            if len(self.pairs_test) == 3:
                self.pick_mode = None
                return self.run_job("pairs")
            self._redraw()
            return self.status(f"Part point {PAIR_LABELS[len(self.pairs_test) - 1]} picked.")
        if self.dev is not None:
            i = self.aligned.find_closest_point(pt)
            self.callouts.append((np.asarray(self.aligned.points[i], float), float(self.dev[i])))
            self._update_panel()
            self._redraw()
            self.status(f"Point {len(self.callouts)}: deviation {self.dev[i]:+.4f}")

    def clear_callouts(self):
        if self.pick_mode in ("ref", "test"):
            return self.cancel_pairs()
        self.callouts = []
        self._update_panel()
        self._redraw()
        self.status("Measured points cleared.")

    # ---------------------------------------------------------------------------------
    # alignment + deviation (in a separate process)
    # ---------------------------------------------------------------------------------

    def run_job(self, mode):
        if self.ref is None or self.test is None:
            return self.status("Open both files first.")
        job, out = self._tmp / "job.npz", self._tmp / "out.npz"
        out.unlink(missing_ok=True)
        pr = np.array(self.pairs_ref if len(self.pairs_ref) == 3 else np.zeros((3, 3)))
        pt = np.array(self.pairs_test if len(self.pairs_test) == 3 else np.zeros((3, 3)))
        np.savez(job, ref_points=self.ref.points, ref_faces=self.ref.regular_faces,
                 test_points=self.test.points, test_faces=self.test.regular_faces,
                 mode=np.array(mode), M0=self.M, pairs_ref=pr, pairs_test=pt,
                 refine=self.refine_after_pairs.isChecked(), keep=self.keep / 100.0)
        label = {"auto": "Automatic best fit", "refine": "Refining the fit",
                 "pairs": "Aligning on the point pairs", "asis": "Comparing as loaded"}[mode]
        res = run_process(self, label, [sys.executable, "-m", "meshtools3d.compare_worker",
                                        str(job), str(out)], env=worker_env(), title=APP_NAME)
        job.unlink(missing_ok=True)
        if res is None:
            self.pick_mode = None
            self._redraw()
            return self.status("Cancelled - nothing changed.")
        code, err = res
        if code != 0 or not out.exists():
            tail = "\n".join(err.strip().splitlines()[-8:])
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"That didn't work (exit code {code})."
                                                          f"\n\n{tail}")
            self._redraw()
            return self.status("Alignment failed.")
        with np.load(out) as z:
            self.M = z["M"]
            self.rms, self.frac = float(z["rms"]), float(z["frac"])
            self.how = str(z["how"])
            self.dev = z["dev"]
        out.unlink(missing_ok=True)
        self.aligned = self.test.transform(self.M, inplace=False)
        self.weights = C.vertex_areas(self.aligned)
        self.callouts = []
        self.pairs_ref, self.pairs_test = [], []
        self._update_panel()
        self._redraw()
        self.p.reset_camera()
        self.p.view_isometric()
        s = C.statistics(self.dev, self.tol, self.weights)
        warn = ""
        if self.frac < 0.6:
            warn = ("\nOnly {:.0f}% of the part sits close to the reference - the fit may be"
                    " wrong. Try Pick 3 point pairs.").format(self.frac * 100)
        self.status(f"{s['within']:.1f}% of the surface within ±{self.tol:g}.{warn}")

    def on_keep(self):
        v, ok = QtWidgets.QInputDialog.getDouble(
            self, "Outliers", "Use the best-fitting % of the part for the fit\n"
            "(the rest - missing scan areas, fixtures - is ignored):", self.keep, 50, 100, 0)
        if ok:
            self.keep = v
            self.settings.setValue("keep", v)
            self.status(f"The fit now uses the best {v:.0f}% of points.")

    # ---------------------------------------------------------------------------------
    # export
    # ---------------------------------------------------------------------------------

    def _need_result(self):
        if self.dev is None:
            self.status("Align the part first.")
            return True
        return False

    def on_report(self):
        if self._need_result():
            return
        stem = Path(self.test_path).stem
        job = ask_job(self, self.settings, f"Deviation report - {stem}")
        if job is None:
            return
        default = str(Path(self.test_path).with_name(
            (f"{job['job']}_" if job.get("job") else "") + stem + "_deviation_report.html"))
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save report", default,
                                                     "HTML (*.html)")
        if not f:
            return
        lim = self._limit()
        s = C.statistics(self.dev, self.tol, self.weights)
        ext = self._extremes()
        labels = extreme_labels(ext) + [(p, f"{i}: {d:+.3f}", "#202226")
                                        for i, (p, d) in enumerate(self.callouts, 1)]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:  # off-screen rendering uses VTK, so it stays on the main thread
            images = render_views(self.aligned, self.dev, self.tol, lim, labels=labels)
            hist = histogram_png(self.dev, self.tol, lim, self.weights)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        meta = {"title": job.pop("title"), "ref": Path(self.ref_path).name,
                "test": Path(self.test_path).name, "alignment": self.how, "rms": self.rms}
        html = build_html(meta, s, images, hist, self.callouts, branding=load_branding(
            self.settings), job=job, extremes=ext)
        Path(f).write_text(html, encoding="utf-8")
        self._redraw()
        self.status(f"Report saved: {Path(f).name}")
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(f))

    def on_save_aligned(self):
        if self._need_result():
            return
        default = str(output_paths(self.test_path)[0])
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save aligned part", default,
                                                     "STL (*.stl)")
        if f:
            f = f if f.lower().endswith(".stl") else f + ".stl"
            save_stl(self.aligned, f)
            mtx = Path(f).with_name(Path(f).stem + "_matrix.txt")
            save_matrix(mtx, self.M, self.test_path)
            self.status(f"Saved {Path(f).name} and {mtx.name}")

    def on_csv(self):
        if self._need_result():
            return
        default = str(Path(self.test_path).with_name(Path(self.test_path).stem
                                                     + "_deviation.csv"))
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", default, "CSV (*.csv)")
        if f:
            np.savetxt(f, np.c_[np.asarray(self.aligned.points), self.dev], delimiter=",",
                       fmt="%.5f", header="x,y,z,deviation", comments="")
            self.status(f"Saved {Path(f).name}")

    def closeEvent(self, event):
        shutil.rmtree(self._tmp, ignore_errors=True)
        self.p.close()
        super().closeEvent(event)


def run_compare_gui(ref=None, test=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = CompareWindow(ref, test)
    win.show()
    return app.exec_() if hasattr(app, "exec_") else app.exec()
