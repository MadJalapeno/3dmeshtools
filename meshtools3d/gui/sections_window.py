"""
3D Mesh Sections: cut a scan into STEP surfaces - flat sections every X mm, flat planes every
X degrees around an axis, or cylindrical rings around an axis - with a live preview of
where the cuts go and a full preview of the surfaces before exporting.
"""

import sys
from pathlib import Path

import numpy as np
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtGui, QtWidgets

from .. import APP_URL, __version__
from .. import section_sets as SL
from ..files import MESH_FILTER, read_mesh
from .common import (ButtonRow, RecentFiles, dropped_meshes, install_error_handler,
                     offer_install, run_and_exit, set_app_icon)
from .spacemouse import SpaceMouseControl
from .window import STRIP_STYLE
from .worker import run_task

APP_NAME = "3D Mesh Sections"
MESH_COLOR = "#c9b48a"
CUT_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#4db6ac",
              "#f06292", "#9575cd", "#aed581"]
LIVE_OUTLINE_LIMIT = 60       # more cuts than this: outlines only in the full preview

HELP_VIEW = ("<b>View:</b> Rotate = left-drag &nbsp;·&nbsp; Pan = middle-drag or Shift+left-drag"
             " &nbsp;·&nbsp; Zoom = scroll wheel &nbsp;·&nbsp; Fit = Ctrl+0")

QUICK_START = """
<h3>Quick start</h3>
<ol>
<li><b>Open a scan</b> (Ctrl+O) - STL, PLY or OBJ, already lined up the way you want it
    (use 3D Mesh Tools to level and position it first). You can also drag it onto the
    window.</li>
<li><b>Choose the cuts</b> on the right:
  <ul><li><b>Parallel sections</b> - flat sections square to the axis, every <i>spacing</i> mm.</li>
  <li><b>Radial planes</b> - flat planes that contain the axis, every <i>angle</i> degrees
  (each plane cuts both sides, so 30&deg; gives 6 planes).</li>
  <li><b>Rings</b> - cylinders around the axis, every <i>spacing</i> mm of radius.</li></ul>
  Pick the axis (X, Y or Z) and the point it goes through: the origin, the middle of the
  part, or your own point. The cutting planes or cylinders are shown as you change the
  settings, with the outlines where they meet the scan.</li>
<li><b>Preview surfaces</b> (Ctrl+P) builds the actual surfaces exactly as they'll be
    exported, so you can check them before saving. Each cut gets its own colour, or pick one
    colour for them all (and a colour for the scan) under <i>Show</i>.</li>
<li><b>Export STEP</b> (Ctrl+E): one STEP file with each cut as a separate named surface body
    (e.g. <i>Ring r = 10.000 about Z</i>), in mm. In SOLIDWORKS they import as surface bodies
    to sketch on, convert edges from, or loft between.</li>
</ol>
<p><b>Outline edges:</b> <i>Smooth curves</i> splits each outline at its sharp corners and
fits lines to straight runs and splines to curved ones, after a light smoothing to take out
scan noise. <i>Straight segments</i> follows the outline points exactly.</p>
<p>Where a cut crosses a hole in the scan its outline can't close, so it can't make a
surface; it's exported as a curve instead and listed in the results.</p>
<p>Claude can do the same through the MCP server (<tt>3dmeshsections.py --mcp</tt>).</p>
"""

PANEL_STYLE = ("QWidget { background: #1f2023; color: #d6d8dc; }"
               " QGroupBox { border: 1px solid #3a3c41; border-radius: 4px; margin-top: 14px;"
               "   padding: 6px 6px 4px 6px; font-weight: bold; }"
               " QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
               " QDoubleSpinBox, QSpinBox, QComboBox { background: #2b2d31; color: #e8e9eb;"
               "   border: 1px solid #50535a; padding: 2px; }"
               " QPushButton { background:#2b2d31; border:1px solid #50535a; padding:4px 10px; }"
               " QPushButton:disabled { color: #6b6e75; }"
               " QListWidget { background: #2b2d31; border: 1px solid #3a3c41; }")


def _spin(lo, hi, value, step, decimals=3, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


class SectionsWindow(QtWidgets.QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.resize(1500, 920)
        self.setWindowTitle(APP_NAME)
        self.settings = QtCore.QSettings("3DMeshTools", "3DMeshSections")
        self.recent = RecentFiles(self.settings)
        self.mesh = None
        self.path = None
        self.cuts = []
        self.built = None          # [(cut, shape, info)] from the last full preview
        self.built_key = None      # the settings it was built with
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
        split.setSizes([1060, 440])
        self.setCentralWidget(split)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.update_cuts)

        self.p.set_background("#2b2d31", top="#4a4d55")
        self.p.enable_lightkit()
        self.p.add_axes()
        self.spacemouse = SpaceMouseControl(self, self.p)
        self._build_menus()
        self._load_settings()
        self._mode_changed()
        self.section_swatch.setEnabled(self.section_mode.currentIndex() == 1)
        self.status("Open a scan to start.")
        if path:
            QtCore.QTimer.singleShot(0, lambda: self.open_path(path))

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
        self.btn_row = ButtonRow(self.btn_box)
        row.addLayout(self.btn_box)
        v.addLayout(row)
        return frame

    def _build_panel(self):
        outer = QtWidgets.QScrollArea()
        outer.setWidgetResizable(True)
        outer.setFrameShape(QtWidgets.QFrame.NoFrame)
        panel = QtWidgets.QWidget()
        panel.setStyleSheet(PANEL_STYLE)
        outer.setStyleSheet(PANEL_STYLE)
        v = QtWidgets.QVBoxLayout(panel)
        v.setContentsMargins(10, 8, 10, 8)

        self.file_label = QtWidgets.QLabel("<i>No scan open</i>")
        self.file_label.setWordWrap(True)
        self.file_label.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(self.file_label)

        # --- what kind of cuts
        g = QtWidgets.QGroupBox("Cuts")
        gl = QtWidgets.QVBoxLayout(g)
        self.mode_btns = {}
        grp = QtWidgets.QButtonGroup(self)
        for key, text, tip in (
                ("parallel", "Parallel sections", "Flat sections square to the axis, every X mm"),
                ("radial", "Radial planes", "Flat planes containing the axis, every X degrees"),
                ("rings", "Rings (cylinders)", "Cylinders around the axis, every X mm of"
                                               " radius")):
            b = QtWidgets.QRadioButton(text, g)
            b.setToolTip(tip)
            grp.addButton(b)
            self.mode_btns[key] = b
            gl.addWidget(b)
            b.toggled.connect(lambda on, k=key: on and self._mode_changed())
        v.addWidget(g)

        # --- axis and centre
        g = QtWidgets.QGroupBox("Axis")
        f = QtWidgets.QFormLayout(g)
        self.axis = QtWidgets.QComboBox(g)
        self.axis.addItems(["X", "Y", "Z"])
        self.axis.currentIndexChanged.connect(self._changed)
        f.addRow("Axis", self.axis)
        self.centre_mode = QtWidgets.QComboBox(g)
        self.centre_mode.addItems(["Origin (0, 0, 0)", "Middle of the part", "This point:"])
        self.centre_mode.setToolTip("The point the axis goes through (radial planes and rings"
                                    " turn around it)")
        self.centre_mode.currentIndexChanged.connect(self._centre_mode_changed)
        f.addRow("Through", self.centre_mode)
        row = QtWidgets.QHBoxLayout()
        self.centre_xyz = []
        for name in "XYZ":
            s = _spin(-99999, 99999, 0.0, 1.0, decimals=2)
            s.setPrefix(f"{name} ")
            s.setMinimumWidth(40)
            s.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            s.valueChanged.connect(self._changed)
            self.centre_xyz.append(s)
            row.addWidget(s)
        f.addRow("", row)
        v.addWidget(g)

        # --- spacing for each mode
        self.spacing_box = QtWidgets.QGroupBox("Spacing")
        f = QtWidgets.QFormLayout(self.spacing_box)
        self.spacing = _spin(0.001, 1e5, 5.0, 0.5, suffix=" mm")
        self.spacing.valueChanged.connect(self._changed)
        self.spacing_label = QtWidgets.QLabel("Every")
        f.addRow(self.spacing_label, self.spacing)
        self.angle = _spin(0.1, 180, 30.0, 5.0, decimals=2, suffix=" °")
        self.angle.valueChanged.connect(self._changed)
        self.angle_label = QtWidgets.QLabel("Every")
        f.addRow(self.angle_label, self.angle)
        self.auto_range = QtWidgets.QCheckBox("Cover the whole part")
        self.auto_range.setChecked(True)
        self.auto_range.toggled.connect(self._auto_range_toggled)
        f.addRow("", self.auto_range)
        self.start = _spin(-1e6, 1e6, 0.0, 1.0)
        self.start.valueChanged.connect(self._changed)
        self.start_label = QtWidgets.QLabel("From")
        f.addRow(self.start_label, self.start)
        self.end = _spin(-1e6, 1e6, 0.0, 1.0)
        self.end.valueChanged.connect(self._changed)
        self.end_label = QtWidgets.QLabel("To")
        f.addRow(self.end_label, self.end)
        self.count_label = QtWidgets.QLabel()
        self.count_label.setTextFormat(QtCore.Qt.RichText)
        self.count_label.setWordWrap(True)
        f.addRow(self.count_label)
        v.addWidget(self.spacing_box)

        # --- output
        g = QtWidgets.QGroupBox("Surfaces")
        f = QtWidgets.QFormLayout(g)
        self.edges = QtWidgets.QComboBox(g)
        self.edges.addItems(["Smooth curves", "Straight segments"])
        self.edges.setToolTip("Smooth curves: lines and splines, split at sharp corners."
                              "  Straight segments: follow the outline points exactly")
        self.edges.currentIndexChanged.connect(self._output_changed)
        f.addRow("Edges", self.edges)
        self.smoothing = QtWidgets.QSpinBox(g)
        self.smoothing.setRange(0, 5)
        self.smoothing.setValue(2)
        self.smoothing.setToolTip("Passes of light smoothing to take out scan noise")
        self.smoothing.valueChanged.connect(self._output_changed)
        f.addRow("Smoothing", self.smoothing)
        self.point_spacing = _spin(0.0, 100.0, 0.0, 0.05, suffix=" mm")
        self.point_spacing.setSpecialValueText("Automatic")
        self.point_spacing.setToolTip("Spacing of the outline points the curves are fitted"
                                      " through (automatic: 1/400 of the cut's size)")
        self.point_spacing.valueChanged.connect(self._output_changed)
        f.addRow("Point spacing", self.point_spacing)
        v.addWidget(g)

        # --- display
        g = QtWidgets.QGroupBox("Show")
        f = QtWidgets.QFormLayout(g)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal, g)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(lambda _v: self._redraw())
        f.addRow("Scan", self.opacity)
        self.show_tools = QtWidgets.QCheckBox("Cutting planes / cylinders", g)
        self.show_tools.setChecked(True)
        self.show_tools.toggled.connect(lambda _v: self._redraw())
        f.addRow(self.show_tools)
        self.show_outlines = QtWidgets.QCheckBox("Outlines on the scan", g)
        self.show_outlines.setChecked(True)
        self.show_outlines.toggled.connect(lambda _v: self.update_cuts())
        f.addRow(self.show_outlines)
        self.scan_color = self.settings.value("scan_color", MESH_COLOR)
        self.section_color = self.settings.value("section_color", "#4fc3f7")
        self.scan_swatch = self._swatch(g, self.scan_color, "Colour of the scan",
                                        lambda c: self._set_color("scan_color", c))
        f.addRow("Scan colour", self.scan_swatch)
        row = QtWidgets.QHBoxLayout()
        self.section_mode = QtWidgets.QComboBox(g)
        self.section_mode.addItems(["A colour for each cut", "All one colour:"])
        self.section_mode.setCurrentIndex(int(self.settings.value("section_color_mode", 0)))
        self.section_mode.currentIndexChanged.connect(self._section_mode_changed)
        row.addWidget(self.section_mode, 1)
        self.section_swatch = self._swatch(g, self.section_color, "Colour of the sections",
                                         lambda c: self._set_color("section_color", c))
        row.addWidget(self.section_swatch)
        f.addRow("Sections", row)
        v.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.preview_btn = QtWidgets.QPushButton("Preview surfaces", panel)
        self.preview_btn.setToolTip("Build the surfaces exactly as they'll be exported"
                                    " (Ctrl+P)")
        self.preview_btn.clicked.connect(lambda _=False: self.on_preview())
        self.export_btn = QtWidgets.QPushButton("Export STEP...", panel)
        self.export_btn.setToolTip("Save the surfaces as a STEP file (Ctrl+E)")
        self.export_btn.clicked.connect(lambda _=False: self.on_export())
        row.addWidget(self.preview_btn)
        row.addWidget(self.export_btn)
        v.addLayout(row)
        self.results = QtWidgets.QListWidget(panel)
        self.results.setMinimumHeight(140)
        self.results.setToolTip("Click a cut to show just that one; click it again to show"
                                " them all")
        self.results.itemClicked.connect(self._result_clicked)
        v.addWidget(self.results, 1)
        self.result_label = QtWidgets.QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(self.result_label)
        self._only = None
        outer.setWidget(panel)
        outer.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        outer.setMinimumWidth(380)
        return outer

    def _swatch(self, parent, color, tip, on_pick):
        b = QtWidgets.QPushButton(parent)
        b.setFixedSize(46, 22)
        b.setToolTip(tip + " - click to change")
        b.clicked.connect(lambda _=False: self._pick_color(b, on_pick))
        self._paint_swatch(b, color)
        return b

    def _paint_swatch(self, b, color):
        b.setStyleSheet(f"QPushButton {{ background: {color}; border: 1px solid #8a8d93;"
                        " border-radius: 3px; }")
        b.setProperty("color", color)

    def _pick_color(self, b, on_pick):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(b.property("color")), self,
                                            "Choose a colour")
        if c.isValid():
            self._paint_swatch(b, c.name())
            on_pick(c.name())

    def _set_color(self, key, color):
        setattr(self, key, color)
        self.settings.setValue(key, color)
        if key == "section_color" and self.section_mode.currentIndex() == 0:
            self.section_mode.setCurrentIndex(1)        # picking a colour means "use it"
            return
        self._recolour()

    def _section_mode_changed(self, i):
        self.settings.setValue("section_color_mode", i)
        self.section_swatch.setEnabled(i == 1)
        self._recolour()

    def _recolour(self):
        if self.built is not None:
            self._fill_results()
        self._redraw()

    def cut_color(self, i):
        """Display colour of cut number i."""
        if self.section_mode.currentIndex() == 1:
            return self.section_color
        return CUT_COLORS[i % len(CUT_COLORS)]

    def _build_menus(self):
        mb = self.menuBar()

        def menu(t):
            m = mb.addMenu(t)
            m.setToolTipsVisible(True)
            return m
        m = menu("&File")
        self._act(m, "&Open scan...", self.on_open, "Ctrl+O")
        self.recent_menu = m.addMenu("Open &recent")
        self.recent.attach(self.recent_menu, self.open_path)
        m.addSeparator()
        self._act(m, "&Preview surfaces", self.on_preview, "Ctrl+P")
        self._act(m, "&Export STEP...", self.on_export, "Ctrl+E")
        m.addSeparator()
        self._act(m, "&Quit", self.close, "Ctrl+Q")
        m = menu("&View")
        for name, fn, key in (("&Fit", "reset_camera", "Ctrl+0"),
                              ("&Isometric", "view_isometric", None),
                              ("&Top (down Z)", "view_xy", None),
                              ("&Front (along Y)", "view_xz", None),
                              ("&Right (along X)", "view_yz", None)):
            self._act(m, name, lambda fn=fn: (getattr(self.p, fn)(), self.p.render()), key)
        self._act(m, "Look &along the axis", self.view_along_axis, "Ctrl+L")
        m.addSeparator()
        self._act(m, "3D &mouse settings...", lambda: self.spacemouse.show_settings())
        m = menu("&Help")
        self._act(m, "&Quick start", lambda: self._info("Quick start", QUICK_START), "F1")
        self._act(m, f"&About {APP_NAME}", self.on_about)

    def _act(self, menu, text, slot, shortcut=None):
        a = QtGui.QAction(text, self) if hasattr(QtGui, "QAction") else \
            QtWidgets.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        a.triggered.connect(lambda _=False: slot())
        menu.addAction(a)
        return a

    def _info(self, title, html):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(f"{APP_NAME} - {title}")
        box.setTextFormat(QtCore.Qt.RichText)
        box.setText(html)
        box.exec_() if hasattr(box, "exec_") else box.exec()

    def on_about(self):
        QtWidgets.QMessageBox.about(
            self, f"About {APP_NAME}",
            f"<h2>{APP_NAME} {__version__}</h2><p>Part of 3D Mesh Tools. Cuts a scan into sections as"
            " STEP surfaces: flat sections, radial planes around an axis, or cylindrical"
            " rings.</p>"
            f"<p><a href='{APP_URL}'>{APP_URL.split('//')[1]}</a></p>")

    # ---------------------------------------------------------------------------------
    # settings
    # ---------------------------------------------------------------------------------

    def mode(self):
        return next(k for k, b in self.mode_btns.items() if b.isChecked())

    def axis_value(self):
        return self.axis.currentText()

    def centre_value(self):
        i = self.centre_mode.currentIndex()
        if i == 0 or self.mesh is None and i == 1:
            return (0.0, 0.0, 0.0)
        if i == 1:
            b = np.asarray(self.mesh.bounds).reshape(3, 2)
            return tuple(float(v) for v in b.mean(1))
        return tuple(s.value() for s in self.centre_xyz)

    def _load_settings(self):
        s = self.settings
        mode = s.value("mode", "parallel")
        self.mode_btns.get(mode, self.mode_btns["parallel"]).setChecked(True)
        self.axis.setCurrentText(s.value("axis", "Z"))
        self.centre_mode.setCurrentIndex(int(s.value("centre_mode", 0)))
        for k, w in (("spacing", self.spacing), ("angle", self.angle)):
            try:
                w.setValue(float(s.value(k, w.value())))
            except (TypeError, ValueError):
                pass
        self.edges.setCurrentIndex(int(s.value("edges", 0)))
        self.smoothing.setValue(int(s.value("smoothing", 2)))
        self._centre_mode_changed()

    def _save_settings(self):
        s = self.settings
        s.setValue("mode", self.mode())
        s.setValue("axis", self.axis_value())
        s.setValue("centre_mode", self.centre_mode.currentIndex())
        s.setValue("spacing", self.spacing.value())
        s.setValue("angle", self.angle.value())
        s.setValue("edges", self.edges.currentIndex())
        s.setValue("smoothing", self.smoothing.value())

    def _mode_changed(self):
        mode = self.mode()
        radial = mode == "radial"
        self.spacing.setVisible(not radial)
        self.spacing_label.setVisible(not radial)
        self.angle.setVisible(radial)
        self.angle_label.setVisible(radial)
        self.auto_range.setText("Start at 0°" if radial else "Cover the whole part")
        if mode == "rings":
            self.spacing_label.setText("Radius every")
            self.start_label.setText("From radius")
            self.end_label.setText("To radius")
        elif mode == "parallel":
            self.spacing_label.setText("Every")
            self.start_label.setText("From")
            self.end_label.setText("To")
        else:
            self.start_label.setText("First angle")
        self.end.setVisible(not radial)
        self.end_label.setVisible(not radial)
        self._auto_range_toggled(self.auto_range.isChecked())

    def _centre_mode_changed(self, *a):
        custom = self.centre_mode.currentIndex() == 2
        for s in self.centre_xyz:
            s.setEnabled(custom)
        self._show_centre()
        self._changed()

    def _show_centre(self):
        """With Origin or Middle chosen, show that point in the (greyed) X/Y/Z boxes."""
        if self.centre_mode.currentIndex() == 2:
            return
        for s, v in zip(self.centre_xyz, self.centre_value()):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)

    def _auto_range_toggled(self, on):
        self.start.setEnabled(not on)
        self.end.setEnabled(not on)
        if on:
            self._fill_auto_range()
        self._changed()

    def _fill_auto_range(self):
        """Show the automatic range in the From/To boxes (greyed out)."""
        cuts = self._make_cuts(auto=True)
        for w in (self.start, self.end):
            w.blockSignals(True)
        if cuts:
            if self.mode() == "rings":
                self.start.setValue(cuts[0]["radius"])
                self.end.setValue(cuts[-1]["radius"])
            elif self.mode() == "radial":
                self.start.setValue(0.0)
            else:
                self.start.setValue(cuts[0]["offset"])
                self.end.setValue(cuts[-1]["offset"])
        for w in (self.start, self.end):
            w.blockSignals(False)

    def _changed(self, *a):
        if self.auto_range.isChecked() and self.mesh is not None:
            self._fill_auto_range()
        self._timer.start()

    def _output_changed(self, *a):
        self._timer.start()

    def _make_cuts(self, auto=None):
        if self.mesh is None:
            return []
        auto = self.auto_range.isChecked() if auto is None else auto
        mode, axis, centre = self.mode(), self.axis_value(), self.centre_value()
        start = None if auto else self.start.value()
        end = None if auto else self.end.value()
        if mode == "radial":
            return SL.radial_cuts(axis, self.angle.value(), 0.0 if auto else self.start.value(),
                                  centre)
        return SL.make_cuts(self.mesh, mode, axis, centre, spacing=self.spacing.value(),
                            start=start, end=end)

    def _key(self):
        return (id(self.mesh), self.mode(), self.axis_value(), self.centre_value(),
                self.spacing.value(), self.angle.value(), self.auto_range.isChecked(),
                self.start.value(), self.end.value(), self.edges.currentIndex(),
                self.smoothing.value(), self.point_spacing.value())

    def _output_args(self):
        return {"edge": "polyline" if self.edges.currentIndex() == 1 else "spline",
                "spacing": self.point_spacing.value() or None,
                "smoothing": self.smoothing.value()}

    # ---------------------------------------------------------------------------------
    # files
    # ---------------------------------------------------------------------------------

    def on_open(self):
        start = self.settings.value("last_dir", "")
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open scan", start, MESH_FILTER)
        if f:
            self.settings.setValue("last_dir", str(Path(f).parent))
            self.open_path(f)

    def open_path(self, path):
        try:
            mesh = run_task(self, f"Opening {Path(path).name}...", lambda t: read_mesh(path),
                            freeze=self.p.interactor)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Couldn't open {path}:\n{e}")
            return
        if mesh is None:
            return
        self.mesh, self.path = mesh, str(path)
        self.recent.add(str(path))
        self.built = self.built_key = None
        self._only = None
        b = np.asarray(mesh.bounds)
        self.file_label.setText(
            f"<b>{Path(path).name}</b><br>{mesh.n_cells:,} triangles<br>"
            f"X {b[0]:.2f} … {b[1]:.2f} &nbsp; Y {b[2]:.2f} … {b[3]:.2f} &nbsp;"
            f" Z {b[4]:.2f} … {b[5]:.2f}")
        self.setWindowTitle(f"{Path(path).name} - {APP_NAME}")
        if self.auto_range.isChecked():
            self._fill_auto_range()
        self._show_centre()
        self.update_cuts()
        self.p.reset_camera()
        self.p.view_isometric()
        self.p.render()

    def dragEnterEvent(self, event):
        if dropped_meshes(event):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = dropped_meshes(event)
        if files:
            event.acceptProposedAction()
            QtCore.QTimer.singleShot(0, lambda: self.open_path(files[0]))

    # ---------------------------------------------------------------------------------
    # preview
    # ---------------------------------------------------------------------------------

    def update_cuts(self):
        """Settings changed: work out the cuts and show where they go."""
        try:
            self.cuts = self._make_cuts()
            err = None
        except ValueError as e:
            self.cuts, err = [], str(e)
        self._save_settings()
        if self.mesh is None:
            self.count_label.setText("")
        elif err:
            self.count_label.setText(f"<span style='color:#ff8a65'>{err}</span>")
        else:
            self.count_label.setText(f"<b>{SL.describe_cuts(self.cuts)}</b>")
        self.outlines = []
        if (self.mesh is not None and self.cuts and self.show_outlines.isChecked()
                and len(self.cuts) <= LIVE_OUTLINE_LIMIT):
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                self.outlines = [SL.outline_curves(self.mesh, c) for c in self.cuts]
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        stale = self.built is not None and self.built_key != self._key()
        if stale:
            self.built = None
            self.results.clear()
            self.result_label.setText("<i>Settings changed - Preview again to see the"
                                      " surfaces.</i>")
        self._redraw()
        if self.mesh is not None:
            self.status(SL.describe_cuts(self.cuts) if self.cuts else (err or "No cuts."))

    def _tool_mesh(self, cut, size):
        import pyvista as pv

        if cut["kind"] == "cylinder":
            lo, hi, _ = SL.extent(self.mesh, cut["axis"], cut["centre"])
            pad = 0.05 * (hi - lo) + 1e-6
            centre = cut["centre"] + cut["axis"] * (lo + hi) / 2
            return pv.Cylinder(center=centre, direction=cut["axis"], radius=cut["radius"],
                               height=(hi - lo) + 2 * pad, resolution=120, capping=False)
        c = np.asarray(self.mesh.center, float)
        c = c - ((c - cut["origin"]) @ cut["normal"]) * cut["normal"]
        return pv.Plane(center=c, direction=cut["normal"], i_size=size, j_size=size)

    def _redraw(self):
        import pyvista as pv

        p = self.p
        for name in ("scan", "tools", "outlines", "faces", "axis_line", "axis_dot"):
            p.remove_actor(name, render=False)
        if self.mesh is None:
            p.render()
            return
        op = self.opacity.value() / 100.0
        if op > 0:
            p.add_mesh(self.mesh, color=self.scan_color, opacity=op, specular=0.2, name="scan",
                       reset_camera=False, render=False, pickable=False)
        shown = [i for i in range(len(self.cuts)) if self._only is None or i == self._only]
        if self.built is not None:
            meshes = []
            for i in shown:
                _, shape, _ = self.built[i]
                if shape is None:
                    continue
                m = SL.shape_mesh(shape)
                if m is not None:
                    m.cell_data["cut"] = np.full(m.n_cells, i % len(CUT_COLORS))
                    meshes.append(m)
            if meshes:
                allm = pv.merge(meshes)
                if self.section_mode.currentIndex() == 1:
                    p.add_mesh(allm, color=self.section_color, opacity=0.9, name="faces",
                               reset_camera=False, render=False, specular=0.2,
                               ambient=0.45, diffuse=0.7, pickable=False)
                else:
                    from matplotlib.colors import ListedColormap
                    p.add_mesh(allm, scalars="cut", cmap=ListedColormap(CUT_COLORS),
                               clim=(-0.5, len(CUT_COLORS) - 0.5), show_scalar_bar=False,
                               opacity=0.9, name="faces", reset_camera=False,
                               render=False, specular=0.2, ambient=0.45, diffuse=0.7,
                               pickable=False)
        elif self.show_tools.isChecked() and self.cuts:
            size = 1.2 * self.mesh.length
            tools = [self._tool_mesh(self.cuts[i], size) for i in shown]
            tool_c = self.section_color if self.section_mode.currentIndex() == 1 else "#9fd3ff"
            p.add_mesh(pv.merge(tools), color=tool_c, opacity=0.15, name="tools",
                       reset_camera=False, render=False, pickable=False,
                       show_edges=False)
        lines = []
        for i in shown:
            for q in (self.outlines[i] if i < len(self.outlines) else []):
                if len(q) > 1:
                    lines.append(pv.lines_from_points(np.asarray(q, float)))
        if lines:
            p.add_mesh(pv.merge(lines), color="#ffd54f", line_width=2.5, name="outlines",
                       reset_camera=False, render=False, pickable=False)
        if self.cuts and self.mode() in ("radial", "rings"):
            a = SL.axis_vector(self.axis_value())
            c = np.asarray(self.centre_value(), float)
            L = 0.7 * self.mesh.length
            p.add_mesh(pv.Line(c - L * a, c + L * a), color="#ff5252", line_width=3,
                       name="axis_line", reset_camera=False, render=False, pickable=False)
            p.add_mesh(pv.PolyData(c[None]), color="#ff5252", point_size=12,
                       render_points_as_spheres=True, name="axis_dot", reset_camera=False,
                       render=False, pickable=False)
        p.render()

    def view_along_axis(self):
        a = SL.axis_vector(self.axis_value())
        c = np.asarray(self.centre_value() if self.mesh is None else self.mesh.center, float)
        d = (self.mesh.length if self.mesh is not None else 100) * 1.5
        _, e1, _ = SL.frame(self.axis_value())
        cam = self.p.renderer.GetActiveCamera()
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + d * a))
        cam.SetViewUp(*e1)
        self.p.reset_camera()
        self.p.render()

    def _build(self):
        """The surfaces for the current settings (built once, then reused)."""
        if self.built is not None and self.built_key == self._key():
            return self.built
        if not offer_install(self, ["shapely", "OCP"], APP_NAME, "Making STEP surfaces"):
            return None
        cuts = list(self.cuts)
        if not cuts:
            self.status("No cuts to make - check the settings.")
            return None
        mesh, args = self.mesh, self._output_args()

        def work(task):
            def progress(i, n):
                task.progress = i / n
                if task.cancelled:
                    raise RuntimeError("cancelled")
            return SL.build(mesh, cuts, progress=progress, **args)

        try:
            built = run_task(self, f"Making {len(cuts)} surface(s)...", work, cancellable=True,
                             freeze=self.p.interactor)
        except RuntimeError as e:
            if str(e) == "cancelled":
                return None
            raise
        if built is None:
            return None
        self.built, self.built_key = built, self._key()
        self._fill_results()
        return built

    def _fill_results(self):
        self.results.clear()
        faces = holes = opens = failed = 0
        for cut, shape, i in self.built:
            faces += i["faces"]
            holes += i["holes"]
            opens += i["open_outlines"]
            failed += i["failed"]
            bits = [f"{i['faces']} face(s)"]
            if i["holes"]:
                bits.append(f"{i['holes']} hole(s)")
            if i["open_outlines"]:
                bits.append(f"{i['open_outlines']} open → curve")
            if i["failed"]:
                bits.append(f"{i['failed']} failed")
            if shape is None:
                bits = ["misses the scan"]
            item = QtWidgets.QListWidgetItem(f"{cut['label']}:  " + ", ".join(bits))
            item.setForeground(QtGui.QColor(self.cut_color(self.results.count())))
            self.results.addItem(item)
        warn = []
        if opens:
            warn.append(f"{opens} outline(s) don't close (the cut crosses a hole in the"
                        " scan) - exported as curves")
        if failed:
            warn.append(f"{failed} outline(s) couldn't be made into surfaces")
        self.result_label.setText(
            f"<b>{faces} surface(s)</b>, {holes} hole(s) in {len(self.built)} cut(s)."
            + "".join(f"<br><span style='color:#ffb74d'>{w}</span>" for w in warn))

    def _result_clicked(self, item):
        i = self.results.row(item)
        self._only = None if self._only == i else i
        self._redraw()

    def on_preview(self):
        if self.mesh is None:
            return self.status("Open a scan first.")
        if self._build() is not None:
            self._only = None
            self._redraw()
            self.status("Preview: these are the surfaces that will be exported. Click a cut"
                        " in the list to show just that one.")

    def on_export(self):
        if self.mesh is None:
            return self.status("Open a scan first.")
        built = self._build()
        if built is None:
            return
        self._redraw()
        default = str(Path(self.path).with_name(Path(self.path).stem + f"_{self.mode()}.step"))
        start = self.settings.value("last_step", "")
        if start:
            default = str(Path(start).parent / Path(default).name)
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export STEP", default,
                                                     "STEP (*.step *.stp)")
        if not f:
            return
        out = Path(f)
        if out.suffix.lower() not in (".step", ".stp"):
            out = out.with_suffix(".step")
        try:
            run_task(self, "Writing STEP...", lambda t: SL.write(str(out), built),
                     freeze=self.p.interactor)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f"Couldn't write {out}:\n{e}")
            return
        self.settings.setValue("last_step", str(out))
        self.status(f"Saved {out.name} ({out.stat().st_size / 1e6:.2f} MB).")

    # ---------------------------------------------------------------------------------

    def status(self, msg):
        lines = []
        if self.mesh is not None:
            lines.append(f"{Path(self.path).name}  ({self.mesh.n_cells:,} triangles)")
        self.p.add_text("\n".join(lines + [msg]), position="upper_left", font_size=10,
                        color="white", name="status", render=False)
        self._update_hint()
        self.p.render()

    def _update_hint(self):
        if self.mesh is None:
            t = "<b>Start:</b> open a scan (STL, PLY or OBJ), or drag one onto the window."
            b = [("Open scan...  (Ctrl+O)", self.on_open, True)]
        elif self.built is None:
            t = ("<b>Set up the cuts</b> on the right - the planes or cylinders and their"
                 " outlines on the scan update as you go. Then preview the surfaces.")
            b = [("Preview surfaces  (Ctrl+P)", self.on_preview, True),
                 ("Export STEP...  (Ctrl+E)", self.on_export, False)]
        else:
            t = ("<b>Preview</b> of the surfaces that will be exported. Click a cut in the list"
                 " to show just that one; change a setting to go back to setting up.")
            b = [("✔  Export STEP...  (Ctrl+E)", self.on_export, True)]
        self.hint.setText(t)
        self.btn_row.set(b)

    def closeEvent(self, event):
        self._save_settings()
        self.spacemouse.close()
        self.p.close()
        super().closeEvent(event)


def run_sections_gui(path=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    set_app_icon(app)
    install_error_handler(APP_NAME)
    win = SectionsWindow(path)
    win.show()
    return run_and_exit(app, win)
