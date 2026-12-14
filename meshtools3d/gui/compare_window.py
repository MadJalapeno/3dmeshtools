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
from .. import section as S
from ..files import MESH_FILTER, output_paths, read_mesh, save_matrix, save_stl
from ..deps import worker_command
from ..reduce import worker_env
from ..report import (build_html, colour_limit, draw_histogram, extreme_labels, histogram_png,
                      render_views)
from .spacemouse import SpaceMouseControl
from .common import (ButtonRow, RecentFiles, ask_job, dropped_meshes, edit_branding,
                     install_error_handler, load_branding, run_and_exit, set_app_icon)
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
    area) and a histogram. Change the tolerance and colour range with the boxes or drag their
    sliders - the colours update as you go.</li>
<li><b>Explore</b>: hover over the part to read the deviation under the mouse; right-click
    to pin it as a callout (Esc clears). <b>Click the histogram</b> to show only the areas
    below, within or above tolerance, or <b>drag across it</b> to show just that range -
    everything else turns grey. The largest + and &minus; deviations are labelled
    automatically (<i>Compare &gt; Label largest deviations</i> turns that off).</li>
<li><b>Section view</b> (Ctrl+K): cut across X, Y or Z, or through 3 points you pick, and
    drag <i>Position</i> to move the cut. The panel shows the reference outline (blue) and
    the part's outline coloured by deviation, with magnified <i>needles</i> showing the gap.
    Tick <i>Cut away the 3D view</i> to see the cut on the model, and <i>Add to report</i>
    to include the section in the report.</li>
<li><b>3D mouse</b>: a 3Dconnexion SpaceMouse or SpacePilot moves the view (needs the
    optional <i>hidapi</i> package: <code>python -m pip install hidapi</code>). Its Fit,
    view, Iso and Roll buttons work too; <i>View &gt; 3D mouse settings</i> sets the speed
    and reverses any motion.</li>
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
        self.clim = None        # colour range; None = automatic
        self.band = None        # (low, high): only this deviation range is coloured
        self.sec_plane = None   # current section plane (see section.py), or None
        self.sec_picks = []
        self.sec = None         # the computed section
        self.report_planes = []
        self._drag = None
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
        self.sec_dock = QtWidgets.QDockWidget("Section", self)
        self.sec_dock.setObjectName("section_dock")
        self.sec_dock.setWidget(self._build_section_panel())
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, self.sec_dock)
        self.sec_dock.hide()
        self.sec_dock.visibilityChanged.connect(self._section_visibility)

        # timers: coalesce mouse moves and slider drags into one update
        self._hover_timer = QtCore.QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(25)
        self._hover_timer.timeout.connect(self._do_hover)
        self._colour_timer = QtCore.QTimer(self)
        self._colour_timer.setSingleShot(True)
        self._colour_timer.setInterval(60)
        self._colour_timer.timeout.connect(self._apply_colours)
        self._sec_timer = QtCore.QTimer(self)
        self._sec_timer.setSingleShot(True)
        self._sec_timer.setInterval(40)
        self._sec_timer.timeout.connect(self._update_section)
        self._hover_pos = None
        self._picker = self._loc = self._loc_ds = None
        self._hover_text = self._hover_dot = None

        self.p.set_background("#2b2d31", top="#4a4d55")
        self.p.enable_lightkit()
        self.p.add_axes(viewport=(0.88, 0.0, 1.0, 0.13))
        self.p.enable_surface_point_picking(callback=self.on_pick, show_message=False,
                                            show_point=False, left_clicking=False)
        self.p.iren.add_observer("MouseMoveEvent", self._on_mouse_move)
        self.spacemouse = SpaceMouseControl(self, self.p)  # 3D mouse, if there is one
        for ev in ("LeaveEvent", "MouseWheelForwardEvent", "MouseWheelBackwardEvent"):
            self.p.iren.add_observer(ev, lambda *a: self._hide_hover())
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
        self.btn_row = ButtonRow(self.btn_box)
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
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.addWidget(QtWidgets.QLabel("Tolerance  ±"), 0, 0)
        self.tol_box = QtWidgets.QDoubleSpinBox()
        self.tol_box.setDecimals(3)
        self.tol_box.setRange(0.001, 1000)
        self.tol_box.setSingleStep(0.01)
        self.tol_box.setValue(self.tol)
        self.tol_box.setKeyboardTracking(False)
        self.tol_box.valueChanged.connect(self._set_tol)
        grid.addWidget(self.tol_box, 0, 1)
        self.tol_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.tol_slider.setRange(1, 1000)
        self.tol_slider.setToolTip("Drag to change the tolerance - the colours update as"
                                   " you go")
        self.tol_slider.valueChanged.connect(self._tol_slid)
        grid.addWidget(self.tol_slider, 0, 2)
        grid.addWidget(QtWidgets.QLabel("Colour range  ±"), 1, 0)
        self.clim_box = QtWidgets.QDoubleSpinBox()
        self.clim_box.setDecimals(3)
        self.clim_box.setRange(0.001, 10000)
        self.clim_box.setSingleStep(0.05)
        self.clim_box.setKeyboardTracking(False)
        self.clim_box.setToolTip("Deviations beyond this are full red / full blue")
        self.clim_box.valueChanged.connect(self._set_clim)
        grid.addWidget(self.clim_box, 1, 1)
        self.clim_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.clim_slider.setRange(1, 1000)
        self.clim_slider.setToolTip("Drag to stretch or squeeze the colour scale")
        self.clim_slider.valueChanged.connect(self._clim_slid)
        grid.addWidget(self.clim_slider, 1, 2)
        self.clim_auto = QtWidgets.QCheckBox("Auto")
        self.clim_auto.setChecked(True)
        self.clim_auto.setToolTip("Automatic: covers 99% of the part, at least 3 x the"
                                  " tolerance")
        self.clim_auto.toggled.connect(self._clim_auto_toggled)
        grid.addWidget(self.clim_auto, 1, 3)
        grid.setColumnStretch(2, 1)
        v.addLayout(grid)
        self._syncing = False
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
        self.canvas.setToolTip("Click: show only below / within / above tolerance."
                               "  Drag across: show only that range.")
        self.canvas.mpl_connect("button_press_event", self._hist_press)
        self.canvas.mpl_connect("motion_notify_event", self._hist_motion)
        self.canvas.mpl_connect("button_release_event", self._hist_release)
        self.hist_ax = None
        v.addWidget(self.canvas)
        band_row = QtWidgets.QHBoxLayout()
        self.band_label = QtWidgets.QLabel()
        self.band_label.setTextFormat(QtCore.Qt.RichText)
        self.band_label.setWordWrap(True)
        band_row.addWidget(self.band_label, 1)
        self.band_clear = QtWidgets.QPushButton("Show all", panel)
        self.band_clear.setStyleSheet("QPushButton { background:#2b2d31; border:1px solid"
                                      " #50535a; padding:3px 10px; }")
        self.band_clear.clicked.connect(lambda _=False: self.set_band(None))
        band_row.addWidget(self.band_clear)
        v.addLayout(band_row)
        self.callout_label = QtWidgets.QLabel()
        self.callout_label.setTextFormat(QtCore.Qt.RichText)
        self.callout_label.setWordWrap(True)
        v.addWidget(self.callout_label)
        v.addStretch(1)
        self._update_panel()
        return panel

    def _build_section_panel(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        w = QtWidgets.QWidget()
        w.setStyleSheet("QWidget { background: #1f2023; color: #d6d8dc; }"
                        " QDoubleSpinBox, QComboBox { background: #2b2d31; color: #e8e9eb;"
                        "   border: 1px solid #50535a; padding: 2px; }"
                        " QPushButton { background:#2b2d31; border:1px solid #50535a;"
                        "   padding:3px 10px; }")
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(8, 4, 8, 4)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Cut across:"))
        self.sec_axis = QtWidgets.QComboBox(w)
        self.sec_axis.addItems(["X", "Y", "Z", "3 points on the part..."])
        self.sec_axis.setCurrentIndex(2)
        self.sec_axis.setToolTip("X / Y / Z: a flat cut square to that axis.  3 points:"
                                 " right-click 3 points on the part to set the cut")
        self.sec_axis.activated.connect(self._sec_axis_chosen)
        row.addWidget(self.sec_axis)
        row.addWidget(QtWidgets.QLabel("  Position:"))
        self.sec_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, w)
        self.sec_slider.setRange(0, 1000)
        self.sec_slider.setMinimumWidth(220)
        self.sec_slider.setToolTip("Drag to move the cut through the part")
        self.sec_slider.valueChanged.connect(self._sec_slid)
        row.addWidget(self.sec_slider, 1)
        self.sec_pos = QtWidgets.QDoubleSpinBox(w)
        self.sec_pos.setDecimals(3)
        self.sec_pos.setRange(-1e6, 1e6)
        self.sec_pos.setKeyboardTracking(False)
        self.sec_pos.valueChanged.connect(self._sec_pos_typed)
        row.addWidget(self.sec_pos)
        self.sec_cut = QtWidgets.QCheckBox("Cut away the 3D view", w)
        self.sec_cut.setToolTip("Hide everything in front of the cut, so you can see the"
                                " section edge on the model")
        self.sec_cut.toggled.connect(lambda s: self._redraw())
        row.addWidget(self.sec_cut)
        self.sec_needles = QtWidgets.QCheckBox("Needles", w)
        self.sec_needles.setChecked(True)
        self.sec_needles.setToolTip("Lines from the reference outline showing the gap,"
                                    " magnified so small deviations can be seen")
        self.sec_needles.toggled.connect(lambda s: self._draw_section_2d())
        row.addWidget(self.sec_needles)
        v.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        self.sec_info = QtWidgets.QLabel()
        self.sec_info.setTextFormat(QtCore.Qt.RichText)
        row2.addWidget(self.sec_info, 1)
        add = QtWidgets.QPushButton("Add to report", w)
        add.setToolTip("Include this section in the exported report")
        add.clicked.connect(lambda _=False: self.add_section_to_report())
        row2.addWidget(add)
        self.sec_count = QtWidgets.QLabel()
        row2.addWidget(self.sec_count)
        clr = QtWidgets.QPushButton("Remove from report", w)
        clr.clicked.connect(lambda _=False: self.clear_report_sections())
        row2.addWidget(clr)
        v.addLayout(row2)
        self.sec_fig = Figure(figsize=(9, 3.2), dpi=96)
        self.sec_fig.set_facecolor("#1f2023")
        self.sec_canvas = FigureCanvasQTAgg(self.sec_fig)
        self.sec_canvas.setMinimumHeight(260)
        self.sec_canvas.mpl_connect("motion_notify_event", self._sec_hover)
        v.addWidget(self.sec_canvas, 1)
        tb = NavigationToolbar2QT(self.sec_canvas, w)
        tb.setStyleSheet("QToolBar { background: #d6d8dc; }")
        v.addWidget(tb)
        self._update_section_count()
        return w

    def _set_buttons(self, specs):
        self.btn_row.set(specs)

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
        elif self.pick_mode == "section":
            t = (f"<b>Section:</b> {k % 'right-click'} point {len(self.sec_picks) + 1} of 3 on"
                 " the part. The cut goes through all three; the first two set its"
                 " direction across.")
            b = [("Cancel  (Esc)", self.cancel_section_pick, False)]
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
            t = ("<b>Compared.</b> Hover over the part to read the deviation; "
                 + k % "right-click" + " to pin it. Click or drag across the histogram to"
                 " show one range. Green = in tolerance, red = extra, blue = missing.")
            b = [("Export report...  (Ctrl+E)", self.on_report, True),
                 ("Section view  (Ctrl+K)", lambda: self.sec_action.setChecked(
                     not self.sec_action.isChecked()), False),
                 ("Refine fit", lambda: self.run_job("refine"), False)]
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
        self._act(m, "&Clear measured points / show all", self.clear_callouts, "Esc",
                  tip="Esc also cancels picking and clears a histogram selection")
        self.sec_action = self._act(m, "&Section view", self._toggle_section, "Ctrl+K",
                                    checkable=True,
                                    tip="Cut through both parts and see the outlines in 2D")
        self.hover_action = self._act(
            m, "Show deviation under the &mouse", self._toggle_hover, "Ctrl+Shift+H",
            checkable=True,
            checked=str(self.settings.value("hover", "true")).lower() == "true")
        m.addSeparator()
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
        m.addSeparator()
        self._act(m, "3D &mouse settings...", lambda: self.spacemouse.show_settings())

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
        # Handle it after the drop has finished (questions and loading inside the drop
        # left the 3D view unresponsive on macOS).
        QtCore.QTimer.singleShot(0, lambda: self._handle_drop(files))

    def _handle_drop(self, files):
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
        self.band = None
        self.sec = None
        self.report_planes = []
        self._update_section_count()
        self._hide_hover()
        self._update_panel()
        if self.sec_dock.isVisible():
            self._reset_section_plane()

    # ---------------------------------------------------------------------------------
    # drawing
    # ---------------------------------------------------------------------------------

    def _limit(self):
        if self.clim is not None:
            return max(self.clim, 1e-6)
        return colour_limit(self.dev, self.tol)

    def _redraw(self):
        p = self.p
        for a in (self._hover_text, self._hover_dot):
            if a is not None:
                a.SetVisibility(False)
        for name in ("ref", "test", "pairs", "callouts"):
            p.remove_actor(name, render=False)
        try:
            p.remove_scalar_bar(render=False)
        except Exception:
            pass
        mode = self.pick_mode
        pairs = mode in ("ref", "test")
        show_ref = self.ref is not None and (mode == "ref" or (mode != "test"
                                                             and self.show_ref.isChecked()))
        show_test = self.aligned is not None and (mode == "test" or (mode != "ref"
                                                                   and self.show_test.isChecked()))
        coloured = self.dev is not None and self.show_map.isChecked() and not pairs
        cut = (not pairs and self.sec_plane is not None and self.sec_cut.isChecked()
               and self.sec_dock.isVisible())

        def clipped(m):
            if not cut:
                return m
            return m.clip(normal=self.sec_plane["normal"], origin=self.sec_plane["origin"])

        if show_ref:
            op = 1.0 if mode == "ref" else self.opacity["ref"].value() / 100.0
            p.add_mesh(clipped(self.ref), color=REF_COLOR, opacity=op, specular=0.2,
                       name="ref", pickable=mode != "test", reset_camera=False, render=False)
        if show_test:
            mesh = self.test if mode == "test" else self.aligned
            top = 1.0 if mode == "test" else self.opacity["test"].value() / 100.0
            if coloured:
                lim = self._limit()
                mesh = mesh.copy(deep=False)
                mesh.clear_data()
                mesh.point_data["deviation"] = self.dev
                shown = self.dev
                if self.band is not None:
                    lo, hi = self.band
                    shown = np.where((self.dev >= lo) & (self.dev <= hi), self.dev, np.nan)
                mesh.point_data["shown"] = shown
                p.add_mesh(clipped(mesh), scalars="shown", cmap=C.tolerance_colormap(self.tol, lim),
                           clim=(-lim, lim), specular=0.2, name="test", reset_camera=False,
                           opacity=top, nan_color="#7d8087",
                           render=False, pickable=True,
                           scalar_bar_args={"title": "Deviation\n", "fmt": "%.3g",
                                            "vertical": True, "position_x": 0.88,
                                            "position_y": 0.2, "height": 0.6,
                                            "color": "white", "n_labels": 7})
            else:
                p.add_mesh(clipped(mesh), color=TEST_COLOR, specular=0.2, name="test",
                           opacity=top, pickable=mode != "ref", reset_camera=False,
                           render=False)
        self._draw_pairs()
        self._draw_callouts()
        self._draw_section_3d()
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
        elif self.pick_mode == "section":
            self._labels("pairs", self.sec_picks,
                         [str(i) for i in range(1, len(self.sec_picks) + 1)], "#6a1b9a")

    def _extremes(self):
        if self.dev is None or not self.auto_extremes.isChecked():
            return []
        return C.extreme_points(self.aligned.points, self.dev)

    def _draw_callouts(self):
        self.p.remove_actor("extreme_pos", render=False)
        self.p.remove_actor("extreme_neg", render=False)
        if self.pick_mode in ("ref", "test") or self.dev is None:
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
            self.hist_ax = None
            self.canvas.draw_idle()
            self.callout_label.setText("")
            self.band_label.setText("")
            self.band_clear.hide()
            self._sync_controls()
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
        lim = self._limit()
        draw_histogram(ax, self.dev, self.tol, lim, dark=True, weights=self.weights)
        ax.set_ylabel("% of surface", color="#d6d8dc", fontsize=8)
        ax.set_xlabel("deviation  (click or drag to pick a range)", color="#d6d8dc",
                      fontsize=8)
        ax.set_xlim(-lim, lim)
        self.hist_ax = ax
        self._drag_patch = None
        if self.band is not None:
            lo, hi = self.band
            ax.axvspan(max(lo, -lim), min(hi, lim), color="white", alpha=0.18, lw=0)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        if self.band is not None:
            lo, hi = self.band
            inside = (self.dev >= lo) & (self.dev <= hi)
            pct = self.weights[inside].sum() / max(self.weights.sum(), 1e-300) * 100
            self.band_label.setText(f"Showing <b>{self._band_text()}</b>:"
                                    f" {pct:.1f}% of the surface. The rest is grey.")
            self.band_clear.show()
        else:
            self.band_label.setText("")
            self.band_clear.hide()
        self._sync_controls()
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

    # ---- tolerance and colour range (spin boxes and sliders, live) ------------------

    def _dev_span(self):
        """Largest deviation size - the top of the slider scales."""
        if self.dev is None or not len(self.dev):
            return 1.0
        return float(max(np.abs(self.dev).max(), 1e-6))

    def _sync_controls(self):
        """Put the spin boxes and sliders in step with tol / colour range."""
        self._syncing = True
        try:
            span = self._dev_span()
            self.tol_box.setValue(self.tol)
            self.tol_slider.setValue(int(round(np.clip(np.sqrt(self.tol / span), 0, 1) * 1000)))
            have = self.dev is not None
            self.clim_box.setEnabled(have and self.clim is not None)
            self.clim_slider.setEnabled(have)
            self.tol_slider.setEnabled(have)
            if have:
                lim = self._limit()
                self.clim_box.setValue(lim)
                self.clim_slider.setValue(int(round(np.clip(np.sqrt(lim / span), 0, 1) * 1000)))
        finally:
            self._syncing = False

    def _tol_slid(self, s):
        if self._syncing or self.dev is None:
            return
        tol = max(self._dev_span() * (s / 1000.0) ** 2, 0.001)
        self.tol = float(round(tol, 4))
        self._syncing = True
        self.tol_box.setValue(self.tol)
        self._syncing = False
        self._colour_timer.start()

    def _clim_slid(self, s):
        if self._syncing or self.dev is None:
            return
        self.clim_auto.blockSignals(True)
        self.clim_auto.setChecked(False)
        self.clim_auto.blockSignals(False)
        self.clim = float(max(self._dev_span() * (s / 1000.0) ** 2, 0.001))
        self._syncing = True
        self.clim_box.setEnabled(True)
        self.clim_box.setValue(self.clim)
        self._syncing = False
        self._colour_timer.start()

    def _set_clim(self, v):
        if self._syncing:
            return
        self.clim = float(v)
        self._colour_timer.start()

    def _clim_auto_toggled(self, state):
        self.clim = None if state else self._limit()
        self._colour_timer.start()

    def _set_tol(self, v):
        if self._syncing:
            return
        self.tol = float(v)
        self._colour_timer.start()

    def _apply_colours(self):
        """Tolerance or colour range changed: recolour in place (fast), then the panel."""
        self.settings.setValue("tol", self.tol)
        actor = self.p.renderer.actors.get("test")
        lim = self._limit()
        done = False
        if actor is not None and self.dev is not None and self.show_map.isChecked() \
                and self.pick_mode not in ("ref", "test"):
            try:
                lut = actor.mapper.lookup_table
                lut.apply_cmap(C.tolerance_colormap(self.tol, lim), n_values=512)
                lut.scalar_range = (-lim, lim)
                actor.mapper.scalar_range = (-lim, lim)
                done = True
            except Exception:
                done = False
        if done:
            self._draw_callouts()
            self.p.render()
        else:
            self._redraw()
        self._update_panel()
        if self.sec is not None:
            self._draw_section_2d()

    # ---- histogram selection ---------------------------------------------------------

    def _band_text(self):
        lo, hi = self.band
        if np.isinf(lo) and np.isinf(hi):
            return "everything"
        if np.isinf(lo):
            return f"below {hi:+.3g}"
        if np.isinf(hi):
            return f"above {lo:+.3g}"
        if np.isclose(-lo, hi) and np.isclose(hi, self.tol):
            return f"within ±{self.tol:g}"
        return f"{lo:+.3g} to {hi:+.3g}"

    def set_band(self, band):
        self.band = band
        self._update_panel()
        self._redraw()
        if band is None:
            self.status("Showing all deviations.")
        else:
            self.status(f"Showing only {self._band_text()} - Esc or Show all to go back.")

    def _hist_press(self, ev):
        if self.dev is None or ev.inaxes is not self.hist_ax or ev.button != 1 \
                or ev.xdata is None:
            return
        self._drag = (ev.xdata, ev.x)

    def _hist_motion(self, ev):
        if self._drag is None or ev.xdata is None or self.hist_ax is None:
            return
        x0 = self._drag[0]
        if self._drag_patch is not None:
            self._drag_patch.remove()
        self._drag_patch = self.hist_ax.axvspan(min(x0, ev.xdata), max(x0, ev.xdata),
                                                color="#f5c542", alpha=0.25, lw=0)
        self.canvas.draw_idle()

    def _hist_release(self, ev):
        if self._drag is None:
            return
        x0, px0 = self._drag
        self._drag = None
        lim = self._limit()
        if ev.xdata is not None:
            x1 = ev.xdata
        else:
            x1 = lim if ev.x > px0 else -lim
        if abs(ev.x - px0) < 5:   # a click: the band it falls in
            tol = self.tol
            band = ((-np.inf, -tol) if x0 < -tol else (tol, np.inf) if x0 > tol
                    else (-tol, tol))
            if self.band is not None and np.allclose(self.band, band):
                band = None       # clicking the same band again shows everything
        else:
            lo, hi = sorted((x0, x1))
            lo = -np.inf if lo <= -0.985 * lim else lo
            hi = np.inf if hi >= 0.985 * lim else hi
            band = (lo, hi)
        self.set_band(band)

    # ---- mouse-over readout ------------------------------------------------------------

    def _toggle_hover(self, state):
        self.settings.setValue("hover", "true" if state else "false")
        if not state:
            self._hide_hover()

    def _on_mouse_move(self, *args):
        if (self.dev is None or not self.hover_action.isChecked()
                or self.pick_mode in ("ref", "test")
                or QtWidgets.QApplication.mouseButtons() != QtCore.Qt.NoButton):
            self._hide_hover()
            return
        self._hover_pos = self.p.iren.get_event_position()
        self._hover_timer.start()

    def _hover_actors(self):
        from vtkmodules.vtkRenderingCore import vtkTextActor

        if self._hover_text is None:
            t = vtkTextActor()
            tp = t.GetTextProperty()
            tp.SetFontSize(15)
            tp.SetBold(True)
            tp.SetColor(1, 1, 1)
            tp.SetBackgroundOpacity(0.88)
            tp.SetFrame(True)
            tp.SetFrameColor(0.1, 0.1, 0.1)
            t.SetVisibility(False)
            t.SetPickable(False)
            self.p.add_actor(t, name="hover_text", reset_camera=False, render=False)
            self._hover_text = t
        if self._hover_dot is None or "hover_dot" not in self.p.renderer.actors:
            import pyvista as pv
            self._hover_pd = pv.PolyData(np.zeros((1, 3)))
            self._hover_dot = self.p.add_mesh(self._hover_pd, color="white", point_size=11,
                                              render_points_as_spheres=True, name="hover_dot",
                                              pickable=False, reset_camera=False, render=False)
            self._hover_dot.SetVisibility(False)
        return self._hover_text, self._hover_dot

    def _hide_hover(self):
        changed = False
        for a in (self._hover_text, self._hover_dot):
            if a is not None and a.GetVisibility():
                a.SetVisibility(False)
                changed = True
        if changed:
            self.p.render()

    def probe(self, x, y):
        """Deviation under screen position (x, y): (3D point, deviation) or None."""
        from vtkmodules.vtkCommonCore import reference
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        from vtkmodules.vtkRenderingCore import vtkCellPicker

        actor = self.p.renderer.actors.get("test")
        if actor is None or self.dev is None:
            return None
        if self._picker is None:
            self._picker = vtkCellPicker()
            self._picker.SetTolerance(1e-4)
            self._picker.PickFromListOn()
        ds = actor.GetMapper().GetInput()
        if ds is None or ds.GetPointData().GetArray("deviation") is None:
            return None
        pk = self._picker
        pk.InitializePickList()
        pk.AddPickList(actor)
        if self._loc_ds is not ds:     # a locator makes picking on big meshes instant
            self._loc = vtkStaticCellLocator()
            self._loc.SetDataSet(ds)
            self._loc.BuildLocator()
            self._loc_ds = ds
            pk.RemoveAllLocators()
            pk.AddLocator(self._loc)
        if not pk.Pick(x, y, 0, self.p.renderer) or pk.GetCellId() < 0:
            return None
        data = pk.GetDataSet() or ds
        arr = data.GetPointData().GetArray("deviation")
        if arr is None:
            return None
        cell = data.GetCell(pk.GetCellId())
        pos = np.array(pk.GetPickPosition())
        n = cell.GetNumberOfPoints()
        closest, pc, w = [0.0] * 3, [0.0] * 3, [0.0] * n
        sub, d2 = reference(0), reference(0.0)
        cell.EvaluatePosition(list(pos), closest, sub, pc, d2, w)
        d = sum(w[k] * arr.GetValue(cell.GetPointId(k)) for k in range(n))
        return pos, float(d)

    def _do_hover(self):
        if self._hover_pos is None:
            return
        x, y = self._hover_pos
        hit = self.probe(x, y)
        if hit is None:
            return self._hide_hover()
        pos, d = hit
        text, dot = self._hover_actors()
        colour = ((0.13, 0.55, 0.25) if abs(d) <= self.tol else
                  (0.78, 0.16, 0.16) if d > 0 else (0.08, 0.40, 0.75))
        text.GetTextProperty().SetBackgroundColor(*colour)
        text.SetInput(f" {d:+.4f} \n X {pos[0]:.2f}  Y {pos[1]:.2f}  Z {pos[2]:.2f} ")
        w, h = self.p.window_size
        tx = x + 18 if x < w - 260 else x - 250
        ty = y + 14 if y < h - 70 else y - 60
        text.SetDisplayPosition(int(tx), int(ty))
        text.SetVisibility(True)
        self._hover_pd.points = pos.reshape(1, 3)
        dot.SetVisibility(True)
        self.p.render()

    # ---- section view --------------------------------------------------------------------

    def _toggle_section(self, state):
        self.sec_dock.setVisible(bool(state))

    def _section_visibility(self, visible):
        if self.sec_action.isChecked() != visible:
            self.sec_action.blockSignals(True)
            self.sec_action.setChecked(visible)
            self.sec_action.blockSignals(False)
        if visible:
            if self.sec_plane is None:
                self._reset_section_plane()
            else:
                self._update_section()
        else:
            if self.pick_mode == "section":
                self.pick_mode = None
            self._redraw()

    def _sec_meshes(self):
        return [m for m in (self.aligned, self.ref) if m is not None]

    def _reset_section_plane(self):
        idx = self.sec_axis.currentIndex()
        axis = "XYZ"[idx] if idx < 3 else "Z"
        if idx == 3:
            self.sec_axis.setCurrentIndex(2)
        meshes = self._sec_meshes()
        if not meshes:
            self.sec_plane = None
            self.sec_info.setText("Open the files and align them first.")
            return
        plane = S.axis_plane(axis, 0.0)
        lo, hi = S.offset_range(plane, *meshes)
        centre = (np.asarray(meshes[0].center) @ plane["normal"])
        self._set_section(plane, float(np.clip(centre, lo, hi)))

    def _set_section(self, plane, offset):
        """Use a new plane and put the slider at 'offset'."""
        self.sec_plane = S.moved(plane, offset)
        self.sec_axis.blockSignals(True)
        self.sec_axis.setCurrentIndex("XYZ".index(plane["axis"]) if plane["axis"] else 3)
        self.sec_axis.blockSignals(False)
        lo, hi = S.offset_range(plane, *self._sec_meshes())
        pad = 1e-6 * max(hi - lo, 1)
        self._sec_lo, self._sec_hi = lo + pad, hi - pad
        self._syncing = True
        self.sec_pos.setRange(lo - (hi - lo), hi + (hi - lo))
        self.sec_pos.setSingleStep(max((hi - lo) / 200, 0.001))
        self.sec_pos.setValue(offset)
        self.sec_slider.setValue(self._offset_to_slider(offset))
        self._syncing = False
        self._update_section()

    def _offset_to_slider(self, off):
        span = max(self._sec_hi - self._sec_lo, 1e-12)
        return int(round(np.clip((off - self._sec_lo) / span, 0, 1) * 1000))

    def _sec_axis_chosen(self, idx):
        if idx == 3:
            return self.start_section_pick()
        self._reset_section_plane()

    def _sec_slid(self, s):
        if self._syncing or self.sec_plane is None:
            return
        off = self._sec_lo + (self._sec_hi - self._sec_lo) * s / 1000.0
        self._syncing = True
        self.sec_pos.setValue(off)
        self._syncing = False
        self.sec_plane = S.moved(self.sec_plane, off)
        self._sec_timer.start()

    def _sec_pos_typed(self, off):
        if self._syncing or self.sec_plane is None:
            return
        self._syncing = True
        self.sec_slider.setValue(self._offset_to_slider(off))
        self._syncing = False
        self.sec_plane = S.moved(self.sec_plane, off)
        self._sec_timer.start()

    def start_section_pick(self):
        if self.aligned is None:
            return self.status("Open the part first.")
        self.sec_picks = []
        self.pick_mode = "section"
        self._redraw()
        self.status("Right-click 3 points on the part for the section.")

    def cancel_section_pick(self):
        self.pick_mode = None
        self.sec_picks = []
        if self.sec_plane is not None and self.sec_plane["axis"]:
            self.sec_axis.setCurrentIndex("XYZ".index(self.sec_plane["axis"]))
        self._redraw()
        self.status("Section picking cancelled.")

    def _update_section(self):
        if self.sec_plane is None or not self.sec_dock.isVisible():
            return
        if self.dev is None or self.aligned is None:
            self.sec = None
            self.sec_info.setText("<span style='color:#9a9da3'>Align the part to the"
                                  " reference to see the section.</span>")
            self.sec_fig.clf()
            self.sec_canvas.draw_idle()
            self._draw_section_3d()
            self.p.render()
            return
        self.sec = S.compute(self.ref, self.aligned, self.dev, self.sec_plane)
        if self.sec_cut.isChecked():
            self._redraw()
        else:
            self._draw_section_3d()
            self.p.render()
        self._draw_section_2d()

    def _draw_section_2d(self):
        self.sec_fig.clf()
        if self.sec is None:
            msg = "The cut misses the part here - move it." if self.sec_plane else ""
            self.sec_info.setText(f"<span style='color:#9a9da3'>{msg}</span>")
            self.sec_canvas.draw_idle()
            return
        ax = self.sec_fig.add_subplot(111)
        S.draw(ax, self.sec, self.tol, self._limit(), dark=True,
               show_needles=self.sec_needles.isChecked())
        self.sec_fig.tight_layout()
        self.sec_canvas.draw_idle()
        s = S.summary(self.sec, self.tol)
        self.sec_info.setText(
            f"<b>{S.describe(self.sec_plane)}</b> &nbsp; largest +"
            f" <span style='color:#ff8a65'>{s['largest +']:+.4f}</span> &nbsp; largest −"
            f" <span style='color:#7fc8ff'>{s['largest -']:+.4f}</span> &nbsp; mean abs"
            f" {s['mean abs']:.4f} &nbsp; <span style='color:#5fd17a'>{s['within']:.0f}%"
            "</span> of the outline in tolerance &nbsp;"
            " <span style='color:#9a9da3'>(hover over the outline to read it)</span>")

    def _sec_hover(self, ev):
        if self.sec is None or ev.inaxes is None or ev.xdata is None:
            return
        pts = self.sec["pts"]
        d2 = ((pts - (ev.xdata, ev.ydata)) ** 2).sum(1)
        i = int(np.argmin(d2))
        if d2[i] > (0.03 * self.sec["extent"]) ** 2:
            return
        xn, yn = S.axis_names(self.sec_plane)
        self.sec_canvas.setToolTip(f"{self.sec['pts_dev'][i]:+.4f}   ({xn} {pts[i, 0]:.2f},"
                                   f" {yn} {pts[i, 1]:.2f})")
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), self.sec_canvas.toolTip(),
                                    self.sec_canvas)

    def _draw_section_3d(self):
        import pyvista as pv

        for nm in ("sec_plane", "sec_part", "sec_ref"):
            self.p.remove_actor(nm, render=False)
        if (self.sec_plane is None or not self.sec_dock.isVisible()
                or self.pick_mode in ("ref", "test")):
            return
        meshes = self._sec_meshes()
        if not meshes:
            return
        pl = self.sec_plane
        c = np.asarray(meshes[0].center, float)
        c = c - ((c - pl["origin"]) @ pl["normal"]) * pl["normal"]
        size = 1.15 * max(m.length for m in meshes)
        plane = pv.Plane(center=c, direction=pl["normal"], i_size=size, j_size=size)
        self.p.add_mesh(plane, color="white", opacity=0.13, name="sec_plane", pickable=False,
                        reset_camera=False, render=False)
        if self.sec is None:
            return

        def lines3d(seg):
            P = pl["origin"] + seg[..., :1] * pl["u"] + seg[..., 1:] * pl["v"]
            P = P.reshape(-1, 3)
            n = len(P) // 2
            return pv.PolyData(P, lines=np.c_[np.full(n, 2), np.arange(0, 2 * n, 2),
                                               np.arange(1, 2 * n, 2)].ravel())
        if len(self.sec["part_seg"]):
            self.p.add_mesh(lines3d(self.sec["part_seg"]), color="white", line_width=3,
                            name="sec_part", pickable=False, reset_camera=False, render=False)
        if len(self.sec["ref_seg"]):
            self.p.add_mesh(lines3d(self.sec["ref_seg"]), color="#8fb4ff", line_width=2,
                            name="sec_ref", pickable=False, reset_camera=False, render=False)

    def add_section_to_report(self):
        if self.sec is None:
            return self.status("Show a section first (Compare > Section view).")
        self.report_planes.append(dict(self.sec_plane))
        self._update_section_count()
        self.status(f"Added {S.describe(self.sec_plane)} to the report.")

    def clear_report_sections(self):
        self.report_planes = []
        self._update_section_count()
        self.status("Sections removed from the report.")

    def _update_section_count(self):
        n = len(self.report_planes)
        self.sec_count.setText(f"{n} in report" if n else "")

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
        if self.pick_mode == "section":
            self.sec_picks.append(pt)
            if len(self.sec_picks) < 3:
                self._redraw()
                return self.status(f"Section point {len(self.sec_picks)} picked.")
            picks, self.sec_picks = self.sec_picks, []
            self.pick_mode = None
            try:
                plane = S.plane_from_3_points(*picks)
            except ValueError as e:
                self.sec_axis.setCurrentIndex(2)
                self._redraw()
                return self.status(str(e))
            self._set_section(plane, 0.0)
            self._redraw()
            return self.status("Section set through the 3 points - drag Position to move it.")
        if self.dev is not None:
            p, d = C.deviation_at(self.aligned, self.dev, pt)
            self.callouts.append((p, d))
            self._update_panel()
            self._redraw()
            self.status(f"Point {len(self.callouts)}: deviation {d:+.4f}")

    def clear_callouts(self):
        if self.pick_mode in ("ref", "test"):
            return self.cancel_pairs()
        if self.pick_mode == "section":
            return self.cancel_section_pick()
        if self.band is not None:
            return self.set_band(None)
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
        res = run_process(self, label, worker_command("compare", job, out),
                          env=worker_env(), title=APP_NAME)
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
        self._loc_ds = None
        self._update_panel()
        if self.sec_dock.isVisible():
            if self.sec_plane is None:
                self._reset_section_plane()
            else:
                self.sec = S.compute(self.ref, self.aligned, self.dev, self.sec_plane)
                self._draw_section_2d()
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
            sections = []
            for plane in self.report_planes:
                sec = S.compute(self.ref, self.aligned, self.dev, plane)
                if sec is not None:
                    sections.append(S.report_entry(sec, self.tol, lim))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        meta = {"title": job.pop("title"), "ref": Path(self.ref_path).name,
                "test": Path(self.test_path).name, "alignment": self.how, "rms": self.rms}
        html = build_html(meta, s, images, hist, self.callouts, branding=load_branding(
            self.settings), job=job, extremes=ext, sections=sections)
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
        self.spacemouse.close()
        self.p.close()
        super().closeEvent(event)


def run_compare_gui(ref=None, test=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    set_app_icon(app)
    install_error_handler(APP_NAME)
    win = CompareWindow(ref, test)
    win.show()
    return run_and_exit(app, win)
