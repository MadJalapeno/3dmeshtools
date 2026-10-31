"""Dialogs. Each returns the user's choices, or None if cancelled."""

from qtpy import QtCore, QtWidgets

from ..reduce import stl_mb, triangles_for_mb


def _exec(dlg):
    return dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec()


def _buttons(dlg, ok_text):
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                    | QtWidgets.QDialogButtonBox.Cancel)
    bb.button(QtWidgets.QDialogButtonBox.Ok).setText(ok_text)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    return bb


def _note(text):
    lbl = QtWidgets.QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet("color: gray;")
    return lbl


def _rich(text):
    lbl = QtWidgets.QLabel(text)
    lbl.setTextFormat(QtCore.Qt.RichText)
    lbl.setWordWrap(True)
    return lbl


# ---------------------------------------------------------------------------------------


def ask_reduce(parent, cur_tris, on_disk_mb, default_mb, meshlab_ok, prefer_meshlab=True):
    cur_mb = stl_mb(cur_tris)
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Reduce file size")
    form = QtWidgets.QFormLayout(dlg)
    disk = f" &nbsp;(file on disk: {on_disk_mb:.1f} MB)" if on_disk_mb else ""
    form.addRow(_rich(f"Now: <b>{cur_tris:,} triangles</b> = <b>{cur_mb:.1f} MB</b> as a binary"
                      f" STL{disk}"))
    spin = QtWidgets.QDoubleSpinBox()
    spin.setDecimals(1)
    spin.setRange(0.1, max(0.2, cur_mb))
    spin.setSuffix(" MB")
    spin.setValue(default_mb if default_mb < cur_mb else round(cur_mb / 2, 1))
    form.addRow("Target file size:", spin)
    est = QtWidgets.QLabel()
    form.addRow("", est)

    def update():
        t = min(triangles_for_mb(spin.value()), cur_tris)
        est.setText(f"about {t:,} triangles ({100 * t / cur_tris:.1f}% of now)")
    spin.valueChanged.connect(update)
    update()
    clean = QtWidgets.QRadioButton("Keep the mesh intact (MeshLab) - slower")
    fast = QtWidgets.QRadioButton("Fast (VTK) - may leave a few small defects")
    clean.setToolTip("Never tears holes, flips triangles or breaks edges: a watertight mesh"
                     " stays watertight. Needs the optional pymeshlab package.")
    fast.setToolTip("Quicker, but on dense scans it can open tiny holes and leave a few"
                    " non-manifold edges. Slicers usually repair these.")
    if meshlab_ok:
        (clean if prefer_meshlab else fast).setChecked(True)
    else:
        clean.setEnabled(False)
        clean.setText("Keep the mesh intact (MeshLab) - not installed")
        fast.setChecked(True)
    form.addRow("Method:", clean)
    form.addRow("", fast)
    keep = QtWidgets.QCheckBox("Keep open edges and hole outlines in place")
    keep.setChecked(True)
    keep.setToolTip("Recommended for scans: stops the edges of holes or unscanned areas"
                    " from shrinking or drifting")
    form.addRow("", keep)
    fast.toggled.connect(keep.setEnabled)
    keep.setEnabled(fast.isChecked())
    if not meshlab_ok:
        form.addRow(_rich("<span style='color:gray'>For a clean, watertight result install"
                          " MeshLab's Python package:<br><tt>python -m pip install pymeshlab"
                          "</tt></span>"))
    form.addRow(_note("Flat and gently curved areas lose triangles first, so sharp edges and"
                      " fine detail are kept as long as possible. Large scans can take a"
                      " minute. Undo (Ctrl+Z) restores the full mesh."))
    form.addRow(_buttons(dlg, "Reduce"))
    if not _exec(dlg):
        return None
    return spin.value(), keep.isChecked(), "meshlab" if clean.isChecked() else "vtk"


def ask_flatten(parent, default, diag):
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Flatten face onto plane")
    form = QtWidgets.QFormLayout(dlg)
    intro = QtWidgets.QLabel("Snaps the rough scanned face onto the yellow plane so it is"
                             " perfectly flat. Points only move straight towards the plane.")
    intro.setWordWrap(True)
    form.addRow(intro)
    depth = QtWidgets.QDoubleSpinBox()
    blend = QtWidgets.QDoubleSpinBox()
    for box in (depth, blend):
        box.setDecimals(3)
        box.setRange(diag * 1e-5, diag * 0.05)
        box.setSingleStep(max(round(default / 10, 3), 0.001))
        box.setValue(default)
    depth.setToolTip("Everything within this distance of the plane is made exactly flat")
    blend.setToolTip("Beyond the depth, points are eased in over this distance so edges"
                     " and bumps blend smoothly instead of leaving a step")
    form.addRow("Flatten depth:", depth)
    form.addRow("Blend zone:", blend)
    only = QtWidgets.QCheckBox("Only the face I picked (leave other surfaces that cross the"
                               " plane alone)")
    only.setChecked(True)
    form.addRow(only)
    note = _note("")

    def update():
        note.setText(f"Suggested depth for this face: {default:.3g} (about 3x its roughness)."
                     f" Detail shallower than {depth.value():.3g} - fine engraving, ejector-pin"
                     f" marks - is flattened too; bumps taller than"
                     f" {depth.value() + blend.value():.3g} are kept. Undo with Ctrl+Z.")
    depth.valueChanged.connect(update)
    blend.valueChanged.connect(update)
    update()
    form.addRow(note)
    form.addRow(_buttons(dlg, "Flatten"))
    if not _exec(dlg):
        return None
    return depth.value(), blend.value(), only.isChecked()


def ask_pieces(parent, counts, preview):
    """counts: triangles per piece, largest first. preview(min_fraction, keep_largest)
    shows the pieces that would go and returns (pieces, triangles)."""
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Remove small pieces")
    form = QtWidgets.QFormLayout(dlg)
    form.addRow(_rich(f"This mesh has <b>{len(counts)} separate pieces</b>. The largest has"
                      f" {counts[0]:,} triangles, the smallest {counts[-1]:,}."))
    pct = QtWidgets.QDoubleSpinBox()
    pct.setDecimals(2)
    pct.setRange(0.0, 100.0)
    pct.setSuffix(" % of the largest")
    pct.setValue(5.0)
    form.addRow("Remove pieces smaller than:", pct)
    largest = QtWidgets.QCheckBox("Keep only the largest piece")
    form.addRow(largest)
    result = _rich("")
    form.addRow(result)
    form.addRow(_note("Pieces that will be removed are shown in red."))

    def update():
        pct.setEnabled(not largest.isChecked())
        n, t = preview(pct.value() / 100.0, largest.isChecked())
        result.setText(f"Will remove <b>{n}</b> piece(s), {t:,} triangles." if n
                       else "Nothing to remove at this setting.")
    pct.valueChanged.connect(update)
    largest.toggled.connect(update)
    update()
    form.addRow(_buttons(dlg, "Remove"))
    if not _exec(dlg):
        return None
    return pct.value() / 100.0, largest.isChecked()


def ask_holes(parent, loops, diag, preview, fixed_note=""):
    """loops: holes, largest first. preview(max_size) marks which will be filled and
    returns how many. fixed_note: what was cleaned up first, if anything."""
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Fill holes")
    form = QtWidgets.QFormLayout(dlg)
    sizes = [lp["size"] for lp in loops]
    form.addRow(_rich(f"This mesh has <b>{len(loops)} hole(s)</b> - largest {sizes[0]:.4g}"
                      f" across, smallest {sizes[-1]:.4g}."))
    if fixed_note:
        form.addRow(_note(fixed_note + " Damaged triangles stop holes closing properly;"
                          " their small gaps are included below."))
    spin = QtWidgets.QDoubleSpinBox()
    spin.setDecimals(4)
    spin.setRange(0.0, diag * 2)
    spin.setSingleStep(max(diag * 0.002, 0.001))
    limit = diag * 0.02
    spin.setValue(sizes[0] * 1.001 if sizes[0] <= limit else limit)
    form.addRow("Fill holes up to:", spin)
    result = _rich("")
    form.addRow(result)
    form.addRow(_note("Green labels = will be filled, red = left open. Each hole is closed"
                      " with a fan of triangles from its centre, which suits small holes; big"
                      " gaps are better rescanned."))

    def update():
        n = preview(spin.value())
        result.setText(f"Will fill <b>{n} of {len(loops)}</b> hole(s)."
                       + (" The mesh will then be closed (watertight) if nothing else is"
                          " wrong." if n == len(loops) else ""))
    spin.valueChanged.connect(update)
    update()
    form.addRow(_buttons(dlg, "Fill"))
    if not _exec(dlg):
        return None
    return spin.value()


def show_report(parent, report, units_note=""):
    """Mesh health report. Returns 'pieces', 'holes' or None."""
    r = report
    ok = "<span style='color:#2e7d32'>&#10004;</span>"
    bad = "<span style='color:#c62828'>&#10008;</span>"
    warn = "<span style='color:#ef6c00'>!</span>"
    sx, sy, sz = r["size"]
    holes = r["holes"]
    rows = [
        ("Triangles", f"{r['triangles']:,} ({stl_mb(r['triangles']):.1f} MB as binary STL)", ""),
        ("Vertices", f"{r['vertices']:,}", ""),
        ("Size", f"{sx:.4g} x {sy:.4g} x {sz:.4g}", ""),
        ("Surface area", f"{r['area']:.6g}", ""),
        ("Volume", f"{r['volume']:.6g}" if r["volume"] is not None
         else "needs a closed mesh", ""),
        ("Watertight", "yes" if r["watertight"] else "no", ok if r["watertight"] else bad),
        ("Holes", (f"{len(holes)} - largest {holes[0]['size']:.4g} across"
                   f" ({r['open_edges']:,} open edges)") if holes else "none",
         warn if holes else ok),
        ("Separate pieces", f"{len(r['pieces'])}" + (
            f" - smallest {r['pieces'][-1]:,} triangles" if len(r["pieces"]) > 1 else ""),
         warn if len(r["pieces"]) > 1 else ok),
        ("Non-manifold edges", f"{r['nonmanifold_edges']:,}",
         warn if r["nonmanifold_edges"] else ok),
        ("Flipped triangles", f"{r['flipped_edges']:,} edges where neighbours disagree",
         warn if r["flipped_edges"] else ok),
        ("Zero-area triangles", f"{r['degenerate']:,}", warn if r["degenerate"] else ok),
    ]
    html = "<table cellpadding='4'>" + "".join(
        f"<tr><td><b>{a}</b></td><td>{c}</td><td>{b}</td></tr>" for a, b, c in rows) + "</table>"
    if r["inside_out"]:
        html += "<p style='color:#c62828'><b>The mesh is inside-out</b> (normals point inwards).</p>"
    tips = []
    if len(r["pieces"]) > 1:
        tips.append("Loose pieces are usually scanner debris - <i>Remove small pieces</i>.")
    if holes:
        tips.append("Small holes stop a mesh being watertight - <i>Fill holes</i>.")
    if r["nonmanifold_edges"] or r["flipped_edges"]:
        tips.append("Non-manifold edges and flipped triangles are cleared up automatically"
                    " by <i>Fill holes</i> (damaged triangles are removed and the gaps"
                    " filled).")
    if r["degenerate"]:
        tips.append("A few zero-area triangles are harmless for most uses.")
    if tips:
        html += "<p>" + "<br>".join(tips) + "</p>"
    if units_note:
        html += f"<p style='color:gray'>{units_note}</p>"

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Mesh check")
    v = QtWidgets.QVBoxLayout(dlg)
    v.addWidget(_rich(html))
    row = QtWidgets.QHBoxLayout()
    choice = {"v": None}

    def pick(name):
        choice["v"] = name
        dlg.accept()
    if len(r["pieces"]) > 1:
        b = QtWidgets.QPushButton("Remove small pieces...")
        b.clicked.connect(lambda: pick("pieces"))
        row.addWidget(b)
    if holes:
        b = QtWidgets.QPushButton("Fill holes...")
        b.clicked.connect(lambda: pick("holes"))
        row.addWidget(b)
    row.addStretch(1)
    close = QtWidgets.QPushButton("Close")
    close.clicked.connect(dlg.reject)
    close.setDefault(True)
    row.addWidget(close)
    v.addLayout(row)
    _exec(dlg)
    return choice["v"]
