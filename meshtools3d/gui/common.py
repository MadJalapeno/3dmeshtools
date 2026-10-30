"""Helpers shared by both windows: recent files, drag and drop, report branding/job dialogs."""

import base64
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

MESH_SUFFIXES = (".stl", ".ply", ".obj")


# ---------------------------------------------------------------------------------------
# Recent files
# ---------------------------------------------------------------------------------------


class RecentFiles:
    def __init__(self, settings, key="recent_files", limit=10):
        self.settings, self.key, self.limit = settings, key, limit

    def paths(self):
        v = self.settings.value(self.key, [])
        if isinstance(v, str):  # QSettings returns a bare string for one item
            v = [v]
        return [p for p in (v or []) if p]

    def add(self, path):
        p = str(Path(path).resolve())
        items = [x for x in self.paths() if x != p]
        self.settings.setValue(self.key, ([p] + items)[: self.limit])

    def clear(self):
        self.settings.setValue(self.key, [])

    def attach(self, menu, open_fn):
        """Fill `menu` with the recent files each time it opens; open_fn(path) on click."""
        def refresh():
            menu.clear()
            paths = self.paths()
            if not paths:
                a = menu.addAction("(none yet)")
                a.setEnabled(False)
                return
            for i, p in enumerate(paths, 1):
                exists = Path(p).exists()
                a = menu.addAction(f"&{i % 10}  {Path(p).name}" if i <= 10 else Path(p).name)
                a.setToolTip(p if exists else f"{p} (missing)")
                a.setEnabled(exists)
                a.triggered.connect(lambda _=False, p=p: open_fn(p))
            menu.addSeparator()
            menu.addAction("Clear list", self.clear)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(refresh)


# ---------------------------------------------------------------------------------------
# Drag and drop
# ---------------------------------------------------------------------------------------


def dropped_meshes(event):
    """Local mesh files in a drag/drop event (in the order given)."""
    md = event.mimeData()
    if not md.hasUrls():
        return []
    return [u.toLocalFile() for u in md.urls()
            if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in MESH_SUFFIXES]


# ---------------------------------------------------------------------------------------
# Report branding and job details
# ---------------------------------------------------------------------------------------


def load_branding(settings):
    logo = settings.value("brand_logo", "")
    return {"company": settings.value("brand_company", ""),
            "contact": settings.value("brand_contact", ""),
            "logo": base64.b64decode(logo) if logo else None,
            "logo_mime": settings.value("brand_logo_mime", "image/png")}


def _exec(dlg):
    return dlg.exec_() if hasattr(dlg, "exec_") else dlg.exec()


def edit_branding(parent, settings):
    """Company name, contact lines and logo for reports. Saved in the settings."""
    b = load_branding(settings)
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Report branding")
    form = QtWidgets.QFormLayout(dlg)
    company = QtWidgets.QLineEdit(b["company"])
    company.setPlaceholderText("e.g. jalapeno.design LLC")
    contact = QtWidgets.QPlainTextEdit(b["contact"])
    contact.setPlaceholderText("Address, phone, email, website - one per line")
    contact.setFixedHeight(90)
    logo_view = QtWidgets.QLabel()
    logo_view.setMinimumHeight(60)
    state = {"logo": b["logo"], "mime": b["logo_mime"]}

    def show_logo():
        if state["logo"]:
            img = QtGui.QImage.fromData(state["logo"])
            logo_view.setPixmap(QtGui.QPixmap.fromImage(img).scaledToHeight(
                60, QtCore.Qt.SmoothTransformation) if not img.isNull() else QtGui.QPixmap())
            if img.isNull():
                logo_view.setText("(logo set - preview not available)")
        else:
            logo_view.setPixmap(QtGui.QPixmap())
            logo_view.setText("(no logo)")

    def choose():
        f, _ = QtWidgets.QFileDialog.getOpenFileName(dlg, "Logo", "",
                                                     "Images (*.png *.jpg *.jpeg *.svg)")
        if not f:
            return
        data = Path(f).read_bytes()
        if len(data) > 2_000_000:
            QtWidgets.QMessageBox.warning(dlg, "Logo", "Please use an image under 2 MB.")
            return
        ext = Path(f).suffix.lower()
        state["logo"] = data
        state["mime"] = {".svg": "image/svg+xml", ".jpg": "image/jpeg",
                         ".jpeg": "image/jpeg"}.get(ext, "image/png")
        show_logo()

    def remove():
        state["logo"] = None
        show_logo()
    row = QtWidgets.QHBoxLayout()
    row.addWidget(logo_view, 1)
    pick = QtWidgets.QPushButton("Choose...")
    pick.clicked.connect(choose)
    rm = QtWidgets.QPushButton("Remove")
    rm.clicked.connect(remove)
    row.addWidget(pick)
    row.addWidget(rm)
    form.addRow("Company:", company)
    form.addRow("Contact:", contact)
    form.addRow("Logo:", row)
    note = QtWidgets.QLabel("Shown at the top of every report.")
    note.setStyleSheet("color: gray;")
    form.addRow(note)
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save
                                    | QtWidgets.QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    form.addRow(bb)
    show_logo()
    if not _exec(dlg):
        return False
    settings.setValue("brand_company", company.text().strip())
    settings.setValue("brand_contact", contact.toPlainText().strip())
    settings.setValue("brand_logo", base64.b64encode(state["logo"]).decode()
                      if state["logo"] else "")
    settings.setValue("brand_logo_mime", state["mime"])
    return True


def ask_job(parent, settings, default_title):
    """Report title and job details. Customer and operator are remembered."""
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Report details")
    dlg.setMinimumWidth(460)
    form = QtWidgets.QFormLayout(dlg)
    fields = {}
    for key, label, default, remember in (
            ("title", "Report title", default_title, False),
            ("job", "Job number", "", False),
            ("customer", "Customer", settings.value("job_customer", ""), True),
            ("part", "Part name / number", "", False),
            ("operator", "Inspected by", settings.value("job_operator", ""), True)):
        w = QtWidgets.QLineEdit(default)
        fields[key] = (w, remember)
        form.addRow(label + ":", w)
    notes = QtWidgets.QPlainTextEdit()
    notes.setPlaceholderText("Anything the customer should know (optional)")
    notes.setFixedHeight(80)
    form.addRow("Notes:", notes)
    brand = load_branding(settings)
    who = brand["company"] or ("logo set" if brand["logo"] else "")
    blbl = QtWidgets.QLabel(f"Branding: {who or 'none'}  -  ")
    blbl.setStyleSheet("color: gray;")
    edit = QtWidgets.QPushButton("Edit branding...")
    edit.clicked.connect(lambda: edit_branding(dlg, settings) and blbl.setText(
        f"Branding: {settings.value('brand_company', '') or 'updated'}  -  "))
    brow = QtWidgets.QHBoxLayout()
    brow.addWidget(blbl)
    brow.addWidget(edit)
    brow.addStretch(1)
    form.addRow(brow)
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                    | QtWidgets.QDialogButtonBox.Cancel)
    bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Create report")
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    form.addRow(bb)
    if not _exec(dlg):
        return None
    out = {k: w.text().strip() for k, (w, _) in fields.items()}
    out["notes"] = notes.toPlainText().strip()
    for k, (_, remember) in fields.items():
        if remember:
            settings.setValue(f"job_{k}", out[k])
    return out
