"""Helpers shared by both windows: recent files, drag and drop, report branding/job dialogs."""

import base64
import sys
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

MESH_SUFFIXES = (".stl", ".ply", ".obj")


# ---------------------------------------------------------------------------------------
# The row of context buttons in the bottom strip
# ---------------------------------------------------------------------------------------


class ButtonRow:
    """
    A fixed pool of buttons that are relabelled, shown and hidden - never deleted.
    (Deleting and recreating them on every update crashed PySide6 on quit on macOS:
    widgets already freed by Qt were freed again during shutdown.)
    """

    def __init__(self, layout):
        self.layout = layout
        self.buttons = []

    def _button(self, i):
        while len(self.buttons) <= i:
            b = QtWidgets.QPushButton()
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            b._slot = None
            b.clicked.connect(lambda _=False, b=b: b._slot and b._slot())
            self.layout.addWidget(b)
            self.buttons.append(b)
        return self.buttons[i]

    def set(self, specs):
        """specs: (label, slot, primary?[, tooltip])"""
        for i, spec in enumerate(specs):
            label, slot, primary = spec[:3]
            b = self._button(i)
            b.setText(label)
            b._slot = slot
            b.setToolTip(spec[3] if len(spec) > 3 and spec[3] else "")
            if b.property("primary") != bool(primary):
                b.setProperty("primary", bool(primary))
                b.style().unpolish(b)
                b.style().polish(b)
            b.show()
        for b in self.buttons[len(specs):]:
            b._slot = None
            b.hide()


# ---------------------------------------------------------------------------------------
# Errors: show them and keep a log, instead of failing silently
# ---------------------------------------------------------------------------------------


def log_path():
    return Path.home() / "3dmeshtools-errors.log"


def set_app_icon(app):
    """The suite's icon (meshtools3d/icon.png) on every window: title bar, taskbar,
    Alt+Tab. Quietly does nothing if the file is missing."""
    icon = Path(__file__).resolve().parent.parent / "icon.png"
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))


def install_error_handler(app_name):
    """
    Any error inside the window is shown in a dialog and appended to a log file in your
    home folder, instead of only going to a Terminal that may not be open.
    """
    import datetime
    import platform
    import sys
    import traceback

    from .. import __version__

    busy = {"on": False}

    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            with open(log_path(), "a", encoding="utf-8") as f:
                f.write(f"\n=== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {app_name}"
                        f" {__version__}  Python {platform.python_version()}"
                        f"  {platform.platform()} ===\n{text}")
        except OSError:
            pass
        sys.__stderr__.write(text)
        if busy["on"] or QtWidgets.QApplication.instance() is None:
            return
        busy["on"] = True
        try:
            box = QtWidgets.QMessageBox()
            box.setIcon(QtWidgets.QMessageBox.Warning)
            box.setWindowTitle(app_name)
            box.setText(f"Something went wrong:\n\n{value}")
            box.setInformativeText(f"The details are saved in {log_path()} - please send"
                                   " that file if you report the problem.")
            box.setDetailedText(text)
            box.exec_() if hasattr(box, "exec_") else box.exec()
        finally:
            busy["on"] = False

    sys.excepthook = hook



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
    company.setPlaceholderText("Your company name (optional)")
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


def run_and_exit(app, win):
    """
    Run the window, then end the process directly.

    On macOS, PySide6 can crash *after* the window has closed: at interpreter shutdown
    it destroys every Qt object it still knows about, and destroying some buttons in
    that order crashes (QPushButtonWrapper::~QPushButtonWrapper in the crash report).
    Nothing useful happens after the window closes - the window's closeEvent has
    already removed temporary files - so save the settings, flush the output and stop
    the process here, before that clean-up runs.
    """
    import os

    code = app.exec_() if hasattr(app, "exec_") else app.exec()
    try:
        if win.isVisible():
            win.close()
        settings = getattr(win, "settings", None)
        if settings is not None:
            settings.sync()
        QtCore.QSettings("3DMeshTools", "3DMeshTools").sync()
        QtCore.QSettings("3DMeshTools", "3DMeshCompare").sync()
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    if os.environ.get("MESHTOOLS_NO_HARD_EXIT"):
        return code
    os._exit(int(code or 0))


def offer_install(parent, modules, app_name, why):
    """
    If any of the modules is missing, ask to install it now (pip, into this Python) and do
    it with a progress window. Returns True when they're all there.
    """
    import importlib

    from .. import deps
    from .worker import run_process

    need = deps.missing(modules)
    if not need:
        return True
    if deps.frozen():                                  # a packaged build has no pip
        QtWidgets.QMessageBox.information(
            parent, app_name, f"{why} isn't included in this build of 3D Mesh Tools.")
        return False
    names = deps.pip_names(need)
    notes = [f"{n} ({deps.SIZE_NOTE[m]})" if m in deps.SIZE_NOTE else n
             for m, n in zip(need, names)]
    r = QtWidgets.QMessageBox.question(
        parent, app_name,
        f"{why} needs Python packages that aren't installed yet:\n\n    "
        + "\n    ".join(notes) + "\n\nInstall them now? (needs an internet connection)",
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
    if r != QtWidgets.QMessageBox.Yes:
        return False
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"] + names
    err = ""
    for extra in ([], ["--user"]):
        res = run_process(parent, "Installing " + ", ".join(names) + "...",
                          cmd[:4] + extra + cmd[4:], title="Installing")
        if res is None:
            return False                               # cancelled
        importlib.invalidate_caches()
        err = (res[1] or b"").decode("utf-8", "replace") if isinstance(res[1], bytes) \
            else str(res[1] or "")
        if not deps.missing(modules):
            return True
    QtWidgets.QMessageBox.warning(
        parent, app_name, "The install didn't finish.\n\n" + err.strip()[-800:]
        + f"\n\nYou can try it yourself:\n  \"{sys.executable}\" -m pip install "
        + " ".join(names))
    return False
