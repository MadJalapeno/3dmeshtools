"""
3D mouse support for both windows: polls the device, moves the view, runs the device's
buttons (Fit, Top, Front, Right, Iso, Roll, +/-...), and the View > 3D mouse settings dialog.
Optional: does nothing unless the `hidapi` package is installed and a device is plugged in.
"""

import time

from qtpy import QtCore, QtGui, QtWidgets

from .. import spacemouse as SM

SETTINGS = ("3DMeshTools", "SpaceMouse")    # shared by 3D Mesh Tools and 3D Mesh Compare
POLL_MS = 16
RETRY_MS = 3000


def _load_cfg():
    s = QtCore.QSettings(*SETTINGS)
    cfg = dict(SM.DEFAULTS)
    for k, v in SM.DEFAULTS.items():
        raw = s.value(k, None)
        if raw is None:
            continue
        if isinstance(v, bool):
            cfg[k] = str(raw).lower() in ("true", "1")
        else:
            try:
                cfg[k] = float(raw)
            except (TypeError, ValueError):
                pass
    return cfg


def _save_cfg(cfg):
    s = QtCore.QSettings(*SETTINGS)
    for k, v in cfg.items():
        s.setValue(k, ("true" if v else "false") if isinstance(v, bool) else v)
    s.sync()


class SpaceMouseControl(QtCore.QObject):
    """Attach to a window that has a pyvista plotter `p` and a `status(text)` method."""

    def __init__(self, window, plotter):
        super().__init__(window)
        self.win, self.p = window, plotter
        self.cfg = _load_cfg()
        self.dev = None
        self.reason = ("3D mouse support isn't installed yet (the small hidapi package)"
                       if not SM.available() else "looking...")
        self.last_buttons = []
        self.dialog = None
        self._t = time.monotonic()
        self._poll = QtCore.QTimer(self)
        self._poll.setInterval(POLL_MS)
        self._poll.timeout.connect(self.poll)
        self._retry = QtCore.QTimer(self)
        self._retry.setInterval(RETRY_MS)
        self._retry.timeout.connect(self.connect_device)
        if SM.available():
            QtCore.QTimer.singleShot(500, self.connect_device)
            self._retry.start()

    # ---- connection ---------------------------------------------------------------

    def start(self):
        """Start looking for a device (after hidapi has been installed)."""
        if SM.available() and self.dev is None:
            self.connect_device()
            if self.dev is None:
                self._retry.start()

    def connect_device(self, announce=True):
        if self.dev is not None:
            return
        dev, reason = SM.open_first()
        if dev is None:
            self.reason = reason
            return
        self.dev, self.reason = dev, None
        self._retry.stop()
        self._t = time.monotonic()
        self._poll.start()
        if announce:
            self._status(f"3D mouse connected: {dev.name}.  View > 3D mouse settings to"
                         " adjust it.")
        self._refresh_dialog()

    def _lost(self, err):
        if self.dev is not None:
            self.dev.close()
        self.dev = None
        self.reason = f"disconnected ({err})"
        self._poll.stop()
        self._retry.start()
        self._status("3D mouse disconnected.")
        self._refresh_dialog()

    def close(self):
        self._poll.stop()
        self._retry.stop()
        if self.dev is not None:
            self.dev.close()
            self.dev = None

    def _status(self, text):
        fn = getattr(self.win, "status", None)
        if fn is not None:
            try:
                fn(text)
            except Exception:
                pass

    # ---- each tick -------------------------------------------------------------------

    def poll(self):
        now = time.monotonic()
        dt = min(now - self._t, 0.05)
        self._t = now
        try:
            pressed = self.dev.read()
        except Exception as e:
            return self._lost(e)
        if self.dialog is not None and self.dialog.isVisible():
            self.dialog.show_state(self.dev.state, pressed)
        # like any 3D mouse application, only the window you're working in responds
        if not self.win.isActiveWindow():
            return
        for name in pressed:
            self.button(name)
        m = SM.screen_motion(self.dev.state.t, self.dev.state.r, self.cfg)
        cam = self.p.renderer.GetActiveCamera()
        if SM.move_camera(cam, m, dt, self.cfg["speed"]):
            hide = getattr(self.win, "_hide_hover", None)
            if hide is not None:
                hide()
            self.p.renderer.ResetCameraClippingRange()
            self.p.render()

    def button(self, name):
        table = SM.TWO_BUTTON_ACTIONS if self.dev.state.two_button else SM.DEFAULT_ACTIONS
        action = table.get(name)
        if action is None:
            return
        p = self.p
        views = {"top": lambda: p.view_xy(), "bottom": lambda: p.view_xy(negative=True),
                 "front": lambda: p.view_xz(), "back": lambda: p.view_xz(negative=True),
                 "right": lambda: p.view_yz(), "left": lambda: p.view_yz(negative=True),
                 "iso": lambda: p.view_isometric(), "fit": lambda: p.reset_camera()}
        if action in views:
            views[action]()
        elif action in ("roll", "roll_back"):
            p.renderer.GetActiveCamera().Roll(-90 if action == "roll" else 90)
        elif action in ("faster", "slower"):
            f = 1.25 if action == "faster" else 0.8
            self.cfg["speed"] = float(min(max(self.cfg["speed"] * f, 0.1), 5.0))
            _save_cfg(self.cfg)
            self._status(f"3D mouse speed {self.cfg['speed']:.2f}")
            self._refresh_dialog()
            return
        elif action.startswith("toggle_"):
            key = {"pan": "pan", "rotation": "rotate", "dominant": "dominant"}[action[7:]]
            self.cfg[key] = not self.cfg[key]
            if key == "pan":                 # the Pan/Zoom button switches both
                self.cfg["zoom"] = self.cfg["pan"]
            _save_cfg(self.cfg)
            self._status("3D mouse: " + ", ".join(
                [f"pan/zoom {'on' if self.cfg['pan'] else 'off'}",
                 f"rotation {'on' if self.cfg['rotate'] else 'off'}",
                 f"dominant axis {'on' if self.cfg['dominant'] else 'off'}"]))
            self._refresh_dialog()
            return
        elif action == "settings":
            return self.show_settings()
        p.renderer.ResetCameraClippingRange()
        p.render()

    # ---- settings dialog -----------------------------------------------------------

    def show_settings(self):
        if self.dialog is None:
            self.dialog = SettingsDialog(self, self.win)
        self.dialog.load()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def _refresh_dialog(self):
        if self.dialog is not None and self.dialog.isVisible():
            self.dialog.load()


class CentreBar(QtWidgets.QWidget):
    """A bar that fills from the middle: left for negative, right for positive."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.value = 0.0
        self.setFixedHeight(12)
        self.setMinimumWidth(160)

    def set(self, v):
        v = max(-1.0, min(1.0, float(v)))
        if v != self.value:
            self.value = v
            self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        r = self.rect().adjusted(0, 0, -1, -1)
        on = self.isEnabled()
        p.setPen(QtGui.QColor("#9a9da3" if on else "#c8cacf"))
        p.setBrush(QtGui.QColor("#f2f3f5" if on else "#e6e7ea"))
        p.drawRect(r)
        mid = r.left() + r.width() // 2
        p.drawLine(mid, r.top(), mid, r.bottom())
        if on and self.value:
            w = int(round(abs(self.value) * r.width() / 2))
            x = mid if self.value > 0 else mid - w
            p.fillRect(QtCore.QRect(x, r.top() + 2, w, r.height() - 3),
                       QtGui.QColor("#2e9e46"))
        p.end()


class SettingsDialog(QtWidgets.QDialog):
    AXES = (("pan_x", "Pan left / right", "invert_pan_x"),
            ("pan_y", "Pan up / down", "invert_pan_y"),
            ("zoom", "Zoom (push / pull)", "invert_zoom"),
            ("tilt", "Tilt forward / back", "invert_tilt"),
            ("spin", "Spin (twist)", "invert_spin"),
            ("roll", "Roll left / right", "invert_roll"))

    def __init__(self, ctl, parent):
        super().__init__(parent)
        self.ctl = ctl
        self.setWindowTitle("3D mouse")
        self.setModal(False)
        v = QtWidgets.QVBoxLayout(self)
        self.state_label = QtWidgets.QLabel()
        self.state_label.setWordWrap(True)
        self.state_label.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(self.state_label)

        form = QtWidgets.QFormLayout()
        self.speed = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed.setRange(10, 500)
        self.speed.valueChanged.connect(self._changed)
        self.speed_val = QtWidgets.QLabel()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.speed, 1)
        row.addWidget(self.speed_val)
        form.addRow("Speed", row)
        self.dead = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.dead.setRange(0, 30)
        self.dead.setToolTip("How far the cap must move before anything happens")
        self.dead.valueChanged.connect(self._changed)
        form.addRow("Dead zone", self.dead)
        v.addLayout(form)

        boxes = QtWidgets.QHBoxLayout()
        self.chk = {}
        for key, text in (("pan", "Pan"), ("zoom", "Zoom"), ("rotate", "Rotate"),
                          ("dominant", "Dominant axis only")):
            c = QtWidgets.QCheckBox(text)
            c.toggled.connect(self._changed)
            self.chk[key] = c
            boxes.addWidget(c)
        v.addLayout(boxes)

        grid = QtWidgets.QGridLayout()
        grid.addWidget(QtWidgets.QLabel("<b>Motion</b>"), 0, 0)
        grid.addWidget(QtWidgets.QLabel("<b>Live</b>"), 0, 1)
        grid.addWidget(QtWidgets.QLabel("<b>Reverse</b>"), 0, 2)
        self.bars = {}
        for i, (key, text, inv) in enumerate(self.AXES, 1):
            grid.addWidget(QtWidgets.QLabel(text), i, 0)
            bar = CentreBar(self)
            self.bars[key] = bar
            grid.addWidget(bar, i, 1)
            c = QtWidgets.QCheckBox()
            c.toggled.connect(self._changed)
            self.chk[inv] = c
            grid.addWidget(c, i, 2, QtCore.Qt.AlignCenter)
        v.addLayout(grid)
        self.button_label = QtWidgets.QLabel("Last button: -")
        v.addWidget(self.button_label)
        note = QtWidgets.QLabel(
            "<small>The model follows the cap: push it the way you want the model to go."
            " Buttons: <i>Fit</i>, <i>T</i>/<i>F</i>/<i>R</i> views, <i>Iso</i>, <i>Roll</i>,"
            " <i>+</i>/<i>-</i> speed, <i>Rotation</i>, <i>Pan/Zoom</i> and <i>Dominant</i>"
            " switch those motions, <i>Menu</i> opens this window. On a two-button mouse:"
            " left = Fit, right = Isometric.<br>If the view moves twice as much as expected,"
            " the 3Dconnexion driver is also sending scroll or key presses: set its profile"
            " for Python to do nothing.</small>")
        note.setWordWrap(True)
        note.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(note)
        bb = QtWidgets.QHBoxLayout()
        self.reconnect = QtWidgets.QPushButton("Look for the device again", self)
        self.reconnect.clicked.connect(lambda _=False: self.ctl.connect_device())
        self.install = QtWidgets.QPushButton("Install 3D mouse support", self)
        self.install.setToolTip("Installs the small hidapi package into this Python")
        self.install.clicked.connect(lambda _=False: self._install())
        reset = QtWidgets.QPushButton("Defaults", self)
        reset.clicked.connect(lambda _=False: self._defaults())
        close = QtWidgets.QPushButton("Close", self)
        close.clicked.connect(lambda _=False: self.close())
        bb.addWidget(self.install)
        bb.addWidget(self.reconnect)
        bb.addStretch(1)
        bb.addWidget(reset)
        bb.addWidget(close)
        v.addLayout(bb)
        self._loading = False

    def load(self):
        self._loading = True
        cfg = self.ctl.cfg
        self.speed.setValue(int(round(cfg["speed"] * 100)))
        self.speed_val.setText(f"{cfg['speed']:.2f}")
        self.dead.setValue(int(round(cfg["deadzone"] * 100)))
        for k, c in self.chk.items():
            c.setChecked(bool(cfg[k]))
        self._loading = False
        if self.ctl.dev is not None:
            self.state_label.setText(f"<b>{self.ctl.dev.name}</b> connected. Move the cap"
                                     " and the bars below should follow.")
            self.reconnect.setEnabled(False)
        else:
            self.state_label.setText(f"<b>No 3D mouse</b>: {self.ctl.reason}.")
            self.reconnect.setEnabled(SM.available())
        connected = self.ctl.dev is not None
        self.install.setVisible(not SM.available())
        self.reconnect.setVisible(SM.available())
        for bar in self.bars.values():
            bar.setEnabled(connected)
            if not connected:
                bar.set(0)

    def _install(self):
        from .common import offer_install

        if offer_install(self, ["hid"], "3D mouse", "3D mouse support"):
            self.ctl.start()
            self.load()
            if self.ctl.dev is None:
                self.state_label.setText("<b>Installed.</b> No 3D mouse found yet - plug it"
                                         " in, or press <i>Look for the device again</i>.")

    def _changed(self, *a):
        if self._loading:
            return
        cfg = self.ctl.cfg
        cfg["speed"] = self.speed.value() / 100.0
        self.speed_val.setText(f"{cfg['speed']:.2f}")
        cfg["deadzone"] = self.dead.value() / 100.0
        for k, c in self.chk.items():
            cfg[k] = c.isChecked()
        _save_cfg(cfg)

    def _defaults(self):
        self.ctl.cfg.clear()
        self.ctl.cfg.update(SM.DEFAULTS)
        _save_cfg(self.ctl.cfg)
        self.load()

    def show_state(self, state, pressed):
        m = SM.screen_motion(state.t, state.r, dict(self.ctl.cfg, pan=True, zoom=True,
                                                    rotate=True, dominant=False))
        for k, bar in self.bars.items():
            bar.set(m[k])
        if pressed:
            self.button_label.setText("Last button: " + ", ".join(pressed))
