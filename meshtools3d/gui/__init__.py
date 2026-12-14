"""The window. Importing this needs Qt (pyvistaqt + PySide6 or PyQt)."""

import sys


def run_gui(path=None, out=None):
    from qtpy import QtWidgets

    from .. import APP_NAME
    from .common import install_error_handler, run_and_exit, set_app_icon
    from .window import AlignWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    set_app_icon(app)
    install_error_handler(APP_NAME)
    win = AlignWindow(path, out)
    win.show()
    return run_and_exit(app, win)
