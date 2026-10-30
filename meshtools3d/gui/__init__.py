"""The window. Importing this needs Qt (pyvistaqt + PySide6 or PyQt)."""

import sys


def run_gui(path=None, out=None):
    from qtpy import QtWidgets

    from .. import APP_NAME
    from .common import install_error_handler
    from .window import AlignWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    install_error_handler(APP_NAME)
    win = AlignWindow(path, out)
    win.show()
    code = app.exec_() if hasattr(app, "exec_") else app.exec()
    del win
    return code
