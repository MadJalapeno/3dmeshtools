"""The window. Importing this needs Qt (pyvistaqt + PySide6 or PyQt)."""

import sys


def run_gui(path=None, out=None):
    from qtpy import QtWidgets

    from .window import AlignWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = AlignWindow(path, out)
    win.show()
    return app.exec_() if hasattr(app, "exec_") else app.exec()
