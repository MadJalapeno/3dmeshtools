"""
PyInstaller runtime hook: runs before the program's own code in the packaged build.

- qtpy picks PySide6 (the only Qt binding shipped).
- A windowed program has no console, so sys.stdout / sys.stderr can be None and a stray
  print() would crash it: send them to os.devnull instead.
MPLBACKEND is deliberately left alone: 3D Mesh Compare embeds QtAgg canvases.
"""

import os
import sys

os.environ.setdefault("QT_API", "pyside6")

for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is None:
        setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))
