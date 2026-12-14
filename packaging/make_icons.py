"""
Make the program icons from packaging/icon.svg (the 3DScanPost favicon).

    python packaging/make_icons.py

Writes (all committed, so a build doesn't need to run this):
    packaging/icon.ico       Windows: the programs and the installer (16-256 px)
    packaging/icon.icns      macOS app bundles (16-1024 px)
    meshtools3d/icon.png     the windows' title-bar / taskbar icon (256 px)

Each size is drawn from the SVG directly (not scaled down from a big picture), so the
small sizes stay sharp. Needs PySide6 (QtSvg) and Pillow.
"""

import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "packaging" / "icon.svg"
ICO_SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]
ICNS_SIZES = [16, 32, 64, 128, 256, 512, 1024]


def render(renderer, size):
    """The SVG drawn at size x size pixels, as a Pillow RGBA image."""
    from PIL import Image
    from PySide6 import QtCore, QtGui

    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(img)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")


def main():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")   # no window needed
    from PySide6 import QtGui, QtSvg

    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication(sys.argv)
    app.setApplicationName("make_icons")     # (kept in a variable: Qt needs it alive)
    renderer = QtSvg.QSvgRenderer(str(SVG))
    if not renderer.isValid():
        raise SystemExit(f"can't read {SVG}")

    ico = [render(renderer, s) for s in ICO_SIZES]
    out = ROOT / "packaging" / "icon.ico"
    ico[-1].save(out, format="ICO", sizes=[(s, s) for s in ICO_SIZES], append_images=ico[:-1])
    print(f"{out}  ({', '.join(map(str, ICO_SIZES))} px)")

    icns = [render(renderer, s) for s in ICNS_SIZES]
    out = ROOT / "packaging" / "icon.icns"
    icns[-1].save(out, format="ICNS", append_images=icns[:-1])
    print(f"{out}  ({', '.join(map(str, ICNS_SIZES))} px)")

    out = ROOT / "meshtools3d" / "icon.png"
    render(renderer, 256).save(out, optimize=True)
    print(f"{out}  (256 px)")


if __name__ == "__main__":
    main()
