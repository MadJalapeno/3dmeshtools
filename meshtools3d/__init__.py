"""
3D Mesh Tools - level, flatten, square up, scale, repair and shrink STL meshes from 3D scans.

Package layout
    geometry   planes, RANSAC, 4x4 transforms
    measure    angles, circles through 3 points
    flatten    snap a rough face onto its plane
    reduce     decimation to a target STL file size
    repair     health report, small-piece removal, hole filling
    deviation  how far the current mesh is from the original
    files      reading / writing meshes and matrices
    cli        command-line interface (no GUI needed)
    gui/       the Qt window (only imported when the GUI runs)
"""

__version__ = "2.4.0"
APP_NAME = "3D Mesh Tools"
APP_URL = "https://3dmeshtools.com"
