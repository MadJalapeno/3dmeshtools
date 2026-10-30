#!/usr/bin/env python3
"""
3D Mesh Compare - align a scan (or any mesh) to a reference mesh and map
the deviation, with statistics, point callouts and an HTML report.

Run this file:
    python 3dmeshcompare.py                          opens the window
    python 3dmeshcompare.py reference.stl scan.stl   opens the window with both files
    python 3dmeshcompare.py --help                   command-line options (batch)

Keep it next to the "meshtools3d" folder - that's where the program lives.
Requires: python -m pip install numpy scipy pyvista pyvistaqt pyside6
https://3dmeshtools.com
"""

import sys


def _pause(msg="\nPress Enter to close..."):
    """Keep a double-clicked console window open so errors can be read."""
    try:
        input(msg)
    except Exception:
        pass


def _check_deps(gui):
    needed = ["numpy", "pyvista"] + (["pyvistaqt", "qtpy"] if gui else [])
    missing = []
    for mod in needed:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        print(f"Missing Python packages ({', '.join(missing)}) for this Python:\n  "
              f"{sys.executable}\n\nInstall them with:\n  \"{sys.executable}\" -m pip install"
              " numpy scipy pyvista pyvistaqt pyside6")
        _pause()
        sys.exit(1)
    try:
        import meshtools3d  # noqa: F401
    except ImportError:
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshtools.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
        _pause()
        sys.exit(1)


if __name__ == "__main__":
    batch_flags = {"--align", "--report", "--save-aligned", "--csv", "--help", "-h",
                   "--version"}
    gui = not any(a.split("=")[0] in batch_flags for a in sys.argv[1:])
    try:
        _check_deps(gui)
        from meshtools3d.compare_cli import main

        sys.exit(main())
    except SystemExit as e:
        if e.code not in (0, None):
            _pause()
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        _pause()
        sys.exit(1)
