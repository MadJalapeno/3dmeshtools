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
    try:
        from meshtools3d import deps
    except ImportError:
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshcompare.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
        _pause()
        sys.exit(1)
    # anything missing: offer to install it now, then carry on
    if not deps.ensure(deps.CORE + (deps.GUI if gui else []), "3D Mesh Compare"):
        _pause()
        sys.exit(1)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()   # packaged build: process-pool children start here
    if sys.argv[1:2] == ["--worker"]:  # hidden: a helper process (see deps.worker_command)
        from meshtools3d.deps import run_worker

        sys.exit(run_worker(sys.argv[2:]))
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
