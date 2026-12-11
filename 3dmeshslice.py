#!/usr/bin/env python3
"""
3D Mesh Slice - slice a scan into STEP surfaces: flat slices, radial planes
around an axis, or cylindrical rings, with a preview.

Run this file:
    python 3dmeshslice.py                  opens the window
    python 3dmeshslice.py scan.stl         opens the window with a file
    python 3dmeshslice.py --help           command-line options (batch)
    python 3dmeshslice.py --mcp            MCP server for Claude (same as 3dmeshtools.py --mcp)

Keep it next to the "meshtools3d" folder - that's where the program lives.
Requires: python -m pip install numpy scipy pyvista pyvistaqt pyside6 shapely cadquery-ocp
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
    needed = ["numpy", "pyvista", "shapely", "OCP"] + (["pyvistaqt", "qtpy"] if gui else [])
    missing = []
    for mod in needed:
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        print(f"Missing Python packages ({', '.join(missing)}) for this Python:\n  "
              f"{sys.executable}\n\nInstall them with:\n  \"{sys.executable}\" -m pip install"
              " numpy scipy pyvista pyvistaqt pyside6 shapely cadquery-ocp")
        _pause()
        sys.exit(1)
    try:
        import meshtools3d  # noqa: F401
    except ImportError:
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshslice.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
        _pause()
        sys.exit(1)


if __name__ == "__main__":
    if "--mcp" in sys.argv[1:]:
        # the MCP conversation runs over stdin/stdout: never pause for input here
        import importlib.util

        if importlib.util.find_spec("mcp") is None:
            sys.stderr.write("The MCP server needs the 'mcp' package:\n  \"%s\" -m pip"
                             " install mcp\n" % sys.executable)
            sys.exit(1)
        from meshtools3d.mcp_server import main as mcp_main

        mcp_main()
        sys.exit(0)
    batch_flags = {"--step", "--list", "--help", "-h", "--version"}
    gui = not any(a.split("=")[0] in batch_flags for a in sys.argv[1:])
    try:
        _check_deps(gui)
        from meshtools3d.slice_cli import main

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
