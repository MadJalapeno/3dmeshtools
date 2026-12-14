#!/usr/bin/env python3
"""
3D Mesh Sections - cut a scan into sections as STEP surfaces: flat sections, radial planes
around an axis, or cylindrical rings, with a preview.

Run this file:
    python 3dmeshsections.py                  opens the window
    python 3dmeshsections.py scan.stl         opens the window with a file
    python 3dmeshsections.py --help           command-line options (batch)
    python 3dmeshsections.py --mcp            MCP server for Claude (same as 3dmeshtools.py --mcp)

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
    try:
        from meshtools3d import deps
    except ImportError:
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshsections.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
        _pause()
        sys.exit(1)
    # anything missing: offer to install it now, then carry on
    if not deps.ensure(deps.CORE + (deps.GUI if gui else []) + deps.SECTIONS, "3D Mesh Sections"):
        _pause()
        sys.exit(1)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()   # packaged build: process-pool children start here
    if sys.argv[1:2] == ["--worker"]:  # hidden: a helper process (see deps.worker_command)
        from meshtools3d.deps import run_worker

        sys.exit(run_worker(sys.argv[2:]))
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
        from meshtools3d.sections_cli import main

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
