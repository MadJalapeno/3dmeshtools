#!/usr/bin/env python3
"""
3D Mesh Tools - level, flatten, square up, scale, repair and shrink STL meshes from 3D scans.

Run this file:
    python 3dmeshtools.py                 opens the window (with a file browser)
    python 3dmeshtools.py part.stl        opens the window with a file
    python 3dmeshtools.py --help          command-line options (batch processing)
    python 3dmeshtools.py --mcp           MCP server, so Claude can process meshes (pip install mcp)

Keep it next to the "meshtools3d" folder - that's where the program lives.
Requires: python -m pip install numpy pyvista pyvistaqt pyside6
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
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshtools.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
        _pause()
        sys.exit(1)
    # anything missing: offer to install it now, then carry on
    if not deps.ensure(deps.CORE + (deps.GUI if gui else []), "3D Mesh Tools"):
        _pause()
        sys.exit(1)


def _run_mcp():
    """MCP server for Claude and other AI clients. stdin/stdout carry the MCP conversation,
    so never pause for input here; problems go to stderr (the client's log)."""
    import importlib.util

    if importlib.util.find_spec("mcp") is None:
        sys.stderr.write("The MCP server needs the 'mcp' package:\n  \"%s\" -m pip install"
                         " mcp\n" % sys.executable)
        sys.exit(1)
    from meshtools3d.mcp_server import main

    main()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()   # packaged build: process-pool children start here
    if sys.argv[1:2] == ["--worker"]:  # hidden: a helper process (see deps.worker_command)
        from meshtools3d.deps import run_worker

        sys.exit(run_worker(sys.argv[2:]))
    if "--mcp" in sys.argv[1:]:
        _run_mcp()
        sys.exit(0)
    batch_flags = {"--info", "--remove-pieces", "--fill-holes", "--auto", "--target-mb",
                   "--apply-matrix", "--center", "--help", "-h", "--version"}
    gui = not any(a.split("=")[0] in batch_flags for a in sys.argv[1:])
    try:
        _check_deps(gui)
        from meshtools3d.cli import main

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
