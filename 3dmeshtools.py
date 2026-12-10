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
              " numpy pyvista pyvistaqt pyside6")
        _pause()
        sys.exit(1)
    try:
        import meshtools3d  # noqa: F401
    except ImportError:
        print("Can't find the 'meshtools3d' folder. Keep 3dmeshtools.py in the same folder as"
              " 'meshtools3d' (unzip the whole download).")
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
