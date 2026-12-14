"""
Checking for - and installing - the Python packages the programs need.

Standard library only: this runs before anything else is known to be installed.
"""

import importlib
import importlib.util
import subprocess
import sys

# what to import -> what to pip install
PIP_NAME = {
    "numpy": "numpy", "scipy": "scipy", "pyvista": "pyvista", "pyvistaqt": "pyvistaqt",
    "qtpy": "qtpy", "matplotlib": "matplotlib", "shapely": "shapely", "OCP": "cadquery-ocp",
    "mcp": "mcp", "hid": "hidapi", "pymeshlab": "pymeshlab",
}
SIZE_NOTE = {"OCP": "the CAD kernel for STEP files, about 60 MB",
             "pymeshlab": "about 280 MB"}

CORE = ["numpy", "scipy", "pyvista", "matplotlib"]
GUI = ["pyvistaqt", "qtpy"]
SECTIONS = ["shapely", "OCP"]

# Helper processes that the launchers run with the hidden "--worker NAME" option
WORKERS = ("reduce", "compare")


def frozen():
    """True in a packaged (PyInstaller) build: there's no pip and no 'python -m'."""
    return bool(getattr(sys, "frozen", False))


def worker_command(name, *args):
    """
    Command line that runs helper process `name` ("reduce" or "compare") with `args`.
    In a packaged build sys.executable is the program itself, so it's started again
    with the hidden --worker option; otherwise as "python -m meshtools3d.NAME_worker".
    """
    if name not in WORKERS:
        raise ValueError(f"unknown worker: {name}")
    args = [str(a) for a in args]
    if frozen():
        return [sys.executable, "--worker", name, *args]
    return [sys.executable, "-m", f"meshtools3d.{name}_worker", *args]


def run_worker(argv):
    """
    Run a helper process for a launcher. argv is everything after "--worker":
    [NAME, args...]. Returns the exit code.
    """
    if not argv or argv[0] not in WORKERS:
        sys.stderr.write(f"--worker needs one of: {', '.join(WORKERS)}\n")
        return 2
    name = argv[0]
    module = importlib.import_module(f"meshtools3d.{name}_worker")
    return module.main([f"{name}_worker"] + list(argv[1:]))   # main() reads argv[1:]


def _present(module):
    try:
        return importlib.util.find_spec(module) is not None
    except Exception:
        return False


def missing(modules):
    """The modules from the list that aren't installed, plus a Qt library if a window is
    needed and there's none."""
    out = [m for m in modules if not _present(m)]
    if "qtpy" in modules and not any(_present(q) for q in ("PySide6", "PyQt5", "PyQt6")):
        out.append("PySide6")
    return out


def pip_names(modules):
    return [PIP_NAME.get(m, m.lower()) for m in modules]


def install(modules, quiet=False):
    """pip install the packages for these modules into this Python. Returns True if they
    can all be imported afterwards. Tries a per-user install if the normal one isn't
    allowed (e.g. Python installed for all users). A packaged build can't install
    anything: returns False."""
    if frozen():
        return False
    pkgs = pip_names(modules)
    base = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    if quiet:
        base.append("-q")
    for extra in ([], ["--user"]):
        try:
            r = subprocess.run(base + extra + pkgs)
        except Exception as e:
            print(f"Couldn't run pip: {e}")
            return False
        importlib.invalidate_caches()
        if r.returncode == 0 and not missing(modules):
            return True
    return not missing(modules)


def ensure(modules, app_name, ask=input):
    """
    Make sure the modules are installed: if some aren't, say which, offer to install them
    and do it. Returns True when everything is there. For console launchers.
    A packaged build ships what it ships: nothing to check or install, returns True.
    """
    if frozen():
        return True
    need = missing(modules)
    if not need:
        return True
    names = pip_names(need)
    print(f"{app_name} needs some Python packages that aren't installed yet:\n")
    for m, n in zip(need, names):
        note = f"  ({SIZE_NOTE[m]})" if m in SIZE_NOTE else ""
        print(f"    {n}{note}")
    print(f"\nfor this Python: {sys.executable}\n")
    try:
        answer = ask("Install them now? [Y/n] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        answer = "n"
    if answer not in ("", "y", "yes"):
        print("\nTo install them yourself, run:\n"
              f"  \"{sys.executable}\" -m pip install {' '.join(names)}")
        return False
    print()
    if install(need):
        print("\nDone - starting " + app_name + "...\n")
        return True
    print("\nThe install didn't finish. Common causes: no internet connection, or this"
          " Python is too new for one of the packages (Python 3.10 to 3.13 are safest).\n"
          f"You can try again with:\n  \"{sys.executable}\" -m pip install {' '.join(names)}")
    return False
