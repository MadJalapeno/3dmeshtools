# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for 3D Mesh Tools: three window programs plus a command-line program,
sharing one folder ("onedir" - never onefile: the libraries are far too big to unpack on
every start).

    python packaging/build.py            (add --installer for the Windows setup.exe)

Everything is included: pymeshlab too (MeshLab's reduction that keeps a mesh intact).
PyInstaller can't cross-compile: this builds for the OS it runs on.
"""

import importlib.util
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = os.path.dirname(SPECPATH)          # the repo: launchers + meshtools3d/
APP = "3D Mesh Tools"                     # the shared output folder
ICON_ICO = os.path.join(SPECPATH, "icon.ico")      # made by make_icons.py
ICON_ICNS = os.path.join(SPECPATH, "icon.icns")

# (program name, launcher script, console window?)
PROGRAMS = [
    ("3D Mesh Tools", "3dmeshtools.py", False),
    ("3D Mesh Compare", "3dmeshcompare.py", False),
    ("3D Mesh Sections", "3dmeshsections.py", False),
    ("3dmeshtools-cli", "3dmeshtools.py", True),    # command line, batch and --mcp
]
SCRIPTS = sorted({script for _, script, _ in PROGRAMS})

# ---------------------------------------------------------------------------------------
# What goes in, and why the big libraries are NOT collected whole
#
# collect_all() on PySide6, qtpy or vtkmodules takes every Qt / VTK module there is
# (QtWebEngine, Qt3D, Qt Quick, every VTK reader...): about 1.4 GB. Instead:
#   Qt    PyInstaller's own PySide6 hooks collect only the Qt modules that are imported:
#         the programs use QtCore, QtGui, QtWidgets, QtOpenGL, QtOpenGLWidgets (and
#         matplotlib's Qt canvas QtSvg).
#   VTK   PyVista imports VTK modules lazily, by name, so PyInstaller can't see them:
#         VTK_MODULES lists them. The contrib hooks add each one's dependencies and DLLs.
#         The list is every module the full test suite (windows included) loads, plus
#         every module PyVista refers to, minus file readers for formats these programs
#         never open (Exodus, CGNS, SEG-Y, MINC, Xdmf, Fluent, HDF, EnSight...), which
#         would bring HDF5/NetCDF with them. If a frozen program fails with
#         "No module named 'vtkmodules.vtkXxx'", add vtkXxx here.
# The smaller packages (shapely, OCP, mcp, hid, pymeshlab) are still collected whole.
# ---------------------------------------------------------------------------------------

VTK_MODULES = [
    "vtkChartsCore", "vtkCommonColor", "vtkCommonComputationalGeometry", "vtkCommonCore",
    "vtkCommonDataModel", "vtkCommonExecutionModel", "vtkCommonMath", "vtkCommonMisc",
    "vtkCommonSystem", "vtkCommonTransforms", "vtkFiltersCellGrid", "vtkFiltersCore",
    "vtkFiltersExtraction", "vtkFiltersFlowPaths", "vtkFiltersGeneral",
    "vtkFiltersGeometry", "vtkFiltersHybrid", "vtkFiltersModeling", "vtkFiltersParallel",
    "vtkFiltersParallelDIY2", "vtkFiltersPoints", "vtkFiltersPython", "vtkFiltersSources",
    "vtkFiltersStatistics", "vtkFiltersTexture", "vtkFiltersVerdict", "vtkIOCellGrid",
    "vtkIOCore", "vtkIOExport", "vtkIOGeometry", "vtkIOImage", "vtkIOLegacy", "vtkIOPLY",
    "vtkIOParallelXML", "vtkIOXML", "vtkImagingCore", "vtkImagingFourier",
    "vtkImagingGeneral", "vtkImagingHybrid", "vtkImagingMath", "vtkImagingMorphological",
    "vtkImagingSources", "vtkImagingStencil", "vtkInteractionStyle",
    "vtkInteractionWidgets", "vtkParallelCore", "vtkPythonContext2D",
    "vtkRenderingAnnotation", "vtkRenderingContext2D", "vtkRenderingContextOpenGL2",
    "vtkRenderingCore", "vtkRenderingFreeType", "vtkRenderingHyperTreeGrid",
    "vtkRenderingLabel", "vtkRenderingMatplotlib", "vtkRenderingOpenGL2", "vtkRenderingUI",
    "vtkRenderingVolume", "vtkRenderingVolumeOpenGL2", "vtkViewsContext2D", "vtkViewsCore",
]
QT_MODULES = ["QtCore", "QtGui", "QtWidgets", "QtOpenGL", "QtOpenGLWidgets", "QtSvg"]

# Never wanted: other Qt bindings, and big Qt modules nothing here uses (a safety net -
# nothing imports them now). qtpy imports QtDataVisualization only optionally.
# "vtk" is the all-in-one module that loads every VTK module there is: pyvista._vtk has
# "from vtk import *" only for type checkers (under TYPE_CHECKING, never run), but
# PyInstaller follows it and would take the whole of VTK (about 300 MB more).
EXCLUDES = ["vtk", "tkinter", "PyQt5", "PyQt6", "PySide2", "qtpy.QtDataVisualization"] + [
    f"PySide6.{m}" for m in (
        "QtWebEngineCore", "QtWebEngineWidgets", "QtWebEngineQuick", "QtWebChannel",
        "QtWebSockets", "QtQml", "QtQuick", "QtQuick3D", "QtQuickWidgets", "Qt3DCore",
        "Qt3DRender", "Qt3DExtras", "QtMultimedia", "QtMultimediaWidgets", "QtPdf",
        "QtPdfWidgets", "QtCharts", "QtDataVisualization", "QtGraphs", "QtDesigner",
        "QtBluetooth", "QtLocation", "QtPositioning", "QtSensors", "QtSerialPort",
        "QtSpatialAudio", "QtTextToSpeech", "QtRemoteObjects", "QtScxml", "QtSql",
        "QtTest", "QtHelp", "QtUiTools")]

COLLECT_WHOLE = ["shapely", "OCP", "mcp", "pymeshlab"]
OPTIONAL = ["hid"]          # 3D mouse support; the build goes on without it, with a warning

# Submodules not to collect: they fail to import and abort the whole scan, and the
# programs don't use them. mcp.cli is mcp's developer command line (needs typer).
SKIP = {"mcp": ("mcp.cli",)}

# PyVista: its own (pure Python) modules, minus notebook/web/sample-data parts
PYVISTA_SKIP = ("pyvista.trame", "pyvista.jupyter", "pyvista.examples", "pyvista.demos",
                "pyvista.ext", "pyvista._cli")

datas = collect_data_files("pyvista", excludes=["examples/**"]) + [
    (os.path.join(ROOT, "meshtools3d", "icon.png"), "meshtools3d"),   # window icon
]
binaries = []
hiddenimports = (
    collect_submodules("meshtools3d")              # workers are imported by name
    + collect_submodules("pyvista", filter=lambda n: not n.startswith(PYVISTA_SKIP))
    + collect_submodules("pyvistaqt")
    + [f"vtkmodules.{m}" for m in VTK_MODULES]
    + ["vtkmodules.util.numpy_support", "vtkmodules.qt.QVTKRenderWindowInteractor"]
    + [f"qtpy.{m}" for m in QT_MODULES] + [f"PySide6.{m}" for m in QT_MODULES]
    + ["matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg"]
    + ["scipy.spatial"]
)


def _collect(module, required):
    if importlib.util.find_spec(module) is None:
        if required:
            raise SystemExit(f"{module} isn't installed in the build Python ({sys.executable})")
        print(f"WARNING: optional {module} isn't installed - this build won't include it")
        return
    skip = SKIP.get(module, ())
    try:
        d, b, h = collect_all(module, filter_submodules=lambda name: not any(
            name == s or name.startswith(s + ".") for s in skip))
    except Exception as e:  # e.g. a plain extension module, not a package (hidapi's hid)
        print(f"NOTE: collect_all({module!r}) not possible ({e}); adding it as an import")
        d, b, h = [], [], [module]
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h + [module])


for m in COLLECT_WHOLE:
    _collect(m, True)
for m in OPTIONAL:
    _collect(m, False)

a = Analysis(
    [os.path.join(ROOT, s) for s in SCRIPTS],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[os.path.join(SPECPATH, "rthook_env.py")],
    excludes=EXCLUDES,
    noarchive=True,          # Python code once in _internal, not copied into every program
)


def _unwanted(dest):
    """Files the hooks bring that these programs never use."""
    d = dest.replace("\\", "/").lower()
    if d.startswith("pyside6/translations/") and not d.rsplit("/", 1)[1].startswith("qtbase_"):
        return True          # translations of Qt modules not shipped (qtbase_* are kept)
    if d.endswith("opengl32sw.dll"):
        return True          # Qt's software OpenGL fallback: VTK draws with the system's
                             # (pymeshlab brings one too; it only reduces, never draws)
    if d.startswith("pymeshlab/") and d.endswith((".lib", ".exp", ".pdb")):
        return True          # pymeshlab's files for compiling against it (about 44 MB)
    return False


a.datas = [e for e in a.datas if not _unwanted(e[0])]
a.binaries = [e for e in a.binaries if not _unwanted(e[0])]
pyz = PYZ(a.pure)


def _scripts_for(script):
    """a.scripts holds the runtime hooks and all three launchers: give each program the
    hooks and only its own launcher."""
    others = {os.path.splitext(s)[0] for s in SCRIPTS if s != script}
    return [entry for entry in a.scripts if entry[0] not in others]


exes = []
for name, script, console in PROGRAMS:
    exes.append(EXE(
        pyz,
        _scripts_for(script),
        [],
        exclude_binaries=True,
        name=name,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=console,
        icon=ICON_ICO,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    ))

coll = COLLECT(
    *exes,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP,
)

if sys.platform == "darwin":
    # One .app per window program (unsigned for now). Not yet built or tested on macOS.
    for exe, (name, script, console) in zip(exes, PROGRAMS):
        if console:
            continue
        BUNDLE(
            exe,
            a.binaries,
            a.datas,
            name=f"{name}.app",
            icon=ICON_ICNS,
            bundle_identifier="com.3dmeshtools." + name.lower().replace(" ", ""),
            info_plist={"NSHighResolutionCapable": True},
        )
