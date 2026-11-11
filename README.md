# 3D Mesh Tools 2.3.0

Check, repair, level, flatten, square up, measure, scale, re-origin and shrink STL meshes
from 3D scans - and compare them with a CAD export or another mesh. Full guide: https://3dmeshtools.com

## Install

```
python -m pip install numpy scipy pyvista pyvistaqt pyside6
python -m pip install pymeshlab     # optional: clean, topology-preserving file-size reduction
python -m pip install hidapi        # optional: 3Dconnexion 3D mouse (SpaceMouse, SpacePilot...)
```

## Run

```
python 3dmeshtools.py                 # opens the window
python 3dmeshtools.py part.stl        # opens the window with a file
python 3dmeshtools.py --help          # command-line (batch) options

python 3dmeshcompare.py               # compare a scan with a reference mesh
python 3dmeshcompare.py ref.stl scan.stl --tol 0.1 --report report.html
```

Keep `3dmeshtools.py` and `3dmeshcompare.py` next to the `meshtools3d` folder.

## Layout

```
3dmeshtools.py      launcher: 3D Mesh Tools (window or CLI)
3dmeshcompare.py    launcher: 3D Mesh Compare (window or CLI)
meshtools3d/
    geometry.py         planes, RANSAC, 4x4 transforms
    measure.py          distances, angles, circles through 3 points
    flatten.py          snap a rough face onto its plane
    reduce.py           reduction to a target STL size (VTK, or MeshLab if installed)
    reduce_worker.py    runs a reduction in its own process (window stays responsive)
    repair.py           health report, small-piece removal, hole filling
    deviation.py        how far the mesh has moved from the original
    history.py          undo history (big snapshots kept on disk, not in memory)
    files.py            reading/writing meshes and matrices
    compare.py          alignment (3 point pairs, automatic best fit / ICP), deviation, stats
    compare_worker.py   runs alignment + deviation in its own process, across CPU cores
    compare_cli.py      command line for 3D Mesh Compare
    section.py          cross-sections through reference and part (window, report, CLI)
    report.py           HTML deviation report
    spacemouse.py       3D mouse: reads 3Dconnexion devices over USB HID, moves the camera
    cli.py              command-line interface
    gui/                the Qt windows: window.py, compare_window.py, dialogs.py, worker.py,
                        text.py, common.py (recent files, drag and drop, report branding)
tests/                  python -m pytest tests
```

## Development

```
python -m pip install -r requirements-dev.txt
python -m pytest tests                       # core tests (no window needed)
RUN_GUI_TESTS=1 python -m pytest tests -m gui   # also open the real windows (needs a display)
```

Every push runs the tests on GitHub Actions (`.github/workflows/tests.yml`): the core tests
on Windows, macOS and Linux with Python 3.10 and 3.13, a pyflakes check, and a smoke test
that opens both windows on Linux under a virtual display.
