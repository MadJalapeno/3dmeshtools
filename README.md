# 3D Mesh Tools 2.4.0

Check, repair, level, flatten, square up, measure, scale, re-origin and shrink STL meshes
from 3D scans - and compare them with a CAD export or another mesh. Full guide: https://3dmeshtools.com

## Install

```
python -m pip install numpy scipy pyvista pyvistaqt pyside6
python -m pip install pymeshlab     # optional: clean, topology-preserving file-size reduction
python -m pip install hidapi        # optional: 3Dconnexion 3D mouse (SpaceMouse, SpacePilot...)
python -m pip install mcp cadquery-ocp   # optional: MCP server for Claude, STEP section export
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

## Use it from Claude (MCP server)

`python 3dmeshtools.py --mcp` runs an MCP server, so Claude can open, check, repair, reduce,
compare and section meshes, look at them, write deviation reports and export sections as
flat STEP surfaces, without a window. Needs `pip install mcp` (and `cadquery-ocp` for STEP).

Claude Desktop: Settings > Developer > Edit Config, and add (use your own paths):

```json
{
  "mcpServers": {
    "3dmeshtools": {
      "command": "C:\\Users\\you\\AppData\\Local\\Programs\\Python\\Python313\\python.exe",
      "args": ["C:\\Users\\you\\3dmeshtools\\3dmeshtools.py", "--mcp"]
    }
  }
}
```

Claude Code: `claude mcp add 3dmeshtools -- python /path/to/3dmeshtools.py --mcp`

Tools: open_mesh, list_meshes, check_mesh, repair_mesh, reduce_mesh, transform_mesh,
compare_meshes, view_mesh, section, section_series, export_sections_step,
deviation_report, save_mesh, undo, close_mesh.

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
    step_sections.py    sections as flat STEP faces (OpenCASCADE)
    mcp_server.py       MCP server: Claude can check, repair, compare, section and export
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
