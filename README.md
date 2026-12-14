# 3D Mesh Tools 2.5.3

Check, repair, level, flatten, square up, measure, scale, re-origin and shrink STL meshes
from 3D scans, compare them with a CAD export or another mesh, and cut them into sections as
STEP surfaces. Full guide: https://3dmeshtools.com

Three programs share the `meshtools3d` package:

- **3D Mesh Tools** (`3dmeshtools.py`) - check, repair, level, position and reduce a scan
- **3D Mesh Compare** (`3dmeshcompare.py`) - deviation of a scan from a reference, with reports
- **3D Mesh Sections** (`3dmeshsections.py`) - cut a scan into sections as STEP surfaces: flat sections every
  X mm, flat planes every X degrees around an axis, or cylindrical rings around an axis

## Install

Just run one of the programs: if any packages are missing it lists them and offers to
install them for you. Or install them yourself:

```
python -m pip install numpy scipy pyvista pyvistaqt pyside6
python -m pip install pymeshlab     # optional: clean, topology-preserving file-size reduction
python -m pip install hidapi        # optional: 3Dconnexion 3D mouse (SpaceMouse, SpacePilot...)
python -m pip install shapely cadquery-ocp   # 3D Mesh Sections and STEP section export (~60 MB)
python -m pip install mcp           # optional: MCP server for Claude
```

## Run

```
python 3dmeshtools.py                 # opens the window
python 3dmeshtools.py part.stl        # opens the window with a file
python 3dmeshtools.py --help          # command-line (batch) options

python 3dmeshcompare.py               # compare a scan with a reference mesh
python 3dmeshcompare.py ref.stl scan.stl --tol 0.1 --report report.html

python 3dmeshsections.py                 # cut a scan into sections as STEP surfaces
python 3dmeshsections.py scan.stl --mode rings --axis Z --spacing 5 --step rings.step
python 3dmeshsections.py scan.stl --mode radial --axis X --centre middle --angle 30 --step r.step
python 3dmeshsections.py scan.stl --mode parallel --axis Y --spacing 10 --step sections.step
```

Keep the three `.py` launchers next to the `meshtools3d` folder.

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
section_set_preview, export_section_set_step, deviation_report, save_mesh, undo, close_mesh.
`3dmeshsections.py --mcp` starts the same server.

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
    section_sets.py          3D Mesh Sections: parallel / radial / ring cut sets, cylindrical faces
    sections_cli.py        3D Mesh Sections command line
    mcp_server.py       MCP server: Claude can check, repair, compare, section and export
    cli.py              command-line interface
    gui/                the Qt windows: window.py, compare_window.py, sections_window.py,
                        dialogs.py, worker.py, spacemouse.py, text.py, common.py (recent
                        files, drag and drop, report branding)
tests/                  python -m pytest tests
packaging/              the Windows installer (PyInstaller + Inno Setup): see below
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

## Building the Windows installer

One `setup.exe` installs the whole suite - 3D Mesh Tools, 3D Mesh Compare, 3D Mesh Sections
and the command-line program `3dmeshtools-cli.exe` (batch use and `--mcp`) - with a
Start-menu shortcut for each and an uninstaller. Users need no Python.

```
py -3.13 -m venv .venv-build
.venv-build\Scripts\python -m pip install -r packaging/requirements-build.txt
winget install --id JRSoftware.InnoSetup -e --scope user      # once: Inno Setup 6

.venv-build\Scripts\python packaging/build.py --installer      # -> dist\installer\
.venv-build\Scripts\python packaging/smoke.py --installer dist\installer\3DMeshTools-<version>-setup.exe
```

`smoke.py` installs the setup.exe into a temporary folder, does real work with every
program (reduce, compare with a report, STEP rings, MCP, the windows start), checks the
icons, then uninstalls it. Run it before every release: the build lists some VTK modules
by hand (`packaging/app.spec`), so upgrading VTK or PyVista can need an addition there.

- `packaging/app.spec` - what goes into the build, and why the big libraries aren't
  collected whole (that made it 1.4 GB)
- `packaging/installer.iss` - the installer (Inno Setup). Its `AppId` must never change.
- `packaging/make_icons.py` - makes `icon.ico`, `icon.icns` and `meshtools3d/icon.png`
  from `packaging/icon.svg`
- The installer isn't code-signed yet, so Windows SmartScreen warns before running it.
