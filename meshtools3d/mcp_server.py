"""
MCP server for 3D Mesh Tools: lets Claude (or any MCP client) check, repair, reduce,
transform, compare and section meshes, render views, write reports, and export sections
as flat STEP surfaces - all without a window.

Run it from an MCP client's config:
    python /path/to/3dmeshtools.py --mcp
Needs:  pip install mcp        (and cadquery-ocp for STEP export)

The server keeps meshes loaded between calls, by name. Typical use: line the scan up by
hand in 3D Mesh Tools or 3D Mesh Compare and save it, then let Claude do the rest.
"""

import io
import os
import sys
from pathlib import Path

import numpy as np

from . import APP_URL, __version__

import functools

try:                                                 # mcp 2.x
    from mcp.server.mcpserver import Image, MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:                                  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image
    from mcp.server.fastmcp.exceptions import ToolError

INSTRUCTIONS = f"""3D Mesh Tools {__version__} ({APP_URL}): mesh processing for 3D scans.
Open meshes with open_mesh (STL, PLY or OBJ); every other tool refers to them by name.
Units are whatever the file uses - almost always millimetres.
The user usually aligns and positions the scan by hand in the 3D Mesh Tools window first,
so don't move a mesh unless asked: transform_mesh and compare_meshes with align='auto'
change its position.
After compare_meshes, sections, views and exports of the compared part use its compared
(aligned) position and show the deviation from the reference.
Sections: pick a plane with axis + position (e.g. axis='Z', position=6), or with three
points on the mesh (points=[[x,y,z],[x,y,z],[x,y,z]]) plus an optional offset.
Use section_series to find good places to cut, section to look at one (it returns a
picture), and export_sections_step to write flat STEP faces for CAD.
Section sets (3D Mesh Sections): section_set_preview shows a set of cuts on the scan before anything is
made - parallel sections every N mm, radial planes every N degrees around an axis, or rings
(cylinders) every N mm of radius around an axis - and export_section_set_step writes them as
STEP surfaces (flat faces for parallel sections and radial planes, cylindrical faces for rings). Always show
the user section_set_preview's picture and get their OK before exporting a large set."""

mcp = _Server("3D Mesh Tools", instructions=INSTRUCTIONS)


def tool(fn):
    """Register a tool; any problem reaches the client as a readable message."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except MemoryError:
            raise ToolError("ran out of memory - close meshes you don't need, or reduce"
                            " the mesh first") from None
        except Exception as e:
            raise ToolError(str(e) or type(e).__name__) from e
    return mcp.tool()(run)


class _Session:
    def __init__(self):
        self.meshes = {}         # name -> dict(mesh, path, previous)
        self.compared = {}       # part name -> dict(ref, aligned, dev, tol, M, stats, how)
        self.folder = Path.home()


S = _Session()


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------

def _path(p, must_exist=False):
    path = Path(os.path.expandvars(os.path.expanduser(str(p).strip().strip('"'))))
    if not path.is_absolute():
        path = S.folder / path
    if must_exist and not path.exists():
        raise ValueError(f"file not found: {path}")
    return path


def _get(name):
    if name not in S.meshes:
        have = ", ".join(S.meshes) or "none open"
        raise ValueError(f"no mesh called '{name}' (open: {have})")
    return S.meshes[name]


def _set(name, mesh, keep_previous=True):
    entry = S.meshes[name]
    if keep_previous:
        entry["previous"] = entry["mesh"]
    entry["mesh"] = mesh
    return _invalidate(name)


def _invalidate(name):
    """
    Forget every comparison that a change to mesh `name` makes stale: its own (as the
    compared part) and those of any parts compared against it (as the reference).
    Returns a note for the tool's reply, or "".
    """
    notes = []
    if S.compared.pop(name, None) is not None:
        notes.append("Its comparison was cleared")
    parts = [p for p, c in S.compared.items() if c["ref"] == name]
    for part in parts:
        del S.compared[part]
    if parts:
        names = ", ".join(f"'{p}'" for p in parts)
        notes.append(f"the comparison of {names} against it was cleared")
    if not notes:
        return ""
    return "  (" + "; ".join(notes) + " - run compare_meshes again if needed.)"


def _view_mesh(name, use_compared=True):
    """(mesh, deviation or None, reference mesh or None, tolerance) for viewing/sections."""
    entry = _get(name)
    c = S.compared.get(name) if use_compared else None
    if c is not None:
        return c["aligned"], c["dev"], S.meshes[c["ref"]]["mesh"], c["tol"]
    return entry["mesh"], None, None, None


def _size(mesh):
    b = np.asarray(mesh.bounds)
    return f"{b[1] - b[0]:.3f} x {b[3] - b[2]:.3f} x {b[5] - b[4]:.3f}"


def _summary(name):
    from .reduce import stl_mb

    m = _get(name)["mesh"]
    b = np.round(np.asarray(m.bounds), 3)
    return (f"'{name}': {m.n_cells:,} triangles (~{stl_mb(m.n_cells):.1f} MB as STL), size"
            f" {_size(m)}, X {b[0]}..{b[1]}, Y {b[2]}..{b[3]}, Z {b[4]}..{b[5]}")


def _plane(axis, position, points, offset):
    from . import section as SEC

    if points:
        pts = np.asarray(points, float)
        if pts.shape != (3, 3):
            raise ValueError("points must be three [x, y, z] points")
        return SEC.moved(SEC.plane_from_3_points(*pts), float(offset or 0))
    if not axis or str(axis).upper() not in "XYZ" or len(str(axis)) != 1:
        raise ValueError("give axis ('X', 'Y' or 'Z') and position, or three points")
    if position is None:
        raise ValueError("give the position along the axis")
    return SEC.axis_plane(str(axis).upper(), float(position))


def _planes_from(sections, axis, start, end, count):
    from .step_sections import stack_planes

    planes = []
    for s in sections or []:
        planes.append(_plane(s.get("axis"), s.get("position"), s.get("points"),
                             s.get("offset", 0)))
    if count:
        planes += stack_planes(str(axis).upper(), float(start), float(end), int(count))
    if not planes:
        raise ValueError("give sections=[{axis, position}, ...] and/or axis, start, end,"
                         " count for a series")
    return planes


def _png_view(mesh, dev, tol, view, size):
    import pyvista as pv

    from .compare import tolerance_colormap
    from .report import _png, colour_limit

    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    if dev is not None:
        lim = colour_limit(dev, tol)
        m = mesh.copy(deep=False)
        m.point_data["deviation"] = np.asarray(dev)
        p.add_mesh(m, scalars="deviation", cmap=tolerance_colormap(tol, lim),
                   clim=(-lim, lim), specular=0.2,
                   scalar_bar_args={"title": "Deviation", "fmt": "%.3g", "color": "black",
                                    "vertical": True, "position_x": 0.86,
                                    "position_y": 0.15, "height": 0.7, "n_labels": 7})
    else:
        p.add_mesh(mesh, color="#d9c27a", specular=0.25, smooth_shading=False)
    p.add_axes(color="black")
    views = {"iso": p.view_isometric, "top": p.view_xy, "front": p.view_xz,
             "right": p.view_yz,
             "bottom": lambda: p.view_xy(negative=True),
             "back": lambda: p.view_xz(negative=True),
             "left": lambda: p.view_yz(negative=True)}
    if view not in views:
        raise ValueError(f"view must be one of {', '.join(views)}")
    views[view]()
    p.reset_camera()
    data = _png(p.screenshot(return_img=True))
    p.close()
    return data


# ---------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------

@tool
def open_mesh(path: str, name: str = "") -> str:
    """Open an STL, PLY or OBJ file. name: what to call it in later calls (default: the
    file name without extension). Relative paths are relative to the last opened file."""
    from .files import read_mesh

    p = _path(path, must_exist=True)
    mesh = read_mesh(str(p))
    name = name or p.stem
    S.meshes[name] = {"mesh": mesh, "path": str(p), "previous": None}
    extra = _invalidate(name)
    S.folder = p.parent
    return "Opened " + _summary(name) + extra


@tool
def list_meshes() -> str:
    """The meshes open in this session, with sizes and any comparisons."""
    if not S.meshes:
        return "No meshes open."
    lines = [_summary(n) + f"  [{S.meshes[n]['path']}]" for n in S.meshes]
    for part, c in S.compared.items():
        lines.append(f"'{part}' compared to '{c['ref']}' ({c['how']}, tolerance"
                     f" ±{c['tol']:g}): {c['stats']['within']:.1f}% within")
    return "\n".join(lines)


@tool
def save_mesh(name: str, path: str) -> str:
    """Save a mesh as binary STL. A compared part is saved in its compared position."""
    from .files import save_stl

    mesh, _, _, _ = _view_mesh(name)
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_stl(mesh, str(p))
    return f"Saved '{name}' to {p} ({p.stat().st_size / 1e6:.1f} MB)"


@tool
def close_mesh(name: str) -> str:
    """Forget a mesh (frees memory)."""
    _get(name)
    del S.meshes[name]
    _invalidate(name)
    return f"Closed '{name}'."


@tool
def undo(name: str) -> str:
    """Undo the last change to a mesh (one step)."""
    entry = _get(name)
    if entry["previous"] is None:
        return f"Nothing to undo for '{name}'."
    entry["mesh"], entry["previous"] = entry["previous"], None
    return "Undone. " + _summary(name) + _invalidate(name)


# ---------------------------------------------------------------------------------------
# checking and repairing
# ---------------------------------------------------------------------------------------

@tool
def check_mesh(name: str) -> str:
    """Mesh health: holes, open and damaged edges, separate pieces, volume if closed."""
    from .repair import mesh_report

    r = mesh_report(_get(name)["mesh"])
    holes = sorted(r["holes"], key=lambda h: -h["size"])
    lines = [_summary(name),
             f"watertight: {'yes' if r['watertight'] else 'no'}"
             + (f", volume {r['volume']:.3f}" if r["volume"] else "")
             + (" (inside out!)" if r["inside_out"] else ""),
             f"surface area {r['area']:.3f}",
             f"holes: {len(holes)}" + (", largest across: " + ", ".join(
                 f"{h['size']:.3g}" for h in holes[:8]) if holes else ""),
             f"open edges {r['open_edges']}, non-manifold edges {r['nonmanifold_edges']},"
             f" flipped edges {r['flipped_edges']}, zero-area triangles {r['degenerate']}",
             f"separate pieces: {len(r['pieces'])}" + (
                 f" (triangles: {', '.join(f'{c:,}' for c in sorted(r['pieces'], reverse=True)[:8])})"
                 if len(r["pieces"]) > 1 else "")]
    return "\n".join(lines)


@tool
def repair_mesh(name: str, remove_pieces_smaller_than_percent: float = 5.0,
                fix_damaged_triangles: bool = True, fill_holes: bool = True,
                max_hole_size: float = 0.0) -> str:
    """
    Repair a scan mesh. remove_pieces_smaller_than_percent: drop loose pieces with fewer
    triangles than this % of the largest piece (0 = keep all). fix_damaged_triangles:
    remove non-manifold and zero-area triangles, turn flipped ones round. fill_holes: close
    holes up to max_hole_size across (0 = all holes).
    """
    from . import repair as R

    mesh = _get(name)["mesh"]
    notes, changed = [], False
    if remove_pieces_smaller_than_percent > 0:
        mesh, pieces, tris = R.remove_small_pieces(mesh, remove_pieces_smaller_than_percent / 100)
        if pieces:
            notes.append(f"removed {pieces} small piece(s) ({tris:,} triangles)")
            changed = True
    if fix_damaged_triangles or fill_holes:
        mesh, removed, flipped = R.fix_damage(mesh)
        if removed or flipped:
            notes.append(f"removed {removed:,} damaged triangle(s), turned {flipped:,} round")
            changed = True
    if fill_holes:
        size = max_hole_size if max_hole_size > 0 else 1e12
        mesh, filled, left = R.fill_holes(mesh, size)
        if filled:
            notes.append(f"filled {filled} hole(s)")
            changed = True
        if left:
            notes.append(f"{left} hole(s) left (larger than {max_hole_size:g})")
    extra = _set(name, mesh) if changed else ""
    r = R.mesh_report(mesh)
    return ("; ".join(notes) or "Nothing needed repairing") + \
        f".\nNow: watertight {'yes' if r['watertight'] else 'no'}, {len(r['holes'])} hole(s)," \
        f" {r['nonmanifold_edges']} non-manifold edges." + extra


@tool
def reduce_mesh(name: str, target_mb: float = 0.0, target_triangles: int = 0,
                method: str = "auto") -> str:
    """
    Reduce the triangle count. Give target_mb (STL file size) or target_triangles.
    method: 'auto' (MeshLab if installed, which keeps the mesh intact), 'meshlab' or 'vtk'
    (fast, but can damage dense scans).
    """
    from . import reduce as RD

    mesh = _get(name)["mesh"]
    target = int(target_triangles) if target_triangles else RD.triangles_for_mb(target_mb)
    if target <= 0:
        raise ValueError("give target_mb or target_triangles")
    if target >= mesh.n_cells:
        return f"'{name}' already has {mesh.n_cells:,} triangles - nothing to do."
    use_ml = method == "meshlab" or (method == "auto" and RD.meshlab_available())
    if use_ml and not RD.meshlab_available():
        raise ValueError("MeshLab isn't installed (pip install pymeshlab)")
    out = RD.reduce_mesh_meshlab(mesh, target) if use_ml else RD.reduce_mesh(mesh, target)
    dmg = RD.damage_report(mesh, out)
    extra = _set(name, out)
    return (f"Reduced with {'MeshLab' if use_ml else 'VTK'}: {mesh.n_cells:,} ->"
            f" {out.n_cells:,} triangles (~{RD.stl_mb(out.n_cells):.1f} MB). Damage check:"
            f" {dmg}" + extra)


@tool
def transform_mesh(name: str, rotate_x: float = 0.0, rotate_y: float = 0.0,
                   rotate_z: float = 0.0, translate: list[float] | None = None,
                   scale: float = 1.0, center: str = "none") -> str:
    """
    Move a mesh: rotate about the X, then Y, then Z axis through the origin (degrees),
    scale about the origin, translate by [x, y, z], then optionally center: 'xy' or 'xyz'
    puts the middle of its extents on the origin. Only use when the user asks to move it.
    """
    import pyvista as pv

    from .geometry import centering_transform

    mesh = _get(name)["mesh"]
    T = pv.Transform()
    T.rotate_x(rotate_x).rotate_y(rotate_y).rotate_z(rotate_z)
    if scale != 1.0:
        T.scale(scale)
    if translate:
        T.translate(tuple(float(v) for v in translate))
    out = mesh.transform(T.matrix, inplace=False)
    if center in ("xy", "xyz"):
        out = out.transform(centering_transform(out.bounds, center), inplace=False)
    extra = _set(name, out)
    return "Moved. " + _summary(name) + extra


# ---------------------------------------------------------------------------------------
# comparing
# ---------------------------------------------------------------------------------------

@tool
def compare_meshes(reference: str, part: str, align: str = "auto", tolerance: float = 0.1,
                   keep_percent: float = 90.0) -> str:
    """
    Measure how far the part's surface is from the reference (e.g. scan vs CAD).
    align: 'as_is' (use the positions as they are - right when the user has lined them up
    already) or 'auto' (automatic best fit). tolerance: +/- band counted as in tolerance.
    keep_percent: share of points used for the fit (the rest ignored as outliers).
    """
    from . import compare as C

    ref, test = _get(reference)["mesh"], _get(part)["mesh"]
    if align not in ("auto", "as_is"):
        raise ValueError("align must be 'auto' or 'as_is'")
    if align == "auto":
        M, rms, frac, how = C.best_fit(test, ref, keep=keep_percent / 100)
        aligned = test.transform(M, inplace=False)
    else:
        M, how, aligned = np.eye(4), "as loaded", test
        src, _ = C.surface_sample(test, 20000, seed=1)
        rms, frac = C.fit_quality(src, C.Target(ref), keep_percent / 100)
    dev = C.signed_distance(aligned.points, ref)
    stats = C.statistics(dev, tolerance, C.vertex_areas(aligned))
    S.compared[part] = {"ref": reference, "aligned": aligned, "dev": dev, "tol": tolerance,
                        "M": M, "stats": stats, "how": how, "rms": rms}
    ext = C.extreme_points(aligned.points, dev)
    lines = [f"'{part}' vs '{reference}' - alignment: {how}, fit RMS {rms:.4f}"
             f" ({frac * 100:.0f}% of points within 2x)",
             f"by surface area: within ±{tolerance:g}: {stats['within']:.1f}%, above:"
             f" {stats['above']:.1f}%, below: {stats['below']:.1f}%",
             f"mean {stats['mean']:+.4f}, mean abs {stats['mean_abs']:.4f}, std"
             f" {stats['std']:.4f}, max +{stats['max']:.4f} / {stats['min']:.4f}"]
    for label, p, d in ext:
        lines.append(f"{label}: {d:+.4f} at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
    hint = C.size_ratio_hint(test, ref)
    if hint:
        lines.append("note: " + hint[1])
    return "\n".join(lines)


@tool
def deviation_report(part: str, path: str, title: str = "", job: str = "",
                     customer: str = "", part_name: str = "", operator: str = "",
                     notes: str = "", company: str = "", contact: str = "",
                     sections: list[dict] | None = None) -> str:
    """
    Write the HTML deviation report for a compared part (run compare_meshes first).
    sections: optional section views to include, each {axis, position} or
    {points: [[x,y,z]x3], offset}. contact: lines separated by |.
    """
    from .report import write_report

    c = S.compared.get(part)
    if c is None:
        raise ValueError(f"compare '{part}' with compare_meshes first")
    planes = [_plane(s.get("axis"), s.get("position"), s.get("points"), s.get("offset", 0))
              for s in (sections or [])]
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_report(str(p), {"title": title or f"Deviation report - {part}",
                          "ref": Path(S.meshes[c["ref"]]["path"]).name,
                          "test": Path(S.meshes[part]["path"]).name, "alignment": c["how"],
                          "rms": c["rms"]}, c["aligned"], c["dev"], c["tol"],
                 branding={"company": company, "contact": "\n".join(contact.split("|"))},
                 job={"job": job, "customer": customer, "part": part_name,
                      "operator": operator, "notes": notes},
                 ref=S.meshes[c["ref"]]["mesh"], section_planes=planes)
    return f"Wrote {p} ({len(planes)} section(s))"


# ---------------------------------------------------------------------------------------
# looking
# ---------------------------------------------------------------------------------------

@tool
def view_mesh(name: str, view: str = "iso", show_deviation: bool = True,
              width: int = 900, height: int = 650):
    """
    A picture of a mesh. view: iso, top, bottom, front, back, left or right. A compared
    part is coloured by deviation unless show_deviation is false.
    """
    mesh, dev, _, tol = _view_mesh(name)
    if not show_deviation:
        dev = None
    data = _png_view(mesh, dev, tol, view, (int(width), int(height)))
    return [f"'{name}', {view} view" + (" (deviation colours: green in tolerance, red"
                                        " above, blue below)" if dev is not None else ""),
            Image(data=data, format="png")]


def _section_text(name, plane, mesh, dev, tol):
    from . import section as SEC
    from .step_sections import outline_loops

    loops = outline_loops(mesh, plane)
    if not loops:
        return None, f"{SEC.describe(plane)} misses '{name}'."
    allp = np.vstack([lp["pts"] for lp in loops])
    lo, hi = allp.min(0), allp.max(0)
    xn, yn = SEC.axis_names(plane)
    closed = [lp for lp in loops if lp["closed"]]
    lines = [f"{SEC.describe(plane)} through '{name}': {len(closed)} closed outline(s),"
             f" {len(loops) - len(closed)} open",
             f"extent: {xn} {lo[0]:.3f}..{hi[0]:.3f} ({hi[0] - lo[0]:.3f}),"
             f" {yn} {lo[1]:.3f}..{hi[1]:.3f} ({hi[1] - lo[1]:.3f})",
             f"area inside outlines (holes subtracted): {abs(sum(lp['area'] for lp in closed)):.3f}",
             "outlines: " + "; ".join(
                 (f"closed, length {lp['length']:.2f}, area {abs(lp['area']):.2f}"
                  if lp["closed"] else f"OPEN, length {lp['length']:.2f}")
                 for lp in loops[:10])]
    if not plane["axis"]:
        lines.append(f"plane origin {np.round(plane['origin'], 3).tolist()}, normal"
                     f" {np.round(plane['normal'], 4).tolist()}")
    return loops, "\n".join(lines)


@tool
def section(name: str, axis: str = "", position: float | None = None,
            points: list[list[float]] | None = None, offset: float = 0.0,
            picture: bool = True):
    """
    Cut a mesh with a plane and describe the outline (extent, area, closed/open loops).
    Plane: axis ('X','Y','Z') + position, or three points on the mesh + offset along the
    normal. For a compared part it also gives the deviation along the cut, and the picture
    shows the reference outline and magnified deviation needles.
    """
    from . import section as SEC
    from .report import colour_limit

    mesh, dev, ref, tol = _view_mesh(name)
    plane = _plane(axis, position, points, offset)
    loops, text = _section_text(name, plane, mesh, dev, tol)
    if loops is None:
        return text
    sec = SEC.compute(ref, mesh, dev, plane)
    if dev is not None and sec is not None:
        s = SEC.summary(sec, tol)
        text += (f"\ndeviation on this cut: largest + {s['largest +']:+.4f}, largest -"
                 f" {s['largest -']:+.4f}, mean abs {s['mean abs']:.4f},"
                 f" {s['within']:.0f}% of the outline within ±{tol:g}")
    if not picture or sec is None:
        return text
    lim = colour_limit(dev, tol) if dev is not None else 1.0
    data = SEC.png(sec, tol or 1.0, lim, figsize=(9, 5.2), dpi=100)
    return [text, Image(data=data, format="png")]


@tool
def section_series(name: str, axis: str, start: float, end: float, count: int = 11) -> str:
    """
    Cut at `count` evenly spaced X/Y/Z positions from start to end and tabulate each cut's
    outlines, extent and area - for finding where the shape changes or where to cut.
    """
    from . import section as SEC
    from .step_sections import outline_loops, stack_planes

    mesh, _, _, _ = _view_mesh(name)
    planes = stack_planes(axis.upper(), start, end, count)
    xn, yn = SEC.axis_names(planes[0])
    rows = [f"{axis.upper():>9} | outlines (open) | {xn} width | {yn} height | area"]
    for pl in planes:
        loops = outline_loops(mesh, pl)
        if not loops:
            rows.append(f"{pl['offset']:9.3f} | (misses the mesh)")
            continue
        allp = np.vstack([lp["pts"] for lp in loops])
        ext = allp.max(0) - allp.min(0)
        closed = [lp for lp in loops if lp["closed"]]
        rows.append(f"{pl['offset']:9.3f} | {len(loops):>8} ({len(loops) - len(closed)})"
                    f" | {ext[0]:8.3f} | {ext[1]:8.3f} |"
                    f" {abs(sum(lp['area'] for lp in closed)):.3f}")
    return "\n".join(rows)


@tool
def export_sections_step(name: str, path: str, sections: list[dict] | None = None,
                         axis: str = "", start: float = 0.0, end: float = 0.0,
                         count: int = 0, edges: str = "spline", point_spacing: float = 0.0,
                         smoothing: int = 2) -> str:
    """
    Write sections of a mesh to one STEP file as flat surfaces: each cut becomes flat
    face(s) bounded by its outline, holes included, one named body per section (e.g.
    'Section Z = 6.000') - import into SOLIDWORKS as surface bodies. Outlines that don't
    close (where the cut crosses a hole in the scan) are written as curves.
    Planes: sections=[{axis, position} or {points, offset}, ...] and/or a series with
    axis, start, end, count.
    edges: 'spline' (smooth curves, split at sharp corners; straight runs become lines) or
    'polyline' (exact straight segments between outline points).
    point_spacing: outline point spacing before fitting (0 = auto, 1/400 of the cut's
    size); smoothing: passes of noise smoothing (0-5).
    """
    from . import step_sections as T

    if not T.available():
        raise ValueError("STEP export needs the OpenCASCADE package: pip install cadquery-ocp")
    mesh, _, _, _ = _view_mesh(name)
    planes = _planes_from(sections, axis, start, end, count)
    p = _path(path)
    if p.suffix.lower() not in (".step", ".stp"):
        p = p.with_suffix(".step")
    p.parent.mkdir(parents=True, exist_ok=True)
    infos = T.export_sections(mesh, planes, str(p), edge=edges,
                              spacing=point_spacing or None, smoothing=int(smoothing))
    lines = [f"Wrote {p} ({p.stat().st_size / 1e6:.2f} MB):"]
    for i in infos:
        bits = [f"{i['faces']} face(s)", f"{i['holes']} hole(s)", f"area {i['area']:.3f}"]
        if i["open_outlines"]:
            bits.append(f"{i['open_outlines']} open outline(s) written as curves")
        if i["failed"]:
            bits.append(f"{i['failed']} outline(s) couldn't be made into faces")
        if i["skipped_small"]:
            bits.append(f"{i['skipped_small']} tiny fragment(s) skipped")
        if not i["faces"] and not i["open_outlines"]:
            bits = ["misses the mesh"]
        lines.append(f"  {i['section']}: " + ", ".join(bits))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
# section sets (3D Mesh Sections)
# ---------------------------------------------------------------------------------------

def _section_set_cuts(name, mode, axis, centre, spacing, angle_step, start, end):
    from . import section_sets as SL
    from .sections_cli import resolve_centre

    mesh, _, _, _ = _view_mesh(name)
    if isinstance(centre, str) and centre not in ("origin", "middle"):
        raise ValueError("centre must be 'origin', 'middle' or [x, y, z]")
    c = resolve_centre(mesh, centre)
    ax = axis if isinstance(axis, str) else [float(v) for v in axis]
    if mode == "radial":
        cuts = SL.radial_cuts(ax, angle_step, start or 0.0, c)
    else:
        cuts = SL.make_cuts(mesh, mode, ax, c, spacing=spacing, start=start, end=end)
    if not cuts:
        raise ValueError("those settings make no cuts through the mesh")
    return mesh, cuts, c


def _section_set_picture(mesh, cuts, outlines, centre, axis, view, size=(1000, 700)):
    import pyvista as pv

    from . import section_sets as SL
    from .report import _png

    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background("white")
    p.add_mesh(mesh, color="#c9b48a", opacity=0.35, specular=0.2)
    tools = []
    for cut in cuts:
        if cut["kind"] == "cylinder":
            lo, hi, _ = SL.extent(mesh, cut["axis"], cut["centre"])
            ctr = cut["centre"] + cut["axis"] * (lo + hi) / 2
            tools.append(pv.Cylinder(center=ctr, direction=cut["axis"], radius=cut["radius"],
                                     height=(hi - lo) * 1.1 + 1e-6, resolution=90,
                                     capping=False))
        else:
            c = np.asarray(mesh.center, float)
            c = c - ((c - cut["origin"]) @ cut["normal"]) * cut["normal"]
            tools.append(pv.Plane(center=c, direction=cut["normal"], i_size=1.2 * mesh.length,
                                  j_size=1.2 * mesh.length))
    if tools:
        p.add_mesh(pv.merge(tools), color="#4a90d9", opacity=0.12)
    lines = [pv.lines_from_points(np.asarray(q, float)) for qs in outlines for q in qs
             if len(q) > 1]
    if lines:
        p.add_mesh(pv.merge(lines), color="#d84315", line_width=3)
    if cuts and (cuts[0]["kind"] == "cylinder" or "angle" in cuts[0]):
        a = SL.axis_vector(axis if isinstance(axis, str) else list(axis))
        L = 0.7 * mesh.length
        c = np.asarray(centre, float)
        p.add_mesh(pv.Line(c - L * a, c + L * a), color="red", line_width=3)
    p.add_axes(color="black")
    views = {"iso": p.view_isometric, "top": p.view_xy, "front": p.view_xz,
             "right": p.view_yz}
    views.get(view, p.view_isometric)()
    p.reset_camera()
    data = _png(p.screenshot(return_img=True))
    p.close()
    return data


@tool
def section_set_preview(name: str, mode: str = "parallel", axis: str | list[float] = "Z",
                  centre: str | list[float] = "origin", spacing: float = 5.0,
                  angle_step: float = 30.0, start: float | None = None,
                  end: float | None = None, view: str = "iso", picture: bool = True):
    """
    Plan a set of cuts and show them on the scan (nothing is made yet).
    mode: 'parallel' (flat sections square to the axis every `spacing` mm), 'radial' (flat
    planes containing the axis every `angle_step` degrees; each cuts both sides, so 0-180
    covers all round) or 'rings' (cylinders around the axis every `spacing` mm of radius).
    axis: 'X', 'Y', 'Z' or a direction [x, y, z]. centre: the point the axis goes through:
    'origin', 'middle' (of the part's extents) or [x, y, z].
    start/end: first/last section position or ring radius (default: cover the part; sections
    land on multiples of the spacing); for radial, start is the first angle.
    view: iso, top, front or right. Returns a summary and a picture of the cuts.
    """
    from . import section_sets as SL

    mesh, cuts, c = _section_set_cuts(name, mode, axis, centre, spacing, angle_step, start, end)
    outlines = [SL.outline_curves(mesh, cut) for cut in cuts] if len(cuts) <= 80 else []
    lines = [f"{SL.describe_cuts(cuts)} through '{name}' (axis {SL.axis_name(axis)} through"
             f" {tuple(round(v, 3) for v in c)}):"]
    for cut, out in zip(cuts, outlines or [None] * len(cuts)):
        if out is None:
            lines.append(f"  {cut['label']}")
        else:
            lines.append(f"  {cut['label']}: {len(out)} outline(s)" if out
                         else f"  {cut['label']}: misses the mesh")
    text = "\n".join(lines)
    if not picture:
        return text
    data = _section_set_picture(mesh, cuts, outlines, c, axis, view)
    return [text, Image(data=data, format="png")]


@tool
def export_section_set_step(name: str, path: str, mode: str = "parallel",
                       axis: str | list[float] = "Z", centre: str | list[float] = "origin",
                       spacing: float = 5.0, angle_step: float = 30.0,
                       start: float | None = None, end: float | None = None,
                       edges: str = "spline", point_spacing: float = 0.0,
                       smoothing: int = 2) -> str:
    """
    Make the cuts planned with section_set_preview (same settings) and write them to one STEP
    file: flat faces for parallel sections and radial planes, cylindrical faces for rings,
    holes included, one named surface body per cut (e.g. 'Ring r = 10.000 about Z'), mm.
    Outlines that don't close (a cut across a hole in the scan) are written as curves.
    edges: 'spline' (lines and splines split at sharp corners) or 'polyline' (exact
    straight segments). point_spacing 0 = automatic; smoothing: noise passes 0-5.
    """
    from . import section_sets as SL
    from . import step_sections as T

    if not T.available():
        raise ValueError("STEP export needs the OpenCASCADE package: pip install cadquery-ocp")
    mesh, cuts, _ = _section_set_cuts(name, mode, axis, centre, spacing, angle_step, start, end)
    built = SL.build(mesh, cuts, edges, point_spacing or None, int(smoothing))
    p = _path(path)
    if p.suffix.lower() not in (".step", ".stp"):
        p = p.with_suffix(".step")
    p.parent.mkdir(parents=True, exist_ok=True)
    SL.write(str(p), built)
    lines = [f"Wrote {p} ({p.stat().st_size / 1e6:.2f} MB): {SL.describe_cuts(cuts)}"]
    for _, shape, i in built:
        if shape is None:
            lines.append(f"  {i['section']}: misses the mesh")
            continue
        bits = [f"{i['faces']} face(s)", f"area {i['area']:.3f}"]
        if i["holes"]:
            bits.insert(1, f"{i['holes']} hole(s)")
        if i["open_outlines"]:
            bits.append(f"{i['open_outlines']} open outline(s) written as curves")
        if i["failed"]:
            bits.append(f"{i['failed']} outline(s) couldn't be made into faces")
        lines.append(f"  {i['section']}: " + ", ".join(bits))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------

def _protect_stdout():
    """
    The MCP conversation runs over stdout, so anything else printing there (VTK,
    OpenCASCADE, MeshLab - including from C++) would corrupt it. Send all of that to
    stderr and keep a private copy of stdout for MCP.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = io.TextIOWrapper(os.fdopen(saved, "wb", buffering=0), encoding="utf-8",
                                  line_buffering=True)


def main():
    _protect_stdout()
    try:
        from vtkmodules.vtkCommonCore import vtkObject
        vtkObject.GlobalWarningDisplayOff()
    except Exception:
        pass
    mcp.run()


if __name__ == "__main__":
    main()
