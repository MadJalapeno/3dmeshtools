"""
Sections as flat STEP surfaces: each cut through a mesh becomes one or more flat faces
bounded by its outline (holes included), for use in CAD - e.g. imported into SOLIDWORKS as
surface bodies to sketch on, convert edges from, or loft between.

Needs the optional OpenCASCADE package:  pip install cadquery-ocp
"""

import numpy as np

from . import section as S


def available():
    import importlib.util

    try:
        return importlib.util.find_spec("OCP") is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------------------
# outline loops (pure numpy)
# ---------------------------------------------------------------------------------------

def outline_loops(mesh, plane, close_gap=None):
    """
    Cut the mesh with the plane and join the cut into outlines, in 2D plane coordinates.
    Returns a list of dicts: pts (N, 2) in order (closed loops don't repeat the first
    point), closed (bool), length, area (closed loops; positive = anticlockwise).
    Open outlines happen where the cut crosses a hole in the scan; ends closer than
    close_gap (default 0.5% of the outline's size) are joined.
    """
    o, n, u, v = plane["origin"], plane["normal"], plane["u"], plane["v"]
    m = mesh.copy(deep=False)
    m.clear_data()
    sl = m.slice(normal=n, origin=o)
    if sl.n_points == 0:
        return []
    P = np.asarray(sl.points, float) - o
    P2 = np.c_[P @ u, P @ v]
    seg = S._segments(sl)
    span = float(np.ptp(P2, axis=0).max()) or 1.0
    loops = chain_segments(P2, seg, 0.005 * span if close_gap is None else close_gap)
    for lp in loops:
        p = lp["pts"]
        d = np.diff(np.vstack([p, p[:1]]) if lp["closed"] else p, axis=0)
        lp["length"] = float(np.linalg.norm(d, axis=1).sum())
        lp["area"] = float(_signed_area(p)) if lp["closed"] else 0.0
    loops.sort(key=lambda lp: -abs(lp["area"]))
    return loops


def chain_segments(P, seg, close_gap):
    """
    Join line segments (index pairs into points P, any dimension) into outlines.
    Returns [{"pts": (N, d) points in order, "closed": bool}]; closed outlines don't
    repeat their first point. Open pieces whose ends meet within close_gap are joined.
    """
    P = np.asarray(P, float)
    span = float(np.ptp(P, axis=0).max()) or 1.0
    # merge points that coincide (cutters normally share them already)
    key = np.round(P / (span * 1e-9)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    pts = P[first]
    seg = inv[np.asarray(seg, dtype=np.int64)]
    seg = seg[seg[:, 0] != seg[:, 1]]
    adj = {}
    for i, (a, b) in enumerate(seg):
        adj.setdefault(int(a), []).append((i, int(b)))
        adj.setdefault(int(b), []).append((i, int(a)))
    used = np.zeros(len(seg), bool)

    def walk(start):
        path, cur = [start], start
        while True:
            nxt = next(((e, w) for e, w in adj[cur] if not used[e]), None)
            if nxt is None:
                return path, False
            used[nxt[0]] = True
            cur = nxt[1]
            if cur == start:
                return path, True
            path.append(cur)

    chains = []
    for node in [k for k, lst in adj.items() if len(lst) % 2 == 1]:   # open ends first
        if any(not used[e] for e, _ in adj[node]):
            chains.append(walk(node))
    for i in range(len(seg)):
        if not used[i]:
            chains.append(walk(int(seg[i, 0])))

    # join open chains whose ends meet (within close_gap), then close nearly-closed ones
    opens = [pts[c] for c, closed in chains if not closed and len(c) > 1]
    loops = [{"pts": pts[c], "closed": True} for c, closed in chains if closed and len(c) > 2]
    merged = True
    while merged and len(opens) > 1:
        merged = False
        for i in range(len(opens)):
            for j in range(i + 1, len(opens)):
                a, b = opens[i], opens[j]
                for aa, bb in ((a, b), (a, b[::-1]), (a[::-1], b), (a[::-1], b[::-1])):
                    if np.linalg.norm(aa[-1] - bb[0]) <= close_gap:
                        opens[i] = np.vstack([aa, bb[1:]])
                        del opens[j]
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    for c in opens:
        closed = len(c) > 2 and np.linalg.norm(c[0] - c[-1]) <= close_gap
        loops.append({"pts": c[:-1] if closed and np.allclose(c[0], c[-1]) else c,
                      "closed": closed})
    return loops


def _signed_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def nest(loops):
    """
    Group closed loops into regions: [(outer index, [hole indices])]. A loop inside an odd
    number of others is a hole in the smallest one around it; inside an even number
    (e.g. an island in a hole) it's a new region.
    """
    from matplotlib.path import Path

    closed = [i for i, lp in enumerate(loops) if lp["closed"]]
    paths = {i: Path(loops[i]["pts"]) for i in closed}
    parents = {}
    for i in closed:
        probe = loops[i]["pts"][0]
        around = [j for j in closed if j != i and abs(loops[j]["area"]) > abs(loops[i]["area"])
                  and paths[j].contains_point(probe)]
        parents[i] = around
    regions = []
    for i in closed:
        if len(parents[i]) % 2 == 0:
            regions.append((i, []))
    by_outer = {o: holes for o, holes in regions}
    for i in closed:
        if len(parents[i]) % 2 == 1:
            # the smallest outer loop around it
            outers = [j for j in parents[i] if j in by_outer]
            if outers:
                o = min(outers, key=lambda j: abs(loops[j]["area"]))
                by_outer[o].append(i)
    return [(o, by_outer[o]) for o, _ in regions]


def resample(p, spacing, closed=True):
    """Evenly spaced points along an outline."""
    q = np.vstack([p, p[:1]]) if closed else p
    d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.r_[0, np.cumsum(d)]
    total = s[-1]
    if total <= 0:
        return p[:1]
    n = max(int(round(total / spacing)), 8 if closed else 2)
    t = np.linspace(0, total, n, endpoint=not closed)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def smooth(p, passes=2, closed=True):
    """Light smoothing that takes the scan noise out of an outline (keeps its size)."""
    p = p.copy()
    for _ in range(passes):
        if closed:
            p = 0.25 * np.roll(p, 1, 0) + 0.5 * p + 0.25 * np.roll(p, -1, 0)
        else:
            q = p.copy()
            q[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
            p = q
    return p


# ---------------------------------------------------------------------------------------
# OpenCASCADE: curves, faces, STEP
# ---------------------------------------------------------------------------------------

def _to3d(plane, p2):
    return plane["origin"] + p2[:, :1] * plane["u"] + p2[:, 1:2] * plane["v"]


def find_corners(p, closed=True, angle=35.0, window=3):
    """
    Indices of sharp corners on an evenly spaced outline: where the direction turns by
    more than `angle` degrees within a few points (the sharpest point of each turn).
    """
    n = len(p)
    if n < 2 * window + 3:
        return []
    idx = np.arange(n)
    if closed:
        a, b = p[(idx - window) % n], p[(idx + window) % n]
    else:
        a, b = p[np.clip(idx - window, 0, n - 1)], p[np.clip(idx + window, 0, n - 1)]
    d1, d2 = p - a, b - p
    n1 = np.linalg.norm(d1, axis=1)
    n2 = np.linalg.norm(d2, axis=1)
    ok = (n1 > 0) & (n2 > 0)
    cosang = np.ones(n)
    cosang[ok] = (d1[ok] * d2[ok]).sum(1) / (n1[ok] * n2[ok])
    turn = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    if not closed:
        turn[:window] = turn[-window:] = 0
    corners = []
    hot = turn > angle
    i = 0
    while i < n:                     # one corner per run of sharply-turning points
        if hot[i]:
            j = i
            while j + 1 < n and hot[j + 1]:
                j += 1
            run = np.arange(i, j + 1)
            corners.append(int(run[np.argmax(turn[run])]))
            i = j + 1
        else:
            i += 1
    if closed and len(corners) > 1 and hot[0] and hot[-1]:   # a run across the seam
        first, last = corners[0], corners[-1]
        corners = corners[1:-1] + [first if turn[first] >= turn[last] else last]
    return sorted(corners)


def snap_corners(p, corners, closed, spacing, k=5):
    """
    Move each corner point to where the lines through the points either side of it meet,
    so a sampled corner lands on the real corner instead of just beside it.
    """
    p = p.copy()
    n = len(p)

    def line(pts):
        c = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - c)
        return c, vt[0]

    for c in corners:
        before = [(c - j) % n if closed else c - j for j in range(2, k + 2)]
        after = [(c + j) % n if closed else c + j for j in range(2, k + 2)]
        if not closed and (min(before) < 0 or max(after) >= n):
            continue
        (c1, d1), (c2, d2) = line(p[before]), line(p[after])
        A = np.c_[d1, -d2]
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        t = np.linalg.solve(A, c2 - c1)
        x = c1 + t[0] * d1
        if np.linalg.norm(x - p[c]) <= 3 * spacing:
            p[c] = x
    return p


def outline_pieces(p, closed, edge, spacing, smoothing):
    """
    Split an evenly spaced 2D outline into pieces for CAD edges:
    ("line", a, b) for straight runs, ("spline", points, periodic) for curved runs,
    breaking at sharp corners (snapped onto the true corner).
    """
    if edge == "polyline":
        run = np.vstack([p, p[:1]]) if closed else p
        return [("line", run[i], run[i + 1]) for i in range(len(run) - 1)]

    def spline(run, periodic=False):
        if smoothing:
            run = smooth(run, smoothing, closed=periodic)   # ends stay put when open
        return ("spline", run, periodic)

    corners = find_corners(p, closed)
    p = snap_corners(p, corners, closed, spacing)
    if closed and not corners:
        return [spline(p, periodic=True)]
    if closed:
        k = corners[0]
        q = np.roll(p, -k, axis=0)
        q = np.vstack([q, q[:1]])                  # start and end on a corner
        cuts = [c - k if c >= k else c - k + len(p) for c in corners] + [len(p)]
    else:
        q = p
        cuts = sorted(set([0] + list(corners) + [len(p) - 1]))
    out = []
    for i0, i1 in zip(cuts[:-1], cuts[1:]):
        run = q[i0:i1 + 1]
        if len(run) < 2:
            continue
        chord = run[-1] - run[0]
        L = np.linalg.norm(chord)
        if L < 1e-12:                 # a run that comes back to its start (one corner)
            if len(run) >= 4:
                out.append(spline(run))
            continue
        nrm = np.array([-chord[1], chord[0]]) / L
        straight = np.abs((run - run[0]) @ nrm).max() <= 0.35 * spacing
        if straight or len(run) < 4:
            out.append(("line", run[0], run[-1]))
        else:
            out.append(spline(run))
    return out


def _harray(points, dim):
    """OCC array of 2D or 3D points (class names differ between OCP 7 and 8)."""
    from OCP.gp import gp_Pnt, gp_Pnt2d

    if dim == 3:
        try:
            from OCP.TColgp import TColgp_HArray1OfPnt as H
        except ImportError:
            from OCP.collections import HArray1_gp_Pnt as H
        make = gp_Pnt
    else:
        try:
            from OCP.TColgp import TColgp_HArray1OfPnt2d as H
        except ImportError:
            from OCP.collections import HArray1_gp_Pnt2d as H
        make = gp_Pnt2d
    arr = H(1, len(points))
    for i, q in enumerate(points, 1):
        arr.SetValue(i, make(*map(float, q)))
    return arr


def _edges_for(plane, p, closed, edge, spacing, smoothing):
    """OCC edges for one outline (2D points) in a flat plane."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.gp import gp_Pnt

    def pnt(q):
        return gp_Pnt(*map(float, _to3d(plane, np.asarray(q, float)[None])[0]))

    out = []
    for piece in outline_pieces(p, closed, edge, spacing, smoothing):
        if piece[0] == "line":
            out.append(BRepBuilderAPI_MakeEdge(pnt(piece[1]), pnt(piece[2])).Edge())
        else:
            run, periodic = piece[1], piece[2]
            it = GeomAPI_Interpolate(_harray(_to3d(plane, run), 3), periodic, 1e-9)
            it.Perform()
            if not it.IsDone():
                raise RuntimeError("spline")
            out.append(BRepBuilderAPI_MakeEdge(it.Curve()).Edge())
    return out


def edges_on_surface(surface, pieces, to_uv):
    """OCC edges lying on a surface, from 2D pieces mapped to its (u, v) parameters."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRepLib import BRepLib
    from OCP.Geom2d import Geom2d_Line
    from OCP.Geom2dAPI import Geom2dAPI_Interpolate
    from OCP.gp import gp_Dir2d, gp_Pnt2d

    out = []
    for piece in pieces:
        if piece[0] == "line":
            a, b = to_uv(np.asarray([piece[1], piece[2]]))
            length = float(np.linalg.norm(b - a))
            if length < 1e-12:
                continue
            line = Geom2d_Line(gp_Pnt2d(*map(float, a)), gp_Dir2d(*map(float, b - a)))
            e = BRepBuilderAPI_MakeEdge(line, surface, 0.0, length).Edge()
        else:
            uv = to_uv(piece[1])
            it = Geom2dAPI_Interpolate(_harray(uv, 2), piece[2], 1e-9)
            it.Perform()
            if not it.IsDone():
                raise RuntimeError("spline")
            e = BRepBuilderAPI_MakeEdge(it.Curve(), surface).Edge()
        BRepLib.BuildCurves3d_s(e)
        out.append(e)
    return out


def _wire(plane, p, closed, edge, spacing, smoothing):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire

    for mode, sm in ((edge, smoothing), ("polyline", 0)):   # straight segments if all else fails
        try:
            mw = BRepBuilderAPI_MakeWire()
            for e in _edges_for(plane, p, closed, mode, spacing, sm):
                mw.Add(e)
            if mw.IsDone():
                return mw.Wire()
        except Exception:
            pass
    raise RuntimeError("couldn't build an outline")


def _face(plane, outer, holes):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt
    from OCP.ShapeFix import ShapeFix_Face

    o, n, u = plane["origin"], plane["normal"], plane["u"]
    pln = gp_Pln(gp_Ax3(gp_Pnt(*map(float, o)), gp_Dir(*map(float, n)),
                        gp_Dir(*map(float, u))))
    mf = BRepBuilderAPI_MakeFace(pln, outer, True)
    for h in holes:
        mf.Add(h)
    fix = ShapeFix_Face(mf.Face())
    fix.FixOrientationMode = 1
    fix.Perform()
    return checked_face(fix.Face())


def checked_face(face):
    """The face if it's valid, else after OpenCASCADE's general fixer (tolerances of
    spline edges), else None."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.ShapeFix import ShapeFix_Shape
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    if BRepCheck_Analyzer(face).IsValid():
        return face
    sf = ShapeFix_Shape(face)
    sf.Perform()
    fixed = sf.Shape()
    if not BRepCheck_Analyzer(fixed).IsValid():
        return None
    ex = TopExp_Explorer(fixed, TopAbs_FACE)
    return ex.Current() if ex.More() else None


def face_area(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    g = GProp_GProps()
    BRepGProp.SurfaceProperties_s(shape, g, 1e-6)   # tolerance: exact for spline edges
    return g.Mass()


def section_shape(mesh, plane, edge="spline", spacing=None, smoothing=2, min_loop=None):
    """
    One section as an OpenCASCADE compound: a flat face per region (with its holes), plus
    any outlines that don't close as free curves. Returns (shape or None, info dict).
    """
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound

    loops = outline_loops(mesh, plane)
    info = {"section": S.describe(plane), "faces": 0, "holes": 0, "open_outlines": 0,
            "area": 0.0, "skipped_small": 0, "failed": 0}
    if not loops:
        return None, info
    span = max(float(np.ptp(np.vstack([lp["pts"] for lp in loops]), axis=0).max()), 1e-9)
    if spacing is None:
        spacing = span / 400.0
    if min_loop is None:
        min_loop = 4 * spacing
    keep = [lp for lp in loops if lp["length"] >= min_loop]
    info["skipped_small"] = len(loops) - len(keep)
    loops = keep

    def prep(lp):
        p = resample(lp["pts"], spacing, lp["closed"])
        return _wire(plane, p, lp["closed"], edge, spacing, smoothing)

    comp = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(comp)
    empty = True
    for outer, holes in nest(loops):
        try:
            face = _face(plane, prep(loops[outer]), [prep(loops[h]) for h in holes])
        except RuntimeError:
            face = None
        if face is None:
            info["failed"] += 1
            continue
        bld.Add(comp, face)
        empty = False
        info["faces"] += 1
        info["holes"] += len(holes)
        info["area"] += face_area(face)
    for lp in loops:
        if not lp["closed"]:
            try:
                bld.Add(comp, prep(lp))
            except RuntimeError:
                info["failed"] += 1
                continue
            empty = False
            info["open_outlines"] += 1
    return (None if empty else comp), info


def _quiet():
    """Stop OpenCASCADE printing transfer statistics to the console."""
    try:
        from OCP.Message import Message, Message_Gravity
        for p in Message.DefaultMessenger_s().Printers():
            p.SetTraceLevel(Message_Gravity.Message_Fail)
    except Exception:
        pass


def _body(shape, tol=1e-2):
    """
    One section as a surface body: its faces sewn together where they meet (e.g. the two
    half-turns of a ring become one band), plus any free curves.
    """
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    faces = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        faces.append(ex.Current())
        ex.Next()
    loose = []                                  # curves that aren't edges of any face
    ex = TopExp_Explorer(shape, TopAbs_EDGE, TopAbs_FACE)
    while ex.More():
        loose.append(ex.Current())
        ex.Next()
    sewn = None
    if len(faces) > 1:
        sew = BRepBuilderAPI_Sewing(tol)
        for f in faces:
            sew.Add(f)
        sew.Perform()
        sewn = sew.SewedShape()
    elif faces:
        sewn = faces[0]
    if sewn is not None and not loose:
        return sewn            # a shell (or face) maps straight to one named STEP body
    bld = BRep_Builder()
    out = TopoDS_Compound()
    bld.MakeCompound(out)
    if sewn is not None:
        bld.Add(out, sewn)
    for e in loose:
        bld.Add(out, e)
    return out


def write_step(path, named_shapes, part_name=None):
    """
    Write [(name, shape)] to one STEP file (mm) as a single part - so CAD opens it as a
    part, not an assembly - with each shape as a separate body named `name`.
    """
    _quiet()
    from pathlib import Path

    from OCP.BRep import BRep_Builder
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopoDS import TopoDS_Compound
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    try:                       # register the STEP settings before changing them
        from OCP.STEPCAFControl import STEPCAFControl_Controller
        STEPCAFControl_Controller.Init_s()
    except Exception:
        pass
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)   # name every body
    bodies = [(name, _body(shape)) for name, shape in named_shapes]
    top = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(top)
    for _, body in bodies:
        bld.Add(top, body)
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    XCAFApp_Application.GetApplication_s().InitDocument(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    label = tool.AddShape(top, False)            # one part, not an assembly
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(part_name or Path(path).stem))
    from OCP.TopAbs import TopAbs_COMPOUND
    from OCP.TopoDS import TopoDS_Iterator

    def name_it(shape, name):
        sub = tool.AddSubShape(label, shape)
        if not sub.IsNull():
            TDataStd_Name.Set_s(sub, TCollection_ExtendedString(name))

    for name, body in bodies:
        if body.ShapeType() != TopAbs_COMPOUND:
            name_it(body, name)
            continue
        # pieces that don't touch (e.g. a ring that leaves the part twice): name each one
        parts = []
        it = TopoDS_Iterator(body)
        while it.More():
            parts.append(it.Value())
            it.Next()
        flat = []
        for prt in parts:          # a sewing result can itself be a group of shells
            if prt.ShapeType() == TopAbs_COMPOUND:
                it = TopoDS_Iterator(prt)
                while it.More():
                    flat.append(it.Value())
                    it.Next()
            else:
                flat.append(prt)
        for k, prt in enumerate(flat, 1):
            name_it(prt, name if len(flat) == 1 else f"{name} ({k})")
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    if not w.Transfer(doc, STEPControl_AsIs):
        raise RuntimeError("couldn't convert the sections for STEP")
    if int(w.Write(str(path))) != 1:     # IFSelect_RetDone
        raise RuntimeError(f"couldn't write {path}")


def export_sections(mesh, planes, path, edge="spline", spacing=None, smoothing=2):
    """Cut the mesh at each plane and write all the sections to one STEP file."""
    if not available():
        raise RuntimeError("STEP export needs the optional OpenCASCADE package:"
                           " pip install cadquery-ocp")
    named, infos = [], []
    for plane in planes:
        shape, info = section_shape(mesh, plane, edge, spacing, smoothing)
        infos.append(info)
        if shape is not None:
            named.append((info["section"], shape))
    if not named:
        raise RuntimeError("none of the planes cut the mesh")
    write_step(path, named)
    return infos


def read_step_faces(path):
    """(faces, total area) in a STEP file - used to check an export."""
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    r = STEPControl_Reader()
    if int(r.ReadFile(str(path))) != 1:
        raise RuntimeError(f"couldn't read {path}")
    r.TransferRoots()
    shape = r.OneShape()
    n, ex = 0, TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        n += 1
        ex.Next()
    return n, face_area(shape)


def stack_planes(axis, start, end, count):
    """count evenly spaced X/Y/Z planes from start to end (inclusive)."""
    count = max(int(count), 1)
    vals = [start] if count == 1 else list(np.linspace(start, end, count))
    return [S.axis_plane(axis, float(v)) for v in vals]
