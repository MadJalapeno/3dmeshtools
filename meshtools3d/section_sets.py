"""
Cutting a scan into sections as STEP surfaces, for 3D Mesh Sections and the MCP server.

Three kinds of cut set, all relative to an axis (X, Y, Z or any direction) through a
centre point:
  parallel   flat sections square to the axis, every `spacing` mm
  radial     full flat planes containing the axis, every `step` degrees
  rings      cylinders around the axis, every `spacing` mm of radius

Flat cuts become flat faces (see step_sections). A cylinder cut becomes the part of the
cylinder that lies inside the scan, as true cylindrical faces: the cut is unrolled flat
(arc length x height), the inside regions are found there (shapely), and the regions'
outlines are wrapped back onto the cylinder as curves on its surface.
"""

import math

import numpy as np

from . import section as S
from . import step_sections as T

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
MODES = ("parallel", "radial", "rings")


def axis_vector(axis):
    if isinstance(axis, str):
        if axis.upper() not in AXES:
            raise ValueError("axis must be X, Y, Z or a direction [x, y, z]")
        return np.array(AXES[axis.upper()])
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if a.shape != (3,) or n < 1e-12:
        raise ValueError("axis must be X, Y, Z or a direction [x, y, z]")
    return a / n


def axis_name(axis):
    if isinstance(axis, str):
        return axis.upper()
    a = axis_vector(axis)
    return "[" + ", ".join(f"{x:.3g}" for x in a) + "]"


def frame(axis):
    """(a, e1, e2): the axis and two directions square to it. Angles are measured from e1
    towards e2 (anticlockwise looking down the axis). For X/Y/Z, e1 is the next axis
    round (Z: X, X: Y, Y: Z)."""
    a = axis_vector(axis)
    if isinstance(axis, str):
        e1 = np.array(AXES[{"X": "Y", "Y": "Z", "Z": "X"}[axis.upper()]])
    else:
        ref = np.eye(3)[int(np.argmin(np.abs(a)))]
        e1 = ref - (ref @ a) * a
        e1 /= np.linalg.norm(e1)
    return a, e1, np.cross(a, e1)


def extent(mesh, axis, centre=(0, 0, 0)):
    """(lowest, highest) position along the axis and the largest radius from it."""
    a = axis_vector(axis)
    d = np.asarray(mesh.points, float) - np.asarray(centre, float)
    h = d @ a
    r = np.linalg.norm(d - np.outer(h, a), axis=1)
    return float(h.min()), float(h.max()), float(r.max())


def _range(lo, hi, step, start=None, end=None):
    """Values every `step` from start to end; default: the multiples of step inside lo..hi
    (so sections land on round numbers)."""
    if step <= 0:
        raise ValueError("the spacing must be more than 0")
    if start is None:
        start = math.ceil((lo + 1e-9) / step) * step
    if end is None:
        end = math.floor((hi - 1e-9) / step) * step
    if end < start:
        return []
    n = int(math.floor((end - start) / step + 1e-9)) + 1
    if n > 2000:
        raise ValueError(f"that makes {n} cuts - use a larger spacing")
    return [start + i * step for i in range(n)]


# ---------------------------------------------------------------------------------------
# cut sets
# ---------------------------------------------------------------------------------------

def parallel_cuts(mesh, axis="Z", spacing=5.0, start=None, end=None, centre=(0, 0, 0)):
    """Flat sections square to the axis, every `spacing`. Positions are measured along the
    axis from the centre point (for X/Y/Z with the default centre: the coordinate)."""
    lo, hi, _ = extent(mesh, axis, centre)
    a, e1, e2 = frame(axis)
    c = np.asarray(centre, float)
    cuts = []
    name = axis_name(axis)
    for t in _range(lo, hi, spacing, start, end):
        if isinstance(axis, str) and not np.any(c):
            plane = S.axis_plane(name, t)
        else:
            plane = {"origin": c + t * a, "normal": a, "u": e1, "v": e2, "axis": None,
                     "base": c.copy(), "offset": float(t)}
        plane["label"] = f"Section {name} = {t:.3f}"
        plane["kind"] = "plane"
        cuts.append(plane)
    return cuts


def radial_cuts(axis="Z", step=30.0, start=0.0, centre=(0, 0, 0)):
    """Full flat planes that contain the axis, every `step` degrees from `start` (each
    plane cuts both sides, so 0..180 degrees covers all the way round)."""
    if step <= 0 or step > 180:
        raise ValueError("the angle step must be between 0 and 180 degrees")
    a, e1, e2 = frame(axis)
    c = np.asarray(centre, float)
    n = max(int(math.ceil(180.0 / step - 1e-9)), 1)
    cuts = []
    for i in range(n):
        ang = start + i * step
        t = math.radians(ang)
        radial = math.cos(t) * e1 + math.sin(t) * e2
        cuts.append({"origin": c.copy(), "normal": np.cross(radial, a), "u": radial,
                     "v": a.copy(), "axis": None, "base": c.copy(), "offset": 0.0,
                     "angle": float(ang), "kind": "plane",
                     "label": f"Radial {ang:g} deg about {axis_name(axis)}"})
    return cuts


def ring_cuts(mesh, axis="Z", spacing=5.0, start=None, end=None, centre=(0, 0, 0)):
    """Cylinders around the axis, radius every `spacing` from start to end (default: from
    one spacing out to the furthest point of the mesh)."""
    if not spacing > 0:
        raise ValueError("the spacing must be more than 0")
    _, _, rmax = extent(mesh, axis, centre)
    a, e1, e2 = frame(axis)
    if end is None:     # stop short of the outermost point, where a ring would only graze
        end = math.floor((rmax * (1 - 1e-4) - 1e-6) / spacing) * spacing
    radii = _range(0.0, rmax, spacing, start if start is not None else spacing, end)
    return [{"kind": "cylinder", "centre": np.asarray(centre, float), "axis": a, "e1": e1,
             "e2": e2, "radius": float(r),
             "label": f"Ring r = {r:.3f} about {axis_name(axis)}"} for r in radii if r > 0]


def make_cuts(mesh, mode, axis="Z", centre=(0, 0, 0), spacing=5.0, angle_step=30.0,
              start=None, end=None, start_angle=0.0):
    if mode in ("parallel", "rings") and not spacing > 0:
        raise ValueError("the spacing must be more than 0")
    if mode == "parallel":
        return parallel_cuts(mesh, axis, spacing, start, end, centre)
    if mode == "radial":
        return radial_cuts(axis, angle_step, start_angle, centre)
    if mode == "rings":
        return ring_cuts(mesh, axis, spacing, start, end, centre)
    raise ValueError(f"mode must be one of {', '.join(MODES)}")


# ---------------------------------------------------------------------------------------
# cylinder cuts
# ---------------------------------------------------------------------------------------

def cylinder_outline(mesh, cut):
    """
    Where a cylinder cut meets the mesh. Returns (loops, curves3d):
    loops: [{"sh": (N, 2) unrolled (arc length, height), "closed", "wraps"}], where a
    wrapping loop goes all the way round the axis (its arc length runs through 2*pi*r);
    curves3d: the same outlines in 3D, for previews.
    """
    c, a, e1, e2, r = cut["centre"], cut["axis"], cut["e1"], cut["e2"], cut["radius"]
    P, seg = cylinder_segments(mesh, c, a, e1, e2, r)
    if not len(seg):
        return [], []
    span = float(np.ptp(P, axis=0).max()) or 1.0
    chains = T.chain_segments(P, seg, 1e-6 * span + 1e-9)
    loops, curves = [], []
    C = 2 * math.pi * r
    for ch in chains:
        q = ch["pts"]
        if len(q) < 3:
            continue
        dq = q - c
        hh = dq @ a
        th = np.unwrap(np.arctan2(dq @ e2, dq @ e1))
        wraps = False
        if ch["closed"]:
            # the step back to the start: does the loop go round the axis?
            back = math.atan2(math.sin(th[0] - th[-1]), math.cos(th[0] - th[-1]))
            total = th[-1] + back - th[0]
            wraps = abs(total) > math.pi
        loops.append({"sh": np.c_[th * r, hh], "closed": ch["closed"], "wraps": wraps,
                      "length": float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()),
                      "period": C})
        curves.append(np.vstack([q, q[:1]]) if ch["closed"] else q)
    return loops, curves


def cylinder_segments(mesh, c, a, e1, e2, r, max_step=None):
    """
    The exact intersection of a triangle mesh with a cylinder (axis a through c, radius r)
    as line segments: (points (N, 3), segments (M, 2)).
    Each edge's crossings are solved exactly (shared by neighbouring triangles, so the
    outline joins up). Small triangles get a straight segment between their crossings;
    large ones (as in meshes made from CAD) get the true curve traced across them.
    """
    from .repair import faces_of

    V = np.asarray(mesh.points, float)
    F = faces_of(mesh)
    D = V - c
    x, y = D @ e1, D @ e2
    rho = np.hypot(x, y)
    r = float(r) * (1 + 1e-10) + 1e-12          # never exactly through a vertex
    if max_step is None:
        max_step = max(r * 0.03, 1e-6)

    # 1. candidate triangles: the cylinder passes between their nearest and furthest point
    A = np.stack([x[F], y[F]], axis=2)
    best = np.full(len(F), np.inf)
    for i in range(3):
        p0, p1 = A[:, i], A[:, (i + 1) % 3]
        d = p1 - p0
        t = np.clip(-(p0 * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
        best = np.minimum(best, np.linalg.norm(p0 + t[:, None] * d, axis=1))
    cr = [(A[:, (i + 1) % 3, 0] - A[:, i, 0]) * (-A[:, i, 1])
          - (A[:, (i + 1) % 3, 1] - A[:, i, 1]) * (-A[:, i, 0]) for i in range(3)]
    inside = ((cr[0] >= 0) & (cr[1] >= 0) & (cr[2] >= 0)) | \
             ((cr[0] <= 0) & (cr[1] <= 0) & (cr[2] <= 0))
    hit = np.where((np.where(inside, 0.0, best) <= r) & (rho[F].max(1) >= r))[0]
    if not len(hit):
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64)
    Fh = F[hit]

    # 2. exact crossings on every edge of those triangles (each edge solved once)
    E = np.sort(np.concatenate([Fh[:, [0, 1]], Fh[:, [1, 2]], Fh[:, [2, 0]]]), axis=1)
    E, einv = np.unique(E, axis=0, return_inverse=True)
    einv = einv.ravel().reshape(3, -1).T                     # (n_tri, 3) edge ids
    q0 = np.c_[x[E[:, 0]], y[E[:, 0]]]
    dd = np.c_[x[E[:, 1]], y[E[:, 1]]] - q0
    qa = (dd * dd).sum(1)
    qb = 2 * (q0 * dd).sum(1)
    qc = (q0 * q0).sum(1) - r * r
    disc = qb * qb - 4 * qa * qc
    ok = (qa > 1e-300) & (disc >= 0)
    sq = np.sqrt(np.where(ok, disc, 0))
    roots = np.full((len(E), 2), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        roots[:, 0] = np.where(ok, (-qb - sq) / (2 * qa), np.nan)
        roots[:, 1] = np.where(ok, (-qb + sq) / (2 * qa), np.nan)
    valid = (roots >= 0) & (roots <= 1)
    pid = np.full((len(E), 2), -1, dtype=np.int64)
    n_cross = int(valid.sum())
    pid[valid] = np.arange(n_cross)
    t = roots[valid]
    ei = np.nonzero(valid)[0]
    crossings = V[E[ei, 0]] + t[:, None] * (V[E[ei, 1]] - V[E[ei, 0]])
    pts = [crossings]
    n_pts = n_cross

    # 3. crossings per triangle; small triangles with two crossings: a straight segment
    tri_pids = pid[einv].reshape(len(Fh), 6)                 # up to 2 per edge
    count = (tri_pids >= 0).sum(1)
    L = np.linalg.norm(V[Fh] - V[np.roll(Fh, 1, axis=1)], axis=2).max(1)
    simple = (count == 2) & (L <= max_step)
    big = np.iinfo(np.int64).max
    segs = [np.sort(np.where(tri_pids[simple] >= 0, tri_pids[simple], big), axis=1)[:, :2]]

    # 4. the rest: trace the true curve across the triangle
    for k in np.nonzero(~simple)[0]:
        cross = [int(i) for i in tri_pids[k] if i >= 0]
        new, sg = _trace_triangle(V[Fh[k]], cross, crossings, c, a, e1, e2, r, max_step,
                                  n_pts)
        if new is not None and len(new):
            pts.append(new)
            n_pts += len(new)
        if sg:
            segs.append(np.asarray(sg, dtype=np.int64).reshape(-1, 2))
    P = np.vstack(pts)
    S2 = np.vstack(segs)
    S2 = S2[(S2[:, 0] != S2[:, 1]) & (S2.max(1) < len(P))]
    return P, S2


def _trace_triangle(tri, cross, crossings, c, a, e1, e2, r, max_step, first_new):
    """Segments of the cylinder/triangle intersection inside one triangle. Returns
    (new points or None, segments as index pairs into the global point list)."""
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    nn = np.linalg.norm(n)
    if nn < 1e-300:
        return None, []
    n = n / nn
    na = n @ a
    cp = crossings[cross] if cross else np.zeros((0, 3))
    th_c = np.arctan2((cp - c) @ e2, (cp - c) @ e1) if cross else np.zeros(0)

    v0, v1 = tri[1] - tri[0], tri[2] - tri[0]
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    den = d00 * d11 - d01 * d01

    def inside(p):
        if abs(den) < 1e-300:
            return False
        v2 = p - tri[0]
        d20, d21 = v2 @ v0, v2 @ v1
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        return v >= -1e-9 and w >= -1e-9 and v + w <= 1 + 1e-9

    if abs(na) < 1e-9:
        # a wall parallel to the axis: the cut is straight lines along the axis;
        # pair crossings at the same angle
        segs, used = [], set()
        for i in range(len(cross)):
            if i in used:
                continue
            for j in range(i + 1, len(cross)):
                if j not in used and abs(math.remainder(th_c[i] - th_c[j], 2 * math.pi)) < 1e-6:
                    segs.append((cross[i], cross[j]))
                    used.update((i, j))
                    break
        return None, segs

    def on_curve(th):
        th = np.atleast_1d(th)
        base = c + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
        h = ((tri[0] - base) @ n) / na
        return base + h[:, None] * a

    stretch = 1.0 / max(abs(na), 0.05)
    dth = max(min(max_step / r / stretch, math.radians(2)), 1e-4)
    new, segs = [], []
    nxt = first_new

    if not cross:
        # the whole ellipse may lie inside one big triangle
        if inside(on_curve(0.0)[0]):
            m = max(int(math.ceil(2 * math.pi / dth)), 12)
            q = on_curve(np.linspace(0, 2 * math.pi, m, endpoint=False))
            ids = list(range(nxt, nxt + len(q)))
            segs.extend(zip(ids, ids[1:] + ids[:1]))
            return q, segs
        return None, []
    order = np.argsort(th_c)
    ths = th_c[order]
    ids = [cross[i] for i in order]
    for i in range(len(ths)):
        t0 = ths[i]
        t1 = ths[(i + 1) % len(ths)] + (2 * math.pi if i == len(ths) - 1 else 0)
        if t1 - t0 < 1e-12:
            continue
        if not inside(on_curve((t0 + t1) / 2)[0]):
            continue
        m = max(int(math.ceil((t1 - t0) / dth)), 1)
        mid = np.linspace(t0, t1, m + 1)[1:-1]
        chain = [ids[i]]
        if len(mid):
            new.append(on_curve(mid))
            chain += list(range(nxt, nxt + len(mid)))
            nxt += len(mid)
        chain.append(ids[(i + 1) % len(ths)])
        segs.extend(zip(chain[:-1], chain[1:]))
    return (np.vstack(new) if new else None), segs


def cylinder_regions(loops, r, spacing):
    """
    The parts of the unrolled cylinder that are inside the scan, as shapely polygons in
    (arc length, height), each narrower than one turn so it makes a valid face.
    Even-odd rule: a point is inside if an odd number of outlines lie above it.
    """
    from shapely.geometry import Polygon, box
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union

    C = 2 * math.pi * r
    closed = [lp for lp in loops if lp["closed"]]
    if not closed:
        return [], []
    hs = np.concatenate([lp["sh"][:, 1] for lp in closed])
    top = hs.max() + 10 * spacing + 1.0
    bottom = hs.min() - 10 * spacing - 1.0
    shapes = []
    for lp in closed:
        if lp["wraps"]:
            q = lp["sh"]
            if q[-1, 0] < q[0, 0]:
                q = q[::-1]
            # one full turn, open: the end is the start one turn along
            q = np.vstack([q, q[:1] + [C, 0]])
            p = T.resample(q, spacing, closed=False)
            p[-1] = p[0] + [C, 0]
            poly = Polygon(np.vstack([p, [[p[-1, 0], top], [p[0, 0], top]]])).buffer(0)
        else:
            p = T.resample(lp["sh"], spacing, closed=True) if len(lp["sh"]) > 3 else lp["sh"]
            poly = Polygon(p).buffer(0)
        if poly.is_empty:
            continue
        # repeat round the cylinder; merge the copies first so their seams vanish
        shapes.append(unary_union([_shift(poly, k * C) for k in (-2, -1, 0, 1, 2)]))
    inside = None
    for sh in shapes:          # even-odd: symmetric difference of everything
        inside = sh if inside is None else inside.symmetric_difference(sh)
    if inside is None or inside.is_empty:
        return [], []
    # clean off hairline slivers and slits left where edges coincide
    eps = 1e-6 * spacing
    inside = inside.buffer(eps, join_style=2).buffer(-2 * eps, join_style=2) \
        .buffer(eps, join_style=2)

    # where to cut the turn open: at an angle that crosses as few outlines as possible
    any_wrap = any(lp["wraps"] for lp in closed)
    best, best_cost = 0.0, None
    for s0 in np.linspace(0, C, 72, endpoint=False):
        cost = sum(1 for lp in closed if not lp["wraps"] and _crosses(lp["sh"][:, 0], s0, C))
        if any_wrap:
            cost += sum(1 for lp in closed if not lp["wraps"]
                        and _crosses(lp["sh"][:, 0], s0 + C / 2, C))
        if best_cost is None or cost < best_cost:
            best, best_cost = s0, cost
    widths = [C / 2, C / 2] if any_wrap else [C]
    edges = [best + sum(widths[:i]) for i in range(len(widths) + 1)]
    out, x = [], best
    for w in widths:
        win = box(x, bottom, x + w, top)
        part = inside.intersection(win)
        x += w
        geoms = getattr(part, "geoms", [part])
        for g in geoms:
            if g.geom_type == "Polygon" and g.area > (spacing ** 2):
                out.append(orient(g, 1.0))
    return out, edges


def _shift(poly, dx):
    from shapely import affinity
    return affinity.translate(poly, xoff=dx)


def _crosses(s, s0, C):
    """Does an outline (arc lengths s, not wrapping) pass the line s = s0 (mod C)?"""
    lo, hi = s.min(), s.max()
    k = math.floor((lo - s0) / C)
    for j in (k, k + 1, k + 2):
        if lo <= s0 + j * C <= hi:
            return True
    return False


def cylinder_shape(mesh, cut, edge="spline", spacing=None, smoothing=2):
    """One cylinder cut as an OpenCASCADE compound of cylindrical faces (plus any outlines
    that don't close, as curves). Returns (shape or None, info)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire
    from OCP.Geom import Geom_CylindricalSurface
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt
    from OCP.ShapeFix import ShapeFix_Face
    from OCP.TopoDS import TopoDS_Compound

    info = {"section": cut["label"], "faces": 0, "holes": 0, "open_outlines": 0,
            "area": 0.0, "skipped_small": 0, "failed": 0}
    loops, curves = cylinder_outline(mesh, cut)
    if not loops:
        return None, info
    r = cut["radius"]
    if spacing is None:
        hs = np.concatenate([lp["sh"][:, 1] for lp in loops])
        span = max(float(np.ptp(hs)), 2 * math.pi * r * 0.25, 1e-6)
        spacing = min(span / 400.0, 2 * math.pi * r / 90.0)
    surf = Geom_CylindricalSurface(
        gp_Ax3(gp_Pnt(*map(float, cut["centre"])), gp_Dir(*map(float, cut["axis"])),
               gp_Dir(*map(float, cut["e1"]))), float(r))

    def to_uv(sh):
        sh = np.asarray(sh, float)
        return np.c_[sh[:, 0] / r, sh[:, 1]]

    def pieces(coords, mode, sm):
        """Edge pieces for a region outline. Points where it meets a cut line between
        half-turns are kept exactly (the neighbouring face shares them), and the runs
        between them are fitted on their own."""
        p = np.asarray(coords, float)[:-1]                 # shapely repeats the first point
        on_seam = np.zeros(len(p), bool)
        for x in seams:
            on_seam |= np.abs(p[:, 0] - x) < 1e-7 * (1 + abs(x))
        if not on_seam.any():
            return T.outline_pieces(T.resample(p, spacing, closed=True), True, mode,
                                    spacing, sm)
        k = int(np.argmax(on_seam))
        p = np.roll(p, -k, axis=0)
        on_seam = np.roll(on_seam, -k)
        idx = list(np.nonzero(on_seam)[0]) + [len(p)]
        q = np.vstack([p, p[:1]])
        out = []
        for i0, i1 in zip(idx[:-1], idx[1:]):
            run = q[i0:i1 + 1]
            if len(run) == 2 or (abs(run[0, 0] - run[-1, 0]) < 1e-7 * (1 + abs(run[0, 0]))
                                 and np.allclose(run[:, 0], run[0, 0])):
                out.append(("line", run[0], run[-1]))      # along the cut line: exact
                continue
            r2 = T.resample(run, spacing, closed=False)
            r2[0], r2[-1] = run[0], run[-1]               # keep the shared ends exactly
            out += T.outline_pieces(r2, False, mode, spacing, sm)
        return out

    def wire(coords):
        for mode, sm in ((edge, smoothing), ("polyline", 0)):
            try:
                mw = BRepBuilderAPI_MakeWire()
                for e in T.edges_on_surface(surf, pieces(coords, mode, sm), to_uv):
                    mw.Add(e)
                if mw.IsDone():
                    return mw.Wire()
            except Exception:
                pass
        raise RuntimeError("couldn't build an outline")

    comp = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(comp)
    empty = True
    regions, seams = cylinder_regions(loops, r, spacing)
    for poly in regions:
        try:
            mf = BRepBuilderAPI_MakeFace(surf, wire(poly.exterior.coords), True)
            for hole in poly.interiors:
                mf.Add(wire(hole.coords))
            fix = ShapeFix_Face(mf.Face())
            fix.FixOrientationMode = 1
            fix.Perform()
            face = T.checked_face(fix.Face())
            if face is None:
                raise RuntimeError("invalid face")
        except Exception:
            info["failed"] += 1
            continue
        bld.Add(comp, face)
        empty = False
        info["faces"] += 1
        info["holes"] += len(poly.interiors)
        info["area"] += T.face_area(face)
    for lp, q in zip(loops, curves):
        if not lp["closed"]:
            try:
                from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
                poly = BRepBuilderAPI_MakePolygon()
                for x, y, z in q:
                    poly.Add(gp_Pnt(float(x), float(y), float(z)))
                bld.Add(comp, poly.Wire())
                empty = False
                info["open_outlines"] += 1
            except Exception:
                info["failed"] += 1
    return (None if empty else comp), info


# ---------------------------------------------------------------------------------------
# all together
# ---------------------------------------------------------------------------------------

def cut_shape(mesh, cut, edge="spline", spacing=None, smoothing=2):
    if cut["kind"] == "cylinder":
        return cylinder_shape(mesh, cut, edge, spacing, smoothing)
    return T.section_shape(mesh, cut, edge, spacing, smoothing)


def build(mesh, cuts, edge="spline", spacing=None, smoothing=2, progress=None):
    """Make every cut: [(cut, shape or None, info)]. progress(i, n) after each."""
    if not T.available():
        raise RuntimeError("STEP surfaces need the optional OpenCASCADE package:"
                           " pip install cadquery-ocp")
    out = []
    for i, cut in enumerate(cuts):
        shape, info = cut_shape(mesh, cut, edge, spacing, smoothing)
        out.append((cut, shape, info))
        if progress is not None:
            progress(i + 1, len(cuts))
    return out


def write(path, built):
    named = [(cut["label"], shape) for cut, shape, _ in built if shape is not None]
    if not named:
        raise RuntimeError("none of the cuts meet the mesh")
    T.write_step(path, named)


def outline_curves(mesh, cut):
    """Quick 3D outlines of one cut (no CAD), for live previews: list of (N, 3) arrays."""
    if cut["kind"] == "cylinder":
        return cylinder_outline(mesh, cut)[1]
    loops = T.outline_loops(mesh, cut)
    out = []
    for lp in loops:
        q = T._to3d(cut, lp["pts"])
        out.append(np.vstack([q, q[:1]]) if lp["closed"] else q)
    return out


def describe_cuts(cuts):
    if not cuts:
        return "no cuts"
    kind = cuts[0]["kind"]
    if kind == "cylinder":
        return (f"{len(cuts)} ring(s), radius {cuts[0]['radius']:.3f} to"
                f" {cuts[-1]['radius']:.3f}")
    if "angle" in cuts[0]:
        return f"{len(cuts)} radial plane(s), {cuts[0]['angle']:g} to {cuts[-1]['angle']:g} deg"
    return f"{len(cuts)} section(s), {cuts[0]['offset']:.3f} to {cuts[-1]['offset']:.3f}"


def shape_mesh(shape, deflection=None):
    """Tessellate an OpenCASCADE shape into a pyvista mesh (for previews)."""
    import pyvista as pv
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if deflection is None:
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        bb = Bnd_Box()
        BRepBndLib.Add_s(shape, bb)
        lo, hi = bb.CornerMin(), bb.CornerMax()       # (Get() changed in OCP 8)
        deflection = max(lo.Distance(hi) / 1500.0, 1e-4)
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.3, True)
    pts, tris, off = [], [], 0
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        face = TopoDS.Face_s(ex.Current()) if hasattr(TopoDS, "Face_s") else TopoDS.Face(ex.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n = tri.NbNodes()
            P = np.empty((n, 3))
            for i in range(1, n + 1):
                q = tri.Node(i).Transformed(trsf)
                P[i - 1] = (q.X(), q.Y(), q.Z())
            F = np.empty((tri.NbTriangles(), 3), dtype=np.int64)
            for i in range(1, tri.NbTriangles() + 1):
                F[i - 1] = tri.Triangle(i).Get()
            F -= 1
            if face.Orientation() == TopAbs_REVERSED:
                F = F[:, ::-1]
            pts.append(P)
            tris.append(F + off)
            off += n
        ex.Next()
    if not pts:
        return None
    return pv.PolyData.from_regular_faces(np.vstack(pts), np.vstack(tris))
