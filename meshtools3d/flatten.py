"""Snap a rough, nominally flat scanned face exactly onto its plane."""

import numpy as np

from .geometry import unit


def flatten_heights(d, depth, outer):
    """
    New signed distance from the plane for vertices at signed distance d.
      |d| <= depth          -> 0 (snapped onto the plane)
      depth < |d| < outer   -> smoothly eased (C1 Hermite blend, never folds over)
      |d| >= outer          -> unchanged
    """
    d = np.asarray(d, float)
    x = np.abs(d)
    h = x.copy()
    h[x <= depth] = 0.0
    m = (x > depth) & (x < outer)
    t = (x[m] - depth) / (outer - depth)
    h[m] = (-2 * t**3 + 3 * t**2) * outer + (t**3 - t**2) * (outer - depth)
    return np.sign(d) * h


def suggest_flatten_depth(points, n, c, tol):
    """About 3x the RMS roughness of the points near the plane (clamped to sane limits)."""
    d = (np.asarray(points) - c) @ n
    near = np.abs(d) <= tol
    if near.sum() < 10:
        return tol
    rms = float(np.sqrt(np.mean(d[near] ** 2)))
    return float(np.clip(3 * rms, tol * 0.25, tol * 2))


def flatten_to_plane(mesh, n, c, depth, blend=None, seed_points=None, whole_plane=False):
    """
    Snap a rough face onto the plane (n, c), moving vertices only along n.

    Only the connected patch of surface that contains `seed_points` (or, without seeds,
    the patch with the most points on the plane) is touched unless whole_plane=True,
    so other surfaces that happen to cross the plane are left alone.
    Returns (new_points, n_snapped, n_eased).
    """
    import pyvista as pv

    n = unit(n)
    blend = depth if blend is None else blend
    outer = depth + max(blend, 1e-9)
    pts = np.asarray(mesh.points)
    d = (pts - c) @ n
    zone = np.abs(d) < outer
    if not whole_plane and zone.any():
        tmp = pv.PolyData(pts, mesh.faces)
        tmp.point_data["pid"] = np.arange(len(pts))
        sub = tmp.extract_points(zone, adjacent_cells=False, include_cells=True)
        con = sub.connectivity("all")
        rid = np.asarray(con.point_data["RegionId"])
        ids = np.asarray(con.point_data["pid"])
        keep = set()
        for sp in (seed_points or []):
            j = int(np.argmin(np.linalg.norm(pts[ids] - sp, axis=1)))
            keep.add(int(rid[j]))
        if not keep:
            on_plane = (np.abs(d[ids]) <= depth).astype(float)
            keep.add(int(np.argmax(np.bincount(rid, weights=on_plane))))
        sel = np.zeros(len(pts), bool)
        sel[ids[np.isin(rid, list(keep))]] = True
        zone &= sel
    new_d = flatten_heights(d, depth, outer)
    new_pts = pts + np.outer(np.where(zone, new_d - d, 0.0), n)
    snapped = int((zone & (np.abs(d) <= depth)).sum())
    eased = int((zone & (np.abs(d) > depth)).sum())
    return new_pts, snapped, eased
