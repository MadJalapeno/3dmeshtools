"""
Comparing a test mesh (usually a scan) with a reference (a CAD export or another mesh).

Alignment
    kabsch()        exact rigid fit of matched point pairs (3-point alignment)
    coarse_align()  automatic rough alignment from centroids and principal axes
    icp()           best fit: point-to-plane ICP, trimmed so missing or extra
                    regions of a scan don't pull the fit around
Deviation
    signed distance from each test vertex to the reference surface,
    positive = test lies outside the reference (extra material), negative = inside.
"""

import numpy as np

from .geometry import apply_to_points

# ---------------------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------------------


def rigid(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def kabsch(src, dst):
    """Rigid transform (rotation + translation, no scaling) that best maps src onto dst."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0])
    R = Vt.T @ D @ U.T
    return rigid(R, cd - R @ cs)


def surface_sample(mesh, n, seed=0):
    """n points spread evenly over the surface (area-weighted), with their face normals."""
    F = np.asarray(mesh.regular_faces)
    p = np.asarray(mesh.points, float)
    a, b, c = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    rng = np.random.default_rng(seed)
    tri = rng.choice(len(F), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[tri] + u[:, None] * (b - a)[tri] + v[:, None] * (c - a)[tri]
    normals = cross[tri] / np.maximum(area[tri], 1e-300)[:, None]
    return pts, normals


def principal_frame(points):
    c = points.mean(0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    axes = vt.copy()
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    return c, axes


class Target:
    """
    The reference surface, prepared for fast closest-point queries.

    With SciPy installed, a k-d tree over dense surface points (the vertices of a
    dense scan, or ~300k points sampled from a CAD tessellation) is built once and
    queried each ICP round; ICP then measures along each point's normal, so the
    sampling spacing doesn't limit accuracy. Without SciPy, VTK's exact closest-cell
    search is used (slower for very large references).
    """

    def __init__(self, mesh, dense=300_000, exact=False):
        self.mesh = mesh
        F = np.asarray(mesh.regular_faces)
        p = np.asarray(mesh.points, float)
        n = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
        self.cell_normals = n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        self.tree = None
        if exact:
            return
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            return
        if mesh.n_points >= dense:
            nm = mesh.compute_normals(point_normals=True, cell_normals=False,
                                      split_vertices=False, consistent_normals=False,
                                      auto_orient_normals=False)
            self.pts, self.normals = p, np.asarray(nm.point_data["Normals"], float)
        else:
            self.pts, self.normals = surface_sample(mesh, dense, seed=7)
        self.tree = cKDTree(self.pts)

    def closest(self, pts):
        pts = np.asarray(pts, float)
        if self.tree is not None:
            _, i = self.tree.query(pts, workers=-1)
            return self.pts[i], self.normals[i]
        ids, cp = self.mesh.find_closest_cell(pts, return_closest_point=True)
        return np.asarray(cp, float), self.cell_normals[np.asarray(ids)]


def icp(src_pts, target, M0=np.eye(4), iterations=40, keep=0.9, tol=1e-7, progress=None):
    """
    Point-to-plane ICP. Moves src_pts (sampled from the test mesh) onto the target.
    keep = fraction of closest pairs used each round (the rest are treated as outliers:
    scan noise, fixtures, areas the reference doesn't have).
    Returns (M, rms of kept pairs, fraction of points within 2x that rms).
    """
    M = np.array(M0, float)
    prev = None
    rms = np.inf
    for it in range(iterations):
        P = apply_to_points(M, src_pts)
        Q, N = target.closest(P)
        r = np.einsum("ij,ij->i", P - Q, N)
        d = np.linalg.norm(P - Q, axis=1)
        k = d <= np.quantile(d, keep)
        P, Q, N, r = P[k], Q[k], N[k], r[k]
        A = np.c_[np.cross(P, N), N]           # small-angle linearisation
        x, *_ = np.linalg.lstsq(A, -r, rcond=None)
        a, b, g = x[:3]
        R = np.array([[1, -g, b], [g, 1, -a], [-b, a, 1]])
        U, _, Vt = np.linalg.svd(R)            # re-orthonormalise
        step = rigid(U @ Vt, x[3:])
        M = step @ M
        rms = float(np.sqrt(np.mean(r ** 2)))
        if progress:
            progress(it + 1, iterations, rms)
        if prev is not None and abs(prev - rms) < tol * max(rms, 1e-12) + 1e-12:
            break
        prev = rms
    return (M,) + fit_quality(apply_to_points(M, src_pts), target, keep)


def fit_quality(P, target, keep=0.9):
    """(rms of the closest `keep` fraction of point-to-surface distances, fraction of
    points within 2x that) - how well aligned points sit on the target."""
    Q, N = target.closest(P)
    d = np.abs(np.einsum("ij,ij->i", P - Q, N))
    rms = float(np.sqrt(np.mean(np.sort(d)[: max(3, int(len(d) * keep))] ** 2)))
    return rms, float((d <= max(2 * rms, 1e-9)).mean())


def coarse_candidates(test_pts, ref_pts):
    """
    Rough alignments to try: as loaded, centroids matched, and the 4 ways of matching
    the principal axes of the two shapes.
    """
    ct, at = principal_frame(test_pts)
    cr, ar = principal_frame(ref_pts)
    cands = [("as loaded", np.eye(4)), ("centres matched", rigid(np.eye(3), cr - ct))]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        S = np.diag([sx, sy, sx * sy])        # keep it a rotation (det +1)
        R = ar.T @ S @ at
        cands.append((f"principal axes {sx:+d}{sy:+d}", rigid(R, cr - R @ ct)))
    return cands


def best_fit(test, ref, M0=None, samples=20000, keep=0.9, progress=None, stage=None):
    """
    Automatic alignment of test onto ref. With M0, refine from there; otherwise try
    each coarse candidate briefly and finish the best one.
    Returns (M, rms, inlier fraction, description).
    """
    target = Target(ref)
    src, _ = surface_sample(test, samples, seed=1)
    if M0 is not None:
        if stage:
            stage("Best fit...")
        M, rms, frac = icp(src, target, M0, iterations=60, keep=keep, progress=progress)
        M, rms, frac = _polish(src, ref, target, M, keep)
        return M, rms, frac, "best fit"
    ref_pts, _ = surface_sample(ref, samples, seed=2)
    small = src[np.random.default_rng(3).choice(len(src), min(3000, len(src)), replace=False)]
    best = None
    cands = coarse_candidates(src, ref_pts)
    cap = 0.02 * max(ref.length, 1e-9)
    for i, (name, C) in enumerate(cands):
        if stage:
            stage(f"Trying starting position {i + 1} of {len(cands)}...")
        M, _, _ = icp(small, target, C, iterations=15, keep=keep)
        # Judge each candidate on ALL points, each capped: a pose that fits 90% of the part
        # but leaves a boss or hole unmatched (e.g. a nearly symmetric part upside down)
        # must lose to one where everything matches.
        P = apply_to_points(M, small)
        Q, _ = target.closest(P)
        score = float(np.minimum(np.linalg.norm(P - Q, axis=1), cap).mean())
        if best is None or score < best[0]:
            best = (score, M, name)
    if stage:
        stage("Best fit...")
    M, rms, frac = icp(src, target, best[1], iterations=60, keep=keep, progress=progress)
    M, rms, frac = _polish(src, ref, target, M, keep)
    return M, rms, frac, f"best fit (start: {best[2]})"


def _polish(src, ref, target, M, keep):
    """For CAD-sized references, finish against the exact surface (not sample points)."""
    if target.tree is None or ref.n_cells > 200_000:
        return M, *fit_quality(apply_to_points(M, src), target, keep)
    return icp(src, Target(ref, exact=True), M, iterations=8, keep=keep)


# ---------------------------------------------------------------------------------------
# Deviation & statistics
# ---------------------------------------------------------------------------------------


def signed_distance(points, ref):
    """Signed distance from points to the reference surface (+ = outside)."""
    import pyvista as pv

    pts = pv.PolyData(np.asarray(points, float))
    return np.asarray(pts.compute_implicit_distance(ref)["implicit_distance"])


def vertex_areas(mesh):
    """Surface area each vertex stands for (a third of each triangle around it)."""
    F = np.asarray(mesh.regular_faces)
    p = np.asarray(mesh.points, float)
    area = 0.5 * np.linalg.norm(np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]]),
                                axis=1)
    w = np.zeros(mesh.n_points)
    for k in range(3):
        np.add.at(w, F[:, k], area / 3.0)
    return w


def _wpercentile(x, w, q):
    order = np.argsort(x)
    cw = np.cumsum(w[order])
    return float(x[order][min(np.searchsorted(cw, q / 100.0 * cw[-1]), len(x) - 1)])


def statistics(dev, tol, weights=None):
    """
    Deviation statistics. With weights (vertex_areas), every figure is per unit of
    surface area, so a densely triangulated corner doesn't count more than a big face.
    """
    dev = np.asarray(dev, float)
    w = np.ones_like(dev) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    a = np.abs(dev)
    mean = float((w * dev).sum())
    return {
        "points": int(dev.size),
        "mean": mean, "mean_abs": float((w * a).sum()),
        "std": float(np.sqrt((w * (dev - mean) ** 2).sum())),
        "rms": float(np.sqrt((w * dev ** 2).sum())),
        "min": float(dev.min()), "max": float(dev.max()),
        "p95_abs": _wpercentile(a, w, 95),
        "tol": float(tol),
        "within": float(w[a <= tol].sum() * 100),
        "above": float(w[dev > tol].sum() * 100),
        "below": float(w[dev < -tol].sum() * 100),
        "by_area": weights is not None,
    }


def tolerance_colormap(tol, limit, n=512):
    """
    Colour map for the range [-limit, +limit]: green inside +/-tol, cyan->blue below,
    yellow->red above (the usual inspection colours).
    """
    from matplotlib.colors import ListedColormap

    v = np.linspace(-limit, limit, n)
    c = np.zeros((n, 4))
    c[:, 3] = 1
    green = np.array([0.18, 0.75, 0.3])
    span = max(limit - tol, 1e-12)
    for i, x in enumerate(v):
        if abs(x) <= tol:
            c[i, :3] = green
        elif x > 0:
            t = min((x - tol) / span, 1)
            c[i, :3] = (1 - t) * np.array([1.0, 0.9, 0.2]) + t * np.array([0.85, 0.1, 0.1])
        else:
            t = min((-x - tol) / span, 1)
            c[i, :3] = (1 - t) * np.array([0.3, 0.85, 0.95]) + t * np.array([0.12, 0.2, 0.8])
    return ListedColormap(c)


def extreme_points(points, dev):
    """The worst positive and worst negative points: [(label, point, deviation)]."""
    dev = np.asarray(dev)
    pts = np.asarray(points, float)
    out = []
    i = int(np.argmax(dev))
    if dev[i] > 0:
        out.append(("Largest +", pts[i], float(dev[i])))
    i = int(np.argmin(dev))
    if dev[i] < 0:
        out.append(("Largest \u2212", pts[i], float(dev[i])))
    return out


def deviation_at(mesh, dev, point):
    """
    Deviation at any point on the mesh surface (not just at its vertices): the closest
    point on the surface and the deviation blended from its triangle's corners.
    """
    point = np.asarray(point, float)
    cid, closest = mesh.find_closest_cell(point, return_closest_point=True)
    ids = list(mesh.get_cell(int(cid)).point_ids)
    P = np.asarray(mesh.points, float)[ids]
    dev = np.asarray(dev, float)[ids]
    if len(ids) != 3:
        return np.asarray(closest, float), float(dev.mean())
    a, b, c = P
    v0, v1, v2 = b - a, c - a, np.asarray(closest, float) - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-300:
        return np.asarray(closest, float), float(dev.mean())
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.asarray(closest, float), float((1 - v - w) * dev[0] + v * dev[1] + w * dev[2])


def size_ratio_hint(test, ref):
    """If one part is ~25.4x the other, it was probably exported in inches."""
    lt, lr = test.length, ref.length
    if lt <= 0 or lr <= 0:
        return None
    r = lt / lr
    for factor, text in ((25.4, "the test mesh looks 25.4x too big (inches vs mm?)"),
                         (1 / 25.4, "the test mesh looks 25.4x too small (inches vs mm?)")):
        if abs(r / factor - 1) < 0.08:
            return factor, text
    return None
