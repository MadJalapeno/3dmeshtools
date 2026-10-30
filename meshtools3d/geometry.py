"""Planes, plane fitting and 4x4 transforms. Pure NumPy apart from face_data()."""

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-15:
        raise ValueError("zero-length vector")
    return v / n


def plane_from_points(p1, p2, p3):
    """Plane through three points -> (unit normal, center). Raises if collinear."""
    p1, p2, p3 = (np.asarray(p, float) for p in (p1, p2, p3))
    n = np.cross(p2 - p1, p3 - p1)
    scale = max(np.linalg.norm(p2 - p1), np.linalg.norm(p3 - p1), 1e-12) ** 2
    if np.linalg.norm(n) < 1e-9 * scale:
        raise ValueError("points are (nearly) collinear - pick a wider triangle")
    return unit(n), (p1 + p2 + p3) / 3.0


def fit_plane_lsq(pts):
    """Least-squares plane through points -> (unit normal, centroid, rms residual)."""
    pts = np.asarray(pts, float)
    c = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    rms = s[2] / np.sqrt(len(pts)) if len(pts) else 0.0
    return unit(vt[2]), c, rms


def orient_toward(n, center, body_points):
    """Flip n if needed so the bulk of the part is on the +n side of the plane."""
    side = np.mean((np.asarray(body_points) - center) @ n)
    return -n if side < 0 else n


def face_data(mesh):
    """Cell centers, unit cell normals and areas of a triangle mesh (pure NumPy - fast)."""
    F = np.asarray(mesh.regular_faces)
    p = np.asarray(mesh.points, float)
    a, b, c = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice_area, 1e-300)[:, None]
    return (a + b + c) / 3.0, normals, 0.5 * twice_area


def orient_normal(n, center, mesh, tol, faces=None):
    """
    Choose the sign of the plane normal (= the new +Z).

    If the plane lies on an actual face of the model, use the "lay flat on face"
    convention slicers use: the face's outward normal points down, so the part rests
    on that face. Otherwise (a plane cutting through the part, or a mesh with messy
    normals), put the bulk of the part above the plane.
    """
    cc, cn, area = faces if faces is not None else face_data(mesh)
    on_plane = (np.abs((cc - center) @ n) <= tol) & (np.abs(cn @ n) > 0.9)
    if on_plane.any():
        s = np.sum(area[on_plane] * (cn[on_plane] @ n))
        if abs(s) > 0.5 * area[on_plane].sum():  # normals agree with each other
            return -n if s > 0 else n
    return orient_toward(n, center, mesh.points)


def ransac_plane(points, tol, iterations=1500, sample=40000, seed=None, batch=100):
    """
    Find the plane supported by the most points within +/- tol.
    Returns (normal, center, inlier_mask over `points`) or None.
    """
    pts = np.asarray(points, float)
    if len(pts) < 3:
        return None
    rng = np.random.default_rng(seed)
    score_pts = pts if len(pts) <= sample else pts[rng.choice(len(pts), sample, replace=False)]

    best_count, best = -1, None
    for start in range(0, iterations, batch):
        k = min(batch, iterations - start)
        idx = rng.integers(0, len(score_pts), size=(k, 3))
        a, b, c = score_pts[idx[:, 0]], score_pts[idx[:, 1]], score_pts[idx[:, 2]]
        nrm = np.cross(b - a, c - a)
        lens = np.linalg.norm(nrm, axis=1)
        ok = lens > 1e-12
        if not ok.any():
            continue
        nrm, a = nrm[ok] / lens[ok, None], a[ok]
        d = -np.einsum("ij,ij->i", nrm, a)
        counts = (np.abs(score_pts @ nrm.T + d) <= tol).sum(axis=0)
        j = int(np.argmax(counts))
        if counts[j] > best_count:
            best_count, best = counts[j], (nrm[j], d[j])

    if best is None or best_count < 3:
        return None

    # Refine on all points: LSQ fit of inliers, twice (inlier set can shift slightly).
    n, d = best
    for _ in range(2):
        mask = np.abs(pts @ n + d) <= tol
        if mask.sum() < 3:
            break
        n, c, _ = fit_plane_lsq(pts[mask])
        d = -n @ c
    mask = np.abs(pts @ n + d) <= tol
    return n, pts[mask].mean(axis=0), mask


def tilt_degrees(n):
    return float(np.degrees(np.arccos(np.clip(abs(unit(n)[2]), -1, 1))))


# ---------------------------------------------------------------------------------------
# 4x4 transforms
# ---------------------------------------------------------------------------------------


def translation(t):
    M = np.eye(4)
    M[:3, 3] = t
    return M


def apply_to_points(M, pts):
    pts = np.asarray(pts, float)
    return pts @ M[:3, :3].T + M[:3, 3]


def rotation_to_z(n):
    """Rotation matrix taking unit vector n onto +Z."""
    n = unit(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z)
    s = np.linalg.norm(v)
    c = float(n @ z)
    if s < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s**2)


def leveling_transform(n, center, datum=None):
    """
    4x4 matrix that puts the plane (n, center) at Z=0 with n -> +Z.

    datum=None      : rotate about `center`; part keeps roughly its XY position.
    datum=(p1, p2)  : p1 -> origin, and the direction p1->p2 (projected) -> +X.
    """
    R = rotation_to_z(n)
    if datum is not None:
        p1, p2 = (np.asarray(p, float) for p in datum)
        v = R @ (p2 - p1)
        ang = np.arctan2(v[1], v[0])
        ca, sa = np.cos(-ang), np.sin(-ang)
        R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1.0]]) @ R
        t = -R @ p1
        t[2] = -(R @ center)[2]  # p1 may sit slightly off a refined plane
    else:
        center = np.asarray(center, float)
        t = -R @ center + np.array([center[0], center[1], 0.0])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def yaw_transform(direction, axis, pivot):
    """
    4x4 rotation about Z (through `pivot`) that makes the XY projection of `direction`
    parallel to the X or Y axis, using the smallest rotation (|angle| <= 90 deg).
    Returns (matrix, angle_degrees).
    """
    dx, dy = float(direction[0]), float(direction[1])
    if np.hypot(dx, dy) < 1e-12:
        raise ValueError("direction is vertical - it has no XY component")
    target = 0.0 if axis.upper() == "X" else np.pi / 2
    delta = target - np.arctan2(dy, dx)
    delta = (delta + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(delta), np.sin(delta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    pivot = np.array([pivot[0], pivot[1], 0.0])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, pivot - R @ pivot
    return M, float(np.degrees(delta))


def rotate_z_transform(degrees, pivot):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    pivot = np.array([pivot[0], pivot[1], 0.0])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, pivot - R @ pivot
    return M


def centering_transform(bounds, mode="xy"):
    """Translate so the bounding-box center is at the origin (XY only, or XYZ)."""
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    return translation([-(xmin + xmax) / 2, -(ymin + ymax) / 2,
                        -(zmin + zmax) / 2 if mode == "xyz" else 0.0])


def scale_transform(factor, pivot):
    """Uniform scale about `pivot`."""
    pivot = np.asarray(pivot, float)
    M = np.eye(4)
    M[:3, :3] *= factor
    M[:3, 3] = pivot - factor * pivot
    return M
