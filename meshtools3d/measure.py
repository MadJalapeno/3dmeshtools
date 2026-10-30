"""Measurements from picked points."""

import numpy as np


def distance(p1, p2):
    return float(np.linalg.norm(np.asarray(p2, float) - np.asarray(p1, float)))


def angle_at(p1, vertex, p3):
    """Angle P1-vertex-P3 in degrees (the angle at the middle point)."""
    a = np.asarray(p1, float) - vertex
    b = np.asarray(p3, float) - vertex
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-15 or nb < 1e-15:
        raise ValueError("two of the points coincide")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def circle_from_points(p1, p2, p3):
    """
    Circle through three points -> (center, radius, unit normal of its plane).
    Raises ValueError if the points are (nearly) in a line.
    """
    a, b, c = (np.asarray(p, float) for p in (p1, p2, p3))
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = n @ n
    scale = max(ab @ ab, ac @ ac, 1e-30)
    if nn < 1e-12 * scale * scale:
        raise ValueError("points are (nearly) in a line - no circle")
    center = a + (np.cross(n, ab) * (ac @ ac) + np.cross(ac, n) * (ab @ ab)) / (2 * nn)
    return center, float(np.linalg.norm(center - a)), n / np.sqrt(nn)


def circle_polyline(center, radius, normal, segments=96):
    """Points around a circle (closed: the last point equals the first)."""
    n = np.asarray(normal, float)
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    t = np.linspace(0, 2 * np.pi, segments + 1)
    return center + radius * (np.outer(np.cos(t), u) + np.outer(np.sin(t), v))


def describe(picks, plane=None):
    """
    Plain-text measurement summary for 1-3 picked points (and the current plane, if any).
    Returns a list of lines.
    """
    lines = []
    for i, p in enumerate(picks):
        line = f"P{i + 1}  X {p[0]:.4f}  Y {p[1]:.4f}  Z {p[2]:.4f}"
        if plane is not None and len(picks) < 3:
            n, c = plane
            line += f"   ({(np.asarray(p) - c) @ n:+.4f} from plane)"
        lines.append(line)
    if len(picks) >= 2:
        d = np.asarray(picks[1]) - picks[0]
        lines.append(f"P1-P2  {np.linalg.norm(d):.4f}   (dx {abs(d[0]):.4f}, dy {abs(d[1]):.4f},"
                     f" dz {abs(d[2]):.4f})")
    if len(picks) == 3:
        try:
            lines.append(f"Angle P1-P2-P3  {angle_at(picks[0], picks[1], picks[2]):.3f} deg")
            cen, r, _ = circle_from_points(*picks)
            lines.append(f"Circle through P1,P2,P3  diameter {2 * r:.4f}  (radius {r:.4f})"
                         f"  centre {cen[0]:.4f}, {cen[1]:.4f}, {cen[2]:.4f}")
        except ValueError:
            pass
    return lines
