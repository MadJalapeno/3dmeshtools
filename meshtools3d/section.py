"""
Cross-sections for 3D Mesh Compare: cut the reference and the compared part with a plane
and draw both outlines in 2D, the part coloured by deviation, with "needles" showing the
gap (magnified) at regular spacing. Used by the window, the report and the command line.
"""

import io

import numpy as np

from .compare import tolerance_colormap

# For the X/Y/Z planes, the 2D axes match the standard views (Right, Front, Top).
AXIS_FRAMES = {
    "X": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "Y": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "Z": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
}


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-300)


def axis_plane(axis, value):
    """Plane for 'X'/'Y'/'Z' = value: dict(origin, normal, u, v, axis, base, offset)."""
    n, u, v = (np.array(a, float) for a in AXIS_FRAMES[axis.upper()])
    return {"origin": n * value, "normal": n, "u": u, "v": v, "axis": axis.upper(),
            "base": np.zeros(3), "offset": float(value)}


def plane_from_3_points(a, b, c):
    """Plane through three picked points; its 2D 'across' axis runs from a towards b."""
    a, b, c = (np.asarray(p, float) for p in (a, b, c))
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("The three points are in a line - pick points further apart.")
    n = _unit(n)
    u = _unit(b - a)
    v = np.cross(n, u)
    return {"origin": a.copy(), "normal": n, "u": u, "v": v, "axis": None, "base": a.copy(),
            "offset": 0.0}


def moved(plane, offset):
    """The same plane shifted along its normal to 'offset' (absolute for X/Y/Z planes,
    from the picked points otherwise)."""
    p = dict(plane)
    p["offset"] = float(offset)
    p["origin"] = (p["normal"] * offset if p["axis"] else p["base"] + p["normal"] * offset)
    return p


def offset_range(plane, *meshes):
    """(low, high) offsets along the plane normal that still cut the meshes."""
    lo, hi = np.inf, -np.inf
    for m in meshes:
        if m is None:
            continue
        b = np.asarray(m.bounds).reshape(3, 2)
        corners = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]])
        ref = 0.0 if plane["axis"] else plane["base"] @ plane["normal"]
        d = corners @ plane["normal"] - ref
        lo, hi = min(lo, d.min()), max(hi, d.max())
    return float(lo), float(hi)


def describe(plane):
    if plane.get("label"):
        return plane["label"]
    if plane["axis"]:
        return f"Section {plane['axis']} = {plane['offset']:.3f}"
    return f"Section through 3 points, offset {plane['offset']:+.3f}"


def axis_names(plane):
    if plane["axis"]:
        names = {"X": ("Y", "Z"), "Y": ("X", "Z"), "Z": ("X", "Y")}[plane["axis"]]
        return names
    return ("across", "up")


def _segments(sl):
    """(S, 2) point index pairs of a slice (its cells are lines or polylines)."""
    if sl.n_cells == 0:
        return np.zeros((0, 2), dtype=np.int64)
    lines = np.asarray(sl.lines)
    if len(lines) == 3 * sl.n_cells and (lines[::3] == 2).all():
        return lines.reshape(-1, 3)[:, 1:].astype(np.int64)
    out, i = [], 0
    while i < len(lines):
        k = lines[i]
        ids = lines[i + 1:i + 1 + k]
        out.extend(zip(ids[:-1], ids[1:]))
        i += k + 1
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def _closest_on_segments(P, A, B, chunk=256):
    """For each 2D point in P, the closest point on segments A->B."""
    out = np.empty_like(P)
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-300)
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk, None, :]
        t = np.clip(((p - A) * AB).sum(2) / L2, 0, 1)
        q = A + t[..., None] * AB
        d = ((p - q) ** 2).sum(2)
        j = d.argmin(1)
        out[s:s + chunk] = q[np.arange(len(j)), j]
    return out


def compute(ref, part, dev, plane, n_needles=70):
    """
    Cut both meshes with the plane. Returns a dict, or None if the plane misses the part:
      ref_seg  (R, 2, 2)   reference outline, in 2D plane coordinates
      part_seg (S, 2, 2)   part outline;  part_dev (S,) deviation along it
      pts (N, 2), pts_dev (N,)  points of the part outline
      needle_base, needle_tip_dir, needle_dev   needles (base on the reference outline)
      max / min: (2D point, deviation) of the largest + and - on this section
    With dev=None (a plain scan, nothing compared) the outline is drawn in one colour.
    """
    o, n, u, v = plane["origin"], plane["normal"], plane["u"], plane["v"]
    plain = dev is None
    if plain:
        dev = np.zeros(part.n_points)
    m = part.copy(deep=False)
    m.clear_data()
    m.point_data["deviation"] = np.asarray(dev, float)
    sp = m.slice(normal=n, origin=o)
    if sp.n_points == 0:
        return None
    sr = ref.slice(normal=n, origin=o) if ref is not None else None

    def to2d(P):
        P = np.asarray(P, float) - o
        return np.c_[P @ u, P @ v]

    pts = to2d(sp.points)
    pd = np.asarray(sp.point_data["deviation"], float)
    ps = _segments(sp)
    out = {"plane": plane, "plain": plain, "pts": pts, "pts_dev": pd, "part_seg": pts[ps],
           "part_dev": pd[ps].mean(1), "ref_seg": np.zeros((0, 2, 2))}
    if sr is not None and sr.n_points:
        rp = to2d(sr.points)
        out["ref_seg"] = rp[_segments(sr)]
    allp = np.vstack([pts] + ([out["ref_seg"].reshape(-1, 2)] if len(out["ref_seg"]) else []))
    span = allp.max(0) - allp.min(0)
    out["extent"] = float(max(span.max(), 1e-9))

    # needles: thin the part outline to roughly even spacing, then join each kept point to
    # the nearest point of the reference outline
    if len(out["ref_seg"]):
        spacing = out["extent"] / max(n_needles, 1)
        key = np.floor(pts / spacing).astype(np.int64)
        _, keep = np.unique(key, axis=0, return_index=True)
        P = pts[keep]
        Q = _closest_on_segments(P, out["ref_seg"][:, 0], out["ref_seg"][:, 1])
        d = P - Q
        ln = np.linalg.norm(d, axis=1)
        ok = ln > 1e-12
        out["needle_base"] = Q[ok]
        out["needle_dir"] = d[ok] / ln[ok, None]
        out["needle_dev"] = pd[keep][ok]
    else:
        out["needle_base"] = out["needle_dir"] = np.zeros((0, 2))
        out["needle_dev"] = np.zeros(0)
    i, j = int(np.argmax(pd)), int(np.argmin(pd))
    out["max"] = (pts[i], float(pd[i])) if pd[i] > 0 else None
    out["min"] = (pts[j], float(pd[j])) if pd[j] < 0 else None
    out["mean_abs"] = float(np.abs(pd).mean())
    return out


def nice_magnification(sec, tol):
    """Needle magnification so the longest needle is about 7% of the section's size."""
    big = max(float(np.abs(sec["needle_dev"]).max()) if len(sec["needle_dev"]) else 0, tol,
              1e-9)
    raw = 0.07 * sec["extent"] / big
    if raw <= 1:
        return 1.0
    e = 10 ** np.floor(np.log10(raw))
    for f in (1, 2, 5, 10):
        if f * e >= raw * 0.75:
            return float(f * e)
    return float(10 * e)


def summary(sec, tol):
    s = {"largest +": sec["max"][1] if sec["max"] else 0.0,
         "largest -": sec["min"][1] if sec["min"] else 0.0,
         "mean abs": sec["mean_abs"],
         "within": float((np.abs(sec["pts_dev"]) <= tol).mean() * 100)}
    return s


def draw(ax, sec, tol, limit, mag=None, dark=False, title=None, show_needles=True):
    """Draw a section on a matplotlib axes. Returns the magnification used."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    fg = "#d6d8dc" if dark else "#333333"
    ref_c = "#8fb4ff" if dark else "#2f5fb3"
    cmap = tolerance_colormap(tol, limit)

    def col(d):
        return cmap((np.clip(d, -limit, limit) + limit) / (2 * limit))

    if len(sec["ref_seg"]):
        ax.add_collection(LineCollection(sec["ref_seg"], colors=ref_c, linewidths=1.3,
                                         zorder=2))
    plain = sec.get("plain", False)
    part_c = "#e0a526" if dark else "#c47f00"
    ax.add_collection(LineCollection(sec["part_seg"],
                                     colors=part_c if plain else col(sec["part_dev"]),
                                     linewidths=2.4, zorder=3))
    if plain:
        show_needles = False
    if mag is None:
        mag = nice_magnification(sec, tol)
    if show_needles and len(sec["needle_dev"]):
        base = sec["needle_base"]
        tip = base + sec["needle_dir"] * np.abs(sec["needle_dev"])[:, None] * mag
        ax.add_collection(LineCollection(np.stack([base, tip], 1),
                                         colors=col(sec["needle_dev"]), linewidths=1.1,
                                         zorder=4))
    allp = np.vstack([sec["part_seg"].reshape(-1, 2)]
                     + ([sec["ref_seg"].reshape(-1, 2)] if len(sec["ref_seg"]) else []))
    lo, hi = allp.min(0), allp.max(0)
    pad = 0.06 * (hi - lo).max() + 1e-9
    ax.update_datalim([lo - pad, hi + pad])
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")  # fill the panel, true shape
    for key, colour in (("max", "#c62828"), ("min", "#1565c0")):
        if plain or sec[key] is None:
            continue
        p, d = sec[key]
        ax.plot([p[0]], [p[1]], "o", ms=6, color=colour, zorder=6)
        ax.annotate(f"{d:+.3f}", p, xytext=(10, 10 if key == "max" else -16),
                    textcoords="offset points", fontsize=8, color="white", zorder=7,
                    bbox={"boxstyle": "round,pad=0.25", "fc": colour, "ec": "none"})
    xn, yn = axis_names(sec["plane"])
    ax.set_xlabel(xn, color=fg, fontsize=8)
    ax.set_ylabel(yn, color=fg, fontsize=8)
    ax.tick_params(colors=fg, labelsize=7)
    for s in ax.spines.values():
        s.set_color(fg)
    ax.grid(True, color="#44474d" if dark else "#e3e3e3", lw=0.5, zorder=0)
    handles = ([Line2D([], [], color=ref_c, lw=1.3, label="Reference")]
               if len(sec["ref_seg"]) else [])
    handles.append(Line2D([], [], color=part_c, lw=2.4, label="Section outline") if plain
                   else Line2D([], [], color="#2fbf4d", lw=2.4,
                               label="Part (deviation colours)"))
    if show_needles and len(sec["needle_dev"]):
        handles.append(Line2D([], [], color=fg, lw=1, label=f"Needles: gap ×{mag:g}"))
    leg = ax.legend(handles=handles, fontsize=7, loc="lower center", ncol=3,
                    bbox_to_anchor=(0.5, 1.0), frameon=False, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_color(fg)
    if dark:
        ax.set_facecolor("#1f2023")
        ax.figure.set_facecolor("#1f2023")
    ax.set_title(title or describe(sec["plane"]), color=fg, fontsize=9, pad=18)
    return mag


def png(sec, tol, limit, title=None, figsize=(8, 4.6), dpi=110):
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=dpi)
    draw(fig.add_subplot(111), sec, tol, limit, title=title)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()


def report_entry(sec, tol, limit, title=None):
    """What the report needs for one section: title, png and summary numbers."""
    title = title or describe(sec["plane"])
    return {"title": title, "png": png(sec, tol, limit, title), "summary": summary(sec, tol)}


def parse_cli(text):
    """'Z=12.5' -> axis plane."""
    try:
        axis, value = text.split("=")
        return axis_plane(axis.strip(), float(value))
    except Exception:
        raise ValueError(f"bad section '{text}': use AXIS=VALUE, e.g. Z=12.5") from None
