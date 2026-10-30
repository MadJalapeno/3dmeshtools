"""
Mesh health checks and simple repairs for scan meshes:
holes / open edges, non-manifold edges, flipped triangles, separate pieces,
removing small floating pieces, and filling small holes.
"""

import numpy as np

# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


def faces_of(mesh):
    """(N, 3) int64 triangle vertex indices."""
    return np.asarray(mesh.regular_faces, dtype=np.int64)


def submesh(mesh, keep_cells):
    """
    New mesh with only the given cells (bool mask or indices), dropping unused points.
    Keeps triangle orientation, cell order and per-point arrays (e.g. orig_id).
    """
    import pyvista as pv

    F = faces_of(mesh)[keep_cells]
    used = np.unique(F)
    remap = np.full(mesh.n_points, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    out = pv.PolyData.from_regular_faces(np.asarray(mesh.points)[used], remap[F])
    for name in mesh.point_data.keys():
        out.point_data[name] = np.asarray(mesh.point_data[name])[used]
    return out


def _trace_loops(edges):
    """
    Split boundary edges (E, 2) into closed loops, returned as lists of edge indices.

    Where two holes touch at a single vertex (a "figure 8"), they are split into two
    separate loops - treating them as one hole can't be filled cleanly.
    """
    adj = {}
    for i, (a, b) in enumerate(edges):
        adj.setdefault(int(a), []).append(i)
        adj.setdefault(int(b), []).append(i)
    used = np.zeros(len(edges), bool)
    nxt = {v: 0 for v in adj}  # per-vertex cursor into adj, so each edge is looked at once

    def next_edge(v):
        lst = adj[v]
        while nxt[v] < len(lst) and used[lst[nxt[v]]]:
            nxt[v] += 1
        return lst[nxt[v]] if nxt[v] < len(lst) else None

    loops = []
    for e0 in range(len(edges)):
        if used[e0]:
            continue
        start = int(edges[e0, 0])
        path_v, path_e, pos = [start], [], {start: 0}
        cur, e = start, e0
        while e is not None:
            used[e] = True
            a, b = int(edges[e, 0]), int(edges[e, 1])
            other = b if a == cur else a
            path_e.append(e)
            if other in pos:                      # closed a loop: cut it off the path
                k = pos[other]
                loops.append(path_e[k:])
                for vtx in path_v[k + 1:]:
                    del pos[vtx]
                path_v, path_e = path_v[:k + 1], path_e[:k]
            else:
                pos[other] = len(path_v)
                path_v.append(other)
            cur = other
            e = next_edge(cur)
            if e is None and path_e:              # an open chain (damaged boundary)
                loops.append(path_e)
                break
    return loops


# ---------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------


def analyse_edges(mesh):
    """
    Edge-based checks in one pass.
    Returns dict:
      boundary_edges     (B, 2) vertex pairs used by only one triangle (= hole outlines),
                         in the direction they run in that triangle
      nonmanifold_edges  (K, 2) vertex pairs shared by 3+ triangles
      flipped_edges      count of edges where both neighbouring triangles run the same
                         way round (one of them faces the wrong way)
    """
    F = faces_of(mesh)
    n = np.int64(mesh.n_points)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    key = und[:, 0] * n + und[:, 1]
    uniq, first, cnt = np.unique(key, return_index=True, return_counts=True)
    boundary = e[first[cnt == 1]]
    nonmanifold = und[first[cnt > 2]]
    dkey = e[:, 0] * n + e[:, 1]
    _, dcnt = np.unique(dkey, return_counts=True)
    return {"boundary_edges": boundary, "nonmanifold_edges": nonmanifold,
            "flipped_edges": int((dcnt > 1).sum())}


def boundary_loops(mesh, boundary_edges=None):
    """
    Holes / open edges, one entry per closed loop of open edges.
    Returns a list (largest first) of dicts: edges (indices into boundary_edges), ids
    (vertices), n_edges, size (across: the diagonal of the loop's bounding box), center.
    """
    if boundary_edges is None:
        boundary_edges = analyse_edges(mesh)["boundary_edges"]
    if len(boundary_edges) == 0:
        return []
    pts = np.asarray(mesh.points)
    loops = []
    for le in _trace_loops(boundary_edges):
        le = np.asarray(le)
        verts = np.unique(boundary_edges[le])
        p = pts[verts]
        loops.append({"edges": le, "ids": verts, "n_edges": len(le),
                      "size": float(np.linalg.norm(p.max(0) - p.min(0))),
                      "center": p.mean(0)})
    loops.sort(key=lambda d: -d["size"])
    return loops


def piece_labels(mesh):
    """
    Label each triangle with the separate piece (shell) it belongs to.
    Returns (labels per cell, triangle count per label); label 0 is the largest piece.
    """
    tmp = mesh.copy(deep=False)
    tmp.clear_data()
    tmp.cell_data["cid"] = np.arange(mesh.n_cells)
    con = tmp.connectivity("all")
    rid = np.asarray(con.cell_data["RegionId"])
    cid = np.asarray(con.cell_data["cid"])
    labels = np.empty(mesh.n_cells, dtype=np.int64)
    labels[cid] = rid
    counts = np.bincount(labels)
    order = np.argsort(-counts, kind="stable")  # relabel so 0 = largest
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels], counts[order]


def signed_volume(mesh):
    """Volume by the divergence theorem; negative means the mesh is inside-out."""
    F = faces_of(mesh)
    p = np.asarray(mesh.points, float)
    v0, v1, v2 = p[F[:, 0]], p[F[:, 1]], p[F[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def mesh_report(mesh):
    """Everything worth knowing about a scan mesh's health, as a dict."""
    F = faces_of(mesh)
    p = np.asarray(mesh.points, float)
    cross = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    edges = analyse_edges(mesh)
    loops = boundary_loops(mesh, edges["boundary_edges"])
    _, piece_counts = piece_labels(mesh)
    vol = signed_volume(mesh)
    watertight = not loops and len(edges["nonmanifold_edges"]) == 0
    bb = mesh.bounds
    return {
        "triangles": int(mesh.n_cells),
        "vertices": int(mesh.n_points),
        "size": (bb[1] - bb[0], bb[3] - bb[2], bb[5] - bb[4]),
        "area": float(areas.sum()),
        "volume": abs(vol) if watertight else None,
        "inside_out": watertight and vol < 0,
        "watertight": watertight,
        "holes": loops,
        "open_edges": int(len(edges["boundary_edges"])),
        "nonmanifold_edges": int(len(edges["nonmanifold_edges"])),
        "flipped_edges": edges["flipped_edges"],
        "degenerate": int((areas <= 1e-12 * max(mesh.length, 1e-9) ** 2).sum()),
        "pieces": piece_counts.tolist(),
        "_edges": edges,
    }


# ---------------------------------------------------------------------------------------
# Repairs
# ---------------------------------------------------------------------------------------


def small_piece_mask(labels, counts, min_fraction=0.0, keep_largest_only=False):
    """Bool mask over cells: True for triangles in pieces that would be removed."""
    if keep_largest_only:
        return labels != 0
    limit = min_fraction * counts[0]
    return counts[labels] < limit


def remove_small_pieces(mesh, min_fraction=0.05, keep_largest_only=False, labels=None):
    """
    Remove separate pieces with fewer than min_fraction x (triangles in the largest piece).
    Returns (new mesh, pieces removed, triangles removed).
    """
    if labels is None:
        labels, counts = piece_labels(mesh)
    else:
        labels, counts = labels
    drop = small_piece_mask(labels, counts, min_fraction, keep_largest_only)
    if not drop.any():
        return mesh.copy(), 0, 0
    removed_pieces = int(len(np.unique(labels[drop])))
    return submesh(mesh, ~drop), removed_pieces, int(drop.sum())


def fill_holes(mesh, max_size):
    """
    Fill holes whose size (across) is at most max_size, in model units.

    Triangular holes get a single triangle. Larger holes are fanned from a new point
    at the hole's centre: that never re-uses an existing edge (which would create
    non-manifold edges on scan holes whose outline folds back on itself), and each new
    triangle runs opposite to the hole edge it closes, so it faces the same way as the
    surrounding surface.
    Returns (new mesh, holes filled, holes left open).
    """
    import pyvista as pv

    edges = analyse_edges(mesh)["boundary_edges"]
    loops = boundary_loops(mesh, edges)
    if not loops:
        return mesh.copy(), 0, 0
    pts = np.asarray(mesh.points)
    new_faces, new_pts = [], []
    filled = 0
    for lp in loops:
        if lp["size"] > max_size:
            continue
        ge = edges[lp["edges"]]
        if len(ge) == 3 and len(np.unique(ge)) == 3:
            u, v = ge[0]
            w = ge[ge[:, 0] == v][0, 1] if (ge[:, 0] == v).any() else None
            if w is not None:
                new_faces.append([[u, w, v]])
                filled += 1
                continue
        k = mesh.n_points + len(new_pts)
        new_pts.append(pts[lp["ids"]].mean(axis=0))
        new_faces.append(np.c_[ge[:, 1], ge[:, 0], np.full(len(ge), k)])
        filled += 1
    if not filled:
        return mesh.copy(), 0, len(loops)
    F = np.vstack([faces_of(mesh)] + [np.asarray(f, dtype=np.int64) for f in new_faces])
    P = np.vstack([pts] + ([np.asarray(new_pts)] if new_pts else []))
    out = pv.PolyData.from_regular_faces(P.astype(pts.dtype), F)
    for name in mesh.point_data.keys():
        old = np.asarray(mesh.point_data[name])
        pad = np.full((len(new_pts),) + old.shape[1:], -1, dtype=old.dtype)
        out.point_data[name] = np.concatenate([old, pad])
    return out, filled, len(loops) - filled
