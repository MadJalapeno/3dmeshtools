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


def _trace_directed(edges):
    """
    Closed loops that follow the edge directions (a->b then b->c ...). Returns (loops,
    used mask). Edges that can't be closed into a loop this way are left unused.
    """
    out = {}
    for i, a in enumerate(edges[:, 0]):
        out.setdefault(int(a), []).append(i)
    used = np.zeros(len(edges), bool)
    loops = []
    for e0 in range(len(edges)):
        if used[e0]:
            continue
        start = int(edges[e0, 0])
        path, seen, e = [], set(), e0
        while e is not None and e not in seen:
            seen.add(e)
            path.append(e)
            b = int(edges[e, 1])
            if b == start:
                break
            e = next((j for j in out.get(b, ()) if not used[j] and j not in seen), None)
        if path and int(edges[path[-1], 1]) == start:
            used[path] = True
            # a loop that passes the same vertex twice is two holes touching: split it
            loops.extend(_split_at_repeats(edges, path))
    return loops, used


def _split_at_repeats(edges, path):
    stack_v, stack_e, pos, loops = [int(edges[path[0], 0])], [], {}, []
    pos[stack_v[0]] = 0
    for e in path:
        b = int(edges[e, 1])
        stack_e.append(e)
        if b in pos:
            k = pos[b]
            loops.append(stack_e[k:])
            for v in stack_v[k + 1:]:
                del pos[v]
            stack_v, stack_e = stack_v[:k + 1], stack_e[:k]
        else:
            pos[b] = len(stack_v)
            stack_v.append(b)
    return loops


def _trace_loops(edges):
    """
    Split boundary edges (E, 2) into loops, returned as lists of edge indices.
    Loops follow the edge directions where they can; any edges left over (a damaged
    boundary) are traced ignoring direction.
    """
    edges = np.asarray(edges)
    loops, used = _trace_directed(edges)
    rest = np.where(~used)[0]
    if len(rest):
        loops += [[int(rest[i]) for i in lp] for lp in _trace_undirected(edges[rest])]
    return loops


def _trace_undirected(edges):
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


def _edge_tables(F, n):
    """Per face-corner edges: directed (E,2), owning cell, undirected key inverse/counts."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    cid = np.tile(np.arange(len(F)), 3)
    und = np.sort(e, axis=1)
    _, inv, cnt = np.unique(und[:, 0] * n + und[:, 1], return_inverse=True,
                            return_counts=True)
    return e, cid, inv.ravel(), cnt


def orient_faces(F, n_points):
    """
    Make neighbouring triangles run the same way round (fixes flipped triangles).
    Each connected patch keeps the orientation most of its triangles already have.
    Returns (new faces, number of triangles flipped).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    F = np.asarray(F, dtype=np.int64)
    if len(F) == 0:
        return F.copy(), 0
    e, cid, inv, cnt = _edge_tables(F, np.int64(n_points))
    # pairs of triangles sharing a manifold edge
    sel = cnt[inv] == 2
    order = np.argsort(inv[sel], kind="stable")
    c2 = cid[sel][order].reshape(-1, 2)
    d2 = e[sel][order].reshape(-1, 2, 2)
    same = (d2[:, 0, 0] == d2[:, 1, 0])  # same direction = disagree in orientation
    nf = len(F)
    G = coo_matrix((np.ones(len(c2)), (c2[:, 0], c2[:, 1])), shape=(nf, nf)).tocsr()
    G = G + G.T
    lo, hi = c2.min(1), c2.max(1)
    pkey = lo * nf + hi
    korder = np.argsort(pkey, kind="stable")
    pkey, psame = pkey[korder], same[korder]
    _, comp = connected_components(G, directed=False)
    flip = np.zeros(nf, bool)
    starts = np.unique(comp, return_index=True)[1]
    for seed in starts:
        nodes, pred = breadth_first_order(G, int(seed), directed=False)
        if len(nodes) > 1:
            v = nodes[1:]
            q = pred[v]
            k = np.minimum(q, v) * nf + np.maximum(q, v)
            s_edge = psame[np.searchsorted(pkey, k)]
            pos = np.empty(nf, np.int64)
            pos[nodes] = np.arange(len(nodes))
            par_pos = pos[q]
            local = np.zeros(len(nodes), bool)
            for i in range(1, len(nodes)):  # a parent always comes before its child
                local[i] = local[par_pos[i - 1]] ^ s_edge[i - 1]
            if local.sum() * 2 > len(nodes):  # keep the majority orientation
                local = ~local
            flip[nodes] = local
    out = F.copy()
    out[flip] = out[flip][:, ::-1]
    return out, int(flip.sum())


def fix_damage(mesh, max_rounds=10):
    """
    Clear up the kind of damage left by scanners and file-size reduction, so holes
    become clean loops that can be filled:
      - remove zero-area triangles and triangles on non-manifold edges
        (edges shared by 3+ triangles), leaving small clean holes in their place;
      - turn flipped triangles round so the whole surface faces one way;
      - where the surface is twisted so no single way round works (it happens where a
        reduction folds triangles over), remove the triangles on the twist.
    Returns (new mesh, triangles removed, triangles flipped).
    """
    import pyvista as pv

    pts = np.asarray(mesh.points)
    F = faces_of(mesh)
    keep_pt = np.ones(mesh.n_points, bool)
    removed = flipped = 0
    lim = 1e-12 * max(mesh.length, 1e-9) ** 2
    for _ in range(max_rounds):
        n = np.int64(mesh.n_points)
        e, cid, inv, cnt = _edge_tables(F, n)
        bad = np.zeros(len(F), bool)
        bad[cid[cnt[inv] > 2]] = True
        bad |= (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
        p0, p1, p2 = pts[F[:, 0]], pts[F[:, 1]], pts[F[:, 2]]
        bad |= 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1) <= lim
        if bad.any():
            removed += int(bad.sum())
            F = F[~bad]
            continue
        F, nfl = orient_faces(F, n)
        flipped += nfl
        e, cid, _, _ = _edge_tables(F, n)
        _, dinv, dcnt = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True,
                                  return_counts=True)
        twist = np.zeros(len(F), bool)
        twist[cid[dcnt[dinv.ravel()] > 1]] = True
        if not twist.any():
            break
        removed += int(twist.sum())
        F = F[~twist]
    if not removed and not flipped:
        return mesh.copy(), 0, 0
    used = np.unique(F)
    keep_pt[:] = False
    keep_pt[used] = True
    remap = np.full(mesh.n_points, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    out = pv.PolyData.from_regular_faces(pts[used], remap[F])
    for name in mesh.point_data.keys():
        out.point_data[name] = np.asarray(mesh.point_data[name])[used]
    return out, removed, flipped


def needs_fixing(report):
    """True if fix_damage would change something in a mesh with this mesh_report."""
    return bool(report["nonmanifold_edges"] or report["flipped_edges"] or report["degenerate"])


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
