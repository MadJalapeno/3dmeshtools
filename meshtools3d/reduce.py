"""Reduce triangle count to hit a target binary-STL file size."""

import numpy as np

# A binary STL is an 84-byte header plus exactly 50 bytes per triangle. Sizes use
# 1 MB = 1024 x 1024 bytes, which is what Windows Explorer shows.
MB = 1024 * 1024


def stl_mb(n_triangles):
    """Size in MB of a binary STL with this many triangles."""
    return (84 + 50 * int(n_triangles)) / MB


def triangles_for_mb(mb):
    """Largest triangle count whose binary STL fits in `mb` MB."""
    return max(100, int((mb * MB - 84) // 50))


def make_decimator(mesh, target_triangles, keep_edges=True):
    """
    Configured (not yet run) VTK quadric decimation. Quadric decimation removes
    triangles where the surface is flattest first, so detail is kept where it matters.
    Returned unrun so callers can run it in a thread and watch/abort it.
    """
    from vtkmodules.vtkFiltersCore import vtkQuadricDecimation

    alg = vtkQuadricDecimation()
    alg.SetInputData(mesh)
    alg.SetTargetReduction(1.0 - target_triangles / mesh.n_cells)
    alg.VolumePreservationOn()
    if keep_edges and hasattr(alg, "SetWeighBoundaryConstraintsByLength"):
        alg.SetWeighBoundaryConstraintsByLength(True)  # keep hole outlines / open edges
        alg.SetBoundaryWeightFactor(1.0)
    return alg


def decimator_output(alg):
    import pyvista as pv

    out = pv.wrap(alg.GetOutput()).copy()
    out.clear_data()  # new vertices: any per-vertex tracking (orig_id) no longer applies
    return out


def reduce_mesh(mesh, target_triangles, keep_edges=True):
    """Reduce `mesh` to about `target_triangles` triangles (returns a new mesh)."""
    if target_triangles >= mesh.n_cells:
        return mesh.copy()
    alg = make_decimator(mesh, target_triangles, keep_edges)
    alg.Update()
    return decimator_output(alg)


# ---------------------------------------------------------------------------------------
# Choosing the method
#
# VTK's quadric decimation (always available) is fast but can tear small holes, create
# non-manifold edges and flip triangles on dense scans. MeshLab's version (optional
# pymeshlab package) preserves the mesh topology - a watertight mesh stays watertight -
# at the cost of a large extra install. Use MeshLab when it's installed.
# ---------------------------------------------------------------------------------------


def meshlab_available():
    import importlib.util

    return importlib.util.find_spec("pymeshlab") is not None


def reduce_command(in_npz, out_npz, target, method="vtk", keep_edges=True):
    """Command line that runs a reduction in its own process (see reduce_worker)."""
    import sys

    return [sys.executable, "-m", "meshtools3d.reduce_worker", str(in_npz), str(out_npz),
            str(int(target)), method, "1" if keep_edges else "0"]


def worker_env():
    """Environment for the worker process, so it can import this package."""
    import os
    from pathlib import Path

    env = dict(os.environ)
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def reduce_mesh_meshlab(mesh, target_triangles):
    """Topology-preserving reduction with MeshLab, in this process (used by the CLI)."""
    import pyvista as pv

    from .reduce_worker import reduce_arrays

    v, f = reduce_arrays(mesh.points, mesh.regular_faces, target_triangles)
    return pv.PolyData.from_regular_faces(v, np.asarray(f, dtype=np.int64))


def damage_report(before, after):
    """
    What a reduction broke: new holes, non-manifold edges, flipped triangles, extra pieces.
    Returns a short sentence, or "" if nothing got worse.
    """
    from .repair import analyse_edges, boundary_loops, piece_labels

    def stats(m):
        e = analyse_edges(m)
        return (len(boundary_loops(m, e["boundary_edges"])), len(e["nonmanifold_edges"]),
                e["flipped_edges"], len(piece_labels(m)[1]))
    b, a = stats(before), stats(after)
    parts = []
    for name, x, y in zip(("hole(s)", "non-manifold edge(s)", "flipped edge(s)",
                           "extra piece(s)"), b, a):
        if y > x:
            parts.append(f"{y - x} {name}")
    return ", ".join(parts)


def surface_deviation(reference, reduced, samples=30000, seed=0):
    """
    Distances from a random sample of reference vertices (a mesh or an (N,3) array)
    to the reduced surface -> (mean, 95th percentile, max).
    """
    import pyvista as pv

    pts = np.asarray(reference.points if hasattr(reference, "points") else reference)
    if len(pts) > samples:
        pts = pts[np.random.default_rng(seed).choice(len(pts), samples, replace=False)]
    d = np.abs(pv.PolyData(pts).compute_implicit_distance(reduced)["implicit_distance"])
    return float(d.mean()), float(np.percentile(d, 95)), float(d.max())
