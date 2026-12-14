"""
How far the current mesh is from the original, per vertex (for the deviation colour map).

Each mesh read by files.read_mesh carries a per-vertex "orig_id". As long as the
vertices still correspond to the original ones (transforms, flattening, removing
pieces, filling holes), the deviation is simply how far each vertex moved - exact and
instant. After a file-size reduction the vertices are new, so the distance to the
original surface is measured instead (slower, but the reduced mesh is small).
"""

import numpy as np

SIGN_NOTE = "positive = moved outwards (material added), negative = inwards (removed)"


def _ids(reference, current):
    if "orig_id" not in current.point_data or "orig_id" not in reference.point_data:
        return None
    ids = np.asarray(current.point_data["orig_id"]).astype(np.int64)
    if ids.size == 0 or ids.max() >= reference.n_points:
        return None
    return ids


def vertex_deviation(reference, current, task=None):
    """
    Signed distance of every vertex of `current` from the `reference` surface.
    Both meshes must already be in the same coordinate frame.
    Vertices that still have an original id are compared with that original vertex
    (exact); any others (e.g. after a reduction, or hole-fill centre points) are measured
    against the reference surface. `task` (optional) gets .progress updates and can
    hold the VTK filter so it can be aborted.
    """
    import pyvista as pv
    from vtkmodules.vtkFiltersGeneral import vtkDistancePolyDataFilter

    ids = _ids(reference, current)
    cur = np.asarray(current.points, float)
    out = np.zeros(len(cur))
    known = ids >= 0 if ids is not None else np.zeros(len(cur), bool)
    if known.any():
        ref = reference.compute_normals(point_normals=True, cell_normals=False,
                                        split_vertices=False, consistent_normals=False,
                                        auto_orient_normals=False)
        disp = cur[known] - np.asarray(ref.points, float)[ids[known]]
        normals = np.asarray(ref.point_data["Normals"])[ids[known]]
        mag = np.linalg.norm(disp, axis=1)
        out[known] = np.where(np.einsum("ij,ij->i", disp, normals) < 0, -mag, mag)
    rest = ~known
    if rest.any():
        probe = pv.PolyData(cur[rest]) if not rest.all() else current
        if rest.all() and probe.n_cells == 0:
            probe = pv.PolyData(cur)
        alg = vtkDistancePolyDataFilter()
        alg.SetInputData(0, probe)
        alg.SetInputData(1, reference)
        alg.SignedDistanceOn()
        alg.ComputeSecondDistanceOff()
        if hasattr(alg, "ComputeCellCenterDistanceOff"):
            alg.ComputeCellCenterDistanceOff()  # only vertex distances are needed
        if task is not None:
            task.alg = alg
            alg.AddObserver("ProgressEvent",
                            lambda o, e: setattr(task, "progress", o.GetProgress()))
        alg.Update()
        out[rest] = np.asarray(pv.wrap(alg.GetOutput()).point_data["Distance"])
    return out


def summary(dev):
    a = np.abs(dev)
    return {"mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max()),
            "changed": int((a > 1e-9).sum())}
