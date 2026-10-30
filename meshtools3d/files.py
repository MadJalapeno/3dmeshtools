"""Reading and writing meshes and transform matrices."""

from pathlib import Path

import numpy as np


# Both cases: the macOS file dialog matches extensions case-sensitively, and scanners often
# save ".STL".
MESH_FILTER = "Meshes (*.stl *.STL *.ply *.PLY *.obj *.OBJ);;All files (*)"


def read_mesh(path):
    """
    Read STL / PLY / OBJ as a triangle PolyData. Adds a per-vertex "orig_id" so later
    steps can tell exactly how far each original vertex has moved.
    """
    import pyvista as pv

    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    if not mesh.is_all_triangles:
        mesh = mesh.triangulate()
    mesh.clear_data()
    mesh.point_data["orig_id"] = np.arange(mesh.n_points, dtype=np.int32)
    return mesh


def save_stl(mesh, path):
    out = mesh.copy(deep=False)
    out.clear_data()
    out.save(str(path), binary=True)


def output_paths(src, out=None, suffix="_aligned"):
    src = Path(src)
    stl = Path(out) if out else src.with_name(src.stem + suffix + ".stl")
    return stl, stl.with_name(stl.stem + "_matrix.txt")


def save_matrix(path, M, src):
    header = (f"4x4 transform applied to {Path(src).name} by 3D Mesh Tools\n"
              "row-major; apply as  p' = M @ [x, y, z, 1]")
    np.savetxt(path, M, fmt="%.12g", header=header)


def load_matrix(path):
    M = np.loadtxt(path)
    if M.shape != (4, 4):
        raise ValueError(f"{path} is not a 4x4 matrix")
    return M
