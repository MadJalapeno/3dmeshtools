"""
Runs a file-size reduction in a separate process, so the window can never lock up
and Cancel always works (the window simply stops this process).

    python -m meshtools3d.reduce_worker in.npz out.npz TARGET METHOD KEEP_EDGES

METHOD is "vtk" (fast) or "meshlab" (keeps the mesh intact; needs pymeshlab).
Progress goes to stdout as lines "progress 0.42" and "stage <text>".
The result (points, faces, deviation stats and any damage found) goes to out.npz.
"""

import sys

import numpy as np


def say(*parts):
    print(*parts, flush=True)


def reduce_arrays(points, faces, target):
    """MeshLab's topology-preserving reduction on plain arrays."""
    import pymeshlab as ml

    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(np.asarray(points, np.float64), np.asarray(faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=int(target),
        preservetopology=True,   # never tear holes or join pieces
        preserveboundary=True,   # keep existing hole outlines / open edges in place
        preservenormal=True,     # no flipped triangles
        optimalplacement=True,
        planarquadric=True,      # better behaved on flat areas
        qualitythr=0.3)
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()


def main(argv):
    import pyvista as pv

    from .reduce import damage_report, decimator_output, make_decimator, surface_deviation

    src, dst, target, method, keep = argv[1], argv[2], int(argv[3]), argv[4], argv[5] == "1"
    with np.load(src) as z:
        points, faces = z["points"], np.asarray(z["faces"], dtype=np.int64)
    mesh = pv.PolyData.from_regular_faces(points, faces)

    if method == "meshlab":
        say("stage Reducing (keeping the mesh intact)...")
        v, f = reduce_arrays(points, faces, target)
        out = pv.PolyData.from_regular_faces(v, np.asarray(f, dtype=np.int64))
    else:
        say("stage Reducing...")
        alg = make_decimator(mesh, target, keep)
        last = [-1.0]

        def progress(obj, _event):
            p = obj.GetProgress()
            if p - last[0] >= 0.01:
                last[0] = p
                say(f"progress {p:.3f}")
        alg.AddObserver("ProgressEvent", progress)
        alg.Update()
        out = decimator_output(alg)

    say("stage Checking the result...")
    say("progress 1.0")
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(30000, len(points)), replace=False)]
    dev = surface_deviation(sample, out)
    damage = damage_report(mesh, out) if method == "vtk" else ""
    np.savez(dst, points=np.asarray(out.points), faces=np.asarray(out.regular_faces),
             dev=np.array(dev), damage=np.array(damage))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
