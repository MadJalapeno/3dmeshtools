"""
Runs an alignment + deviation job in a separate process (the window stays responsive
and Cancel always works). The distance calculation is split across CPU cores.

    python -m meshtools3d.compare_worker job.npz out.npz

job.npz:  ref_points, ref_faces, test_points, test_faces, mode, M0, pairs_ref,
          pairs_test, refine, keep
          mode = "asis" | "auto" | "refine" | "pairs" | "none" (keep M0, deviation only)
out.npz:  M, rms, frac, how, dev
Progress goes to stdout as "progress 0.42" and "stage <text>" lines.
"""

import os
import sys

import numpy as np

_REF = None


def say(*parts):
    print(*parts, flush=True)


def _load_ref(job_path):
    global _REF
    import pyvista as pv

    with np.load(job_path) as z:
        _REF = pv.PolyData.from_regular_faces(z["ref_points"],
                                              np.asarray(z["ref_faces"], dtype=np.int64))


def _chunk_distance(points):
    from .compare import signed_distance

    return signed_distance(points, _REF)


def parallel_distance(job_path, points, ref):
    """Signed distances, split across processes for big meshes."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .compare import signed_distance

    n = len(points)
    workers = max(1, min(os.cpu_count() or 1, 8))
    if n < 150_000 or workers == 1:
        say("progress 0.5")
        return signed_distance(points, ref)
    chunks = np.array_split(np.arange(n), workers * 3)
    out = np.empty(n)
    with ProcessPoolExecutor(max_workers=workers, initializer=_load_ref,
                             initargs=(job_path,)) as pool:
        futs = {pool.submit(_chunk_distance, points[c]): c for c in chunks}
        for i, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            say(f"progress {i / len(chunks):.3f}")
    return out


def main(argv):
    import pyvista as pv

    from . import compare as C
    from .geometry import apply_to_points

    job, dst = argv[1], argv[2]
    with np.load(job, allow_pickle=False) as z:
        ref = pv.PolyData.from_regular_faces(z["ref_points"],
                                             np.asarray(z["ref_faces"], dtype=np.int64))
        test = pv.PolyData.from_regular_faces(z["test_points"],
                                              np.asarray(z["test_faces"], dtype=np.int64))
        mode = str(z["mode"])
        M0 = z["M0"]
        refine = bool(z["refine"])
        keep = float(z["keep"])
        pairs_ref, pairs_test = z["pairs_ref"], z["pairs_test"]

    def prog(i, n, rms):
        say(f"progress {i / n:.3f}")

    rms, frac, how = float("nan"), float("nan"), "as loaded"
    M = np.array(M0, float)
    if mode == "pairs":
        M = C.kabsch(pairs_test, pairs_ref)
        how = "3 point pairs"
        if refine:
            M, rms, frac, _ = C.best_fit(test, ref, M0=M, keep=keep, progress=prog,
                                         stage=lambda s: say("stage " + s))
            how = "3 point pairs + best fit"
    elif mode == "auto":
        M, rms, frac, how = C.best_fit(test, ref, keep=keep, progress=prog,
                                       stage=lambda s: say("stage " + s))
    elif mode == "refine":
        M, rms, frac, how = C.best_fit(test, ref, M0=M, keep=keep, progress=prog,
                                       stage=lambda s: say("stage " + s))
    elif mode == "asis":
        M, how = np.eye(4), "as loaded"
    else:
        how = "unchanged"

    if np.isnan(rms):  # report fit quality for alignments that didn't run ICP
        say("stage Checking the fit...")
        src, _ = C.surface_sample(test, 20000, seed=1)
        rms, frac = C.fit_quality(apply_to_points(M, src), C.Target(ref), keep)

    say("stage Measuring deviation at every point...")
    say("progress 0")
    pts = apply_to_points(M, np.asarray(test.points))
    dev = parallel_distance(job, pts, ref)
    np.savez(dst, M=M, rms=rms, frac=frac, how=np.array(how), dev=dev)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
