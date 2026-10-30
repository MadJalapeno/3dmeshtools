"""
Undo history that doesn't eat memory.

Each step stores the 4x4 matrix that was in effect plus an id for the base mesh. Pure
transforms share the same base, so they cost nothing. When a step replaces the base
mesh (flatten, reduce, repairs) the old base is written to a temporary file and
dropped from memory; undo loads it back (a fraction of a second even for millions of
triangles). Temporary files are deleted when the history is closed.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np


class History:
    ORIGINAL = 0  # base id of the mesh as loaded

    def __init__(self):
        self._dir = Path(tempfile.mkdtemp(prefix="meshtools3d_undo_"))
        self.entries = []  # (M_total before the step, base id before the step, label)
        self._next_id = 1

    # -- storage ------------------------------------------------------------------------

    def _file(self, base_id):
        return self._dir / f"base_{base_id}.npz"

    def spill(self, base_id, mesh):
        """Write a base mesh to disk (once)."""
        f = self._file(base_id)
        if f.exists():
            return
        arrays = {"points": np.asarray(mesh.points), "faces": np.asarray(mesh.regular_faces)}
        for name in mesh.point_data.keys():
            arrays["pd_" + name] = np.asarray(mesh.point_data[name])
        np.savez(f, **arrays)

    def load(self, base_id):
        import pyvista as pv

        with np.load(self._file(base_id)) as z:
            mesh = pv.PolyData.from_regular_faces(z["points"], z["faces"])
            for key in z.files:
                if key.startswith("pd_"):
                    mesh.point_data[key[3:]] = z[key]
        return mesh

    def has(self, base_id):
        return self._file(base_id).exists()

    # -- steps --------------------------------------------------------------------------

    def push(self, M_before, base_id, label=""):
        """A step that only changed the matrix (same base mesh)."""
        self.entries.append((np.array(M_before, float), base_id, label))

    def push_new_base(self, M_before, old_base_id, old_base_mesh, label=""):
        """A step that replaced the base mesh. Returns the id for the new base."""
        self.spill(old_base_id, old_base_mesh)
        self.entries.append((np.array(M_before, float), old_base_id, label))
        new_id = self._next_id
        self._next_id += 1
        return new_id

    def pop(self):
        return self.entries.pop() if self.entries else None

    def __len__(self):
        return len(self.entries)

    def prune(self, current_id):
        """Delete stored bases nothing can return to any more (keeps the original)."""
        keep = {e[1] for e in self.entries} | {current_id, self.ORIGINAL}
        for f in self._dir.glob("base_*.npz"):
            if int(f.stem.split("_")[1]) not in keep:
                f.unlink(missing_ok=True)

    def clear(self):
        self.entries = []
        self.prune(self.ORIGINAL)

    def disk_mb(self):
        return sum(f.stat().st_size for f in self._dir.glob("*.npz")) / (1024 * 1024)

    def close(self):
        shutil.rmtree(self._dir, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
