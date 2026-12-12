"""3D Mesh Sections: cut sets, cylinder cuts, STEP surfaces, command line."""

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from meshtools3d import section_sets as SL
from meshtools3d import step_sections as T

needs_ocp = pytest.mark.skipif(not (T.available() and importlib.util.find_spec("shapely")),
                               reason="pip install cadquery-ocp shapely")
LAUNCHER = Path(__file__).resolve().parents[1] / "3dmeshsections.py"


def _disc():
    """Solid disc: radius 20, thickness 6 (z -3..3). Its flat faces are long thin
    triangles, like a mesh made from CAD."""
    return pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=20, height=6,
                       resolution=360, capping=True).triangulate().clean()


def _plate_with_hole():
    plate = pv.Box(bounds=(-20, 20, -20, 20, -3, 3)).triangulate().subdivide(4).clean()
    hole = pv.Cylinder(center=(15, 0, 0), direction=(1, 0, 0), radius=1.5, height=12,
                       resolution=60).triangulate().clean()
    return plate.boolean_difference(hole).triangulate().clean()


def test_cut_sets():
    box = pv.Box(bounds=(-10, 10, -5, 5, 0, 12))
    par = SL.parallel_cuts(box, "Z", 5)
    # round numbers strictly inside the part (Z = 0 would only graze the bottom face)
    assert [c["offset"] for c in par] == [5, 10]
    assert par[0]["label"] == "Section Z = 5.000"
    assert len(SL.parallel_cuts(box, "Z", 5, start=1, end=11)) == 3
    rad = SL.radial_cuts("Z", 30)
    assert len(rad) == 6 and rad[-1]["angle"] == 150
    for c in rad:          # planes contain the axis
        assert abs(c["normal"] @ np.array([0, 0, 1])) < 1e-12
    assert len(SL.radial_cuts("Z", 45)) == 4 and len(SL.radial_cuts("Z", 50)) == 4
    rings = SL.ring_cuts(box, "Z", 4)
    assert [c["radius"] for c in rings] == [4, 8]             # stops inside the furthest point
    tilted = SL.parallel_cuts(box, [0, 1, 1], 4)
    assert tilted and np.allclose(tilted[0]["normal"], np.array([0, 1, 1]) / math.sqrt(2))
    for bad in (dict(spacing=0), dict(spacing=-1)):
        with pytest.raises(ValueError):
            SL.make_cuts(box, "rings", **bad)
    with pytest.raises(ValueError):
        SL.radial_cuts("Q", 30)


def test_cylinder_outline_on_long_triangles():
    disc = _disc()
    for r in (5, 10, 15):
        cut = SL.ring_cuts(disc, "Z", r, start=r, end=r)[0]
        loops, curves = SL.cylinder_outline(disc, cut)
        assert len(loops) == 2 and all(lp["closed"] and lp["wraps"] for lp in loops)
        for q in curves:          # on the cylinder, at the top and bottom faces
            assert np.allclose(np.hypot(q[:, 0], q[:, 1]), r, atol=1e-6)
            assert np.allclose(np.abs(q[:, 2]), 3, atol=1e-9)


@needs_ocp
def test_ring_faces_exact():
    disc = _disc()
    built = SL.build(disc, SL.ring_cuts(disc, "Z", 5))
    assert [c["radius"] for c, _, _ in built] == [5, 10, 15]
    for cut, shape, info in built:
        assert info["faces"] == 2 and info["failed"] == 0      # two half-turns
        assert info["area"] == pytest.approx(2 * math.pi * cut["radius"] * 6, rel=1e-6)


@needs_ocp
def test_ring_through_a_hole_and_radial_planes():
    part = _plate_with_hole()
    cut = SL.ring_cuts(part, "Z", 15, start=15, end=15)[0]
    shape, info = SL.cylinder_shape(part, cut)
    full = 2 * math.pi * 15 * 6
    assert info["holes"] == 1
    assert full - info["area"] == pytest.approx(math.pi * 1.5 ** 2, rel=0.02)
    areas = [i["area"] for _, _, i in SL.build(part, SL.radial_cuts("Z", 45))]
    assert areas == pytest.approx([240 - 33, 40 * math.sqrt(2) * 6, 240,
                                   40 * math.sqrt(2) * 6], rel=1e-6)


@needs_ocp
def test_write_and_read_back(tmp_path):
    disc = _disc()
    cuts = SL.ring_cuts(disc, "Z", 10) + SL.parallel_cuts(disc, "Z", 2)
    built = SL.build(disc, cuts)
    out = tmp_path / "mixed.step"
    SL.write(out, built)
    faces, area = T.read_step_faces(out)
    assert faces == sum(i["faces"] for _, _, i in built)
    assert area == pytest.approx(sum(i["area"] for _, _, i in built), rel=1e-6)
    text = out.read_text(errors="ignore")
    assert "CYLINDRICAL_SURFACE" in text
    # one part, not an assembly; each ring is one named body (its two half-turns joined)
    assert text.count("= PRODUCT(") == 1 and "NEXT_ASSEMBLY_USAGE" not in text
    assert "SHELL_BASED_SURFACE_MODEL('Ring r = 10.000 about Z'" in text
    assert "'Section Z = 2.000'" in text
    m = SL.shape_mesh(built[0][1])
    assert m is not None and m.n_cells > 0


@needs_ocp
def test_command_line(tmp_path):
    from meshtools3d.files import save_stl
    save_stl(_disc(), tmp_path / "disc.stl")
    out = tmp_path / "r.step"
    res = subprocess.run([sys.executable, str(LAUNCHER), str(tmp_path / "disc.stl"),
                          "--mode", "rings", "--spacing", "8", "--step", str(out)],
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stdout + res.stderr
    assert out.exists() and "Ring r = 16.000 about Z: 2 face(s)" in res.stdout
    res = subprocess.run([sys.executable, str(LAUNCHER), str(tmp_path / "disc.stl"),
                          "--mode", "radial", "--angle", "60", "--list"],
                         capture_output=True, text=True, timeout=300)
    assert "3 radial plane(s)" in res.stdout


@needs_ocp
@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="pip install mcp")
def test_mcp_section_set_tools(tmp_path):
    from meshtools3d import mcp_server as M
    from meshtools3d.files import save_stl
    save_stl(_disc(), tmp_path / "disc.stl")
    from conftest import CAN_RENDER
    M.open_mesh(str(tmp_path / "disc.stl"), name="disc")
    if CAN_RENDER:            # the preview picture is drawn with VTK
        text, img = M.section_set_preview("disc", mode="rings", axis="Z", spacing=5)
        assert "3 ring(s)" in text and img.data[:4] == b"\x89PNG"
    else:
        text = M.section_set_preview("disc", mode="rings", axis="Z", spacing=5, picture=False)
        assert "3 ring(s)" in text
    text = M.section_set_preview("disc", mode="radial", axis="X", centre="middle",
                                 angle_step=90, picture=False)
    assert "2 radial plane(s)" in text
    res = M.export_section_set_step("disc", str(tmp_path / "rings"), mode="rings", spacing=5)
    assert (tmp_path / "rings.step").exists() and res.count("2 face(s)") == 3
    with pytest.raises(Exception, match="spacing must be more than 0"):
        M.section_set_preview("disc", mode="rings", spacing=0)
    M.close_mesh("disc")
