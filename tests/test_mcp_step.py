"""STEP section export and the MCP server (skipped where their optional packages are missing)."""

import importlib.util
import sys

import numpy as np
import pytest
import pyvista as pv

from meshtools3d import section as S
from meshtools3d import step_sections as T

needs_ocp = pytest.mark.skipif(not T.available(), reason="pip install cadquery-ocp")
needs_mcp = pytest.mark.skipif(importlib.util.find_spec("mcp") is None,
                               reason="pip install mcp")


def _ring():
    return pv.Disc(inner=5, outer=10, c_res=180).extrude((0, 0, 10), capping=True) \
        .triangulate().clean()


def _box():
    return pv.Box(bounds=(0, 40, 0, 20, 0, 10), level=5).triangulate().clean()


def test_outline_loops_and_nesting():
    loops = T.outline_loops(_ring(), S.axis_plane("Z", 5))
    assert len(loops) == 2 and all(lp["closed"] for lp in loops)
    assert abs(loops[0]["area"]) > abs(loops[1]["area"])
    assert T.nest(loops) == [(0, [1])]
    assert T.outline_loops(_ring(), S.axis_plane("Z", 50)) == []


def test_open_outline_where_the_scan_has_a_hole():
    box = _box()
    keep = np.ones(box.n_cells, bool)
    centres = box.cell_centers().points
    keep[(centres[:, 0] < 0.01) & (np.abs(centres[:, 2] - 5) < 2)] = False   # hole in one side
    from meshtools3d.repair import submesh
    loops = T.outline_loops(submesh(box, keep), S.axis_plane("Z", 5))
    assert len(loops) == 1 and not loops[0]["closed"]


def test_corners_found_and_snapped():
    lp = T.outline_loops(_box(), S.axis_plane("Z", 5))[0]
    p = T.resample(lp["pts"], 0.1)
    c = T.find_corners(p)
    assert len(c) == 4
    snapped = T.snap_corners(p, c, True, 0.1)[c]
    want = np.array([[0, 0], [40, 0], [40, 20], [0, 20]])
    assert all(np.min(np.linalg.norm(want - q, axis=1)) < 1e-6 for q in snapped)
    ring = T.outline_loops(_ring(), S.axis_plane("Z", 5))[0]
    assert T.find_corners(T.resample(ring["pts"], 0.05)) == []


@needs_ocp
def test_step_faces_with_holes_and_exact_areas(tmp_path):
    out = tmp_path / "sections.step"
    infos = T.export_sections(_ring(), [S.axis_plane("Z", 5), S.axis_plane("X", 0)], out)
    z, x = infos
    assert (z["faces"], z["holes"]) == (1, 1) and (x["faces"], x["holes"]) == (2, 0)
    assert x["area"] == pytest.approx(100, abs=1e-6)            # two 5 x 10 rectangles
    assert z["area"] == pytest.approx(np.pi * 75, rel=3e-3)     # faceted mesh circle
    faces, area = T.read_step_faces(out)
    assert faces == 3 and area == pytest.approx(z["area"] + x["area"], rel=1e-6)
    text = out.read_text(errors="ignore")
    # one part (not an assembly), each section a named surface body
    assert text.count("= PRODUCT(") == 1 and "NEXT_ASSEMBLY_USAGE" not in text
    assert "'Section Z = 5.000'" in text and "'Section X = 0.000" in text and ".MILLI." in text
    box = T.export_sections(_box(), [S.axis_plane("Z", 5)], tmp_path / "box.step",
                            edge="spline")[0]
    assert box["area"] == pytest.approx(800, abs=1e-6)          # sharp corners kept


@needs_ocp
def test_polyline_edges_and_stack(tmp_path):
    planes = T.stack_planes("Z", 1, 9, 5)
    assert [p["offset"] for p in planes] == [1, 3, 5, 7, 9]
    infos = T.export_sections(_ring(), planes, tmp_path / "stack.step", edge="polyline")
    assert all(i["faces"] == 1 and i["holes"] == 1 for i in infos)
    with pytest.raises(RuntimeError):
        T.export_sections(_ring(), [S.axis_plane("Z", 99)], tmp_path / "miss.step")


@needs_mcp
def test_mcp_tools_directly(tmp_path):
    from meshtools3d import files
    from meshtools3d import mcp_server as M
    ref = _box()
    part = ref.copy()
    part.points = np.asarray(part.points) * [1, 1, 1.02]
    files.save_stl(ref, tmp_path / "ref.stl")
    files.save_stl(part, tmp_path / "part.stl")
    assert "Opened 'ref'" in M.open_mesh(str(tmp_path / "ref.stl"))
    assert "Opened 'part'" in M.open_mesh("part.stl")           # relative to the last file
    assert "watertight: yes" in M.check_mesh("part")
    out = M.compare_meshes("ref", "part", align="as_is", tolerance=0.1)
    assert "Largest +: +0.2000" in out
    text, img = M.section("part", axis="X", position=20)
    assert "deviation on this cut" in text and img.data[:4] == b"\x89PNG"
    assert "misses" in M.section("part", axis="X", position=500)
    table = M.section_series("part", "Z", 1, 9, 3)
    assert table.count("\n") == 3
    if T.available():
        res = M.export_sections_step("part", str(tmp_path / "s.step"),
                                     sections=[{"axis": "Z", "position": 5}],
                                     axis="X", start=5, end=35, count=4)
        assert "Wrote" in res and res.count("1 face(s)") == 5
    from conftest import CAN_RENDER
    if CAN_RENDER:            # these draw 3D views with VTK
        assert "Wrote" in M.deviation_report("part", str(tmp_path / "r.html"),
                                             sections=[{"axis": "Y", "position": 10}])
        caption, img = M.view_mesh("part", view="top", width=300, height=200)
        assert img.data[:4] == b"\x89PNG"
    with pytest.raises(Exception, match="no mesh called"):
        M.check_mesh("nope")
    M.close_mesh("part")
    M.close_mesh("ref")


@needs_mcp
def test_mcp_changing_a_mesh_clears_every_comparison_that_uses_it(tmp_path):
    """Moving, undoing, re-opening or closing a mesh must forget all comparisons made with
    it - as the reference of several parts, and as a part that is also a reference -
    so no stale deviation is ever shown against the changed mesh."""
    from meshtools3d import files
    from meshtools3d import mcp_server as M
    for name in ("ref", "a", "b"):
        files.save_stl(_box(), tmp_path / f"{name}.stl")
        M.open_mesh(str(tmp_path / f"{name}.stl"))

    def compare_all():
        M.compare_meshes("ref", "a", align="as_is")
        M.compare_meshes("ref", "b", align="as_is")
        assert set(M.S.compared) == {"a", "b"}

    try:
        compare_all()                                   # two parts against one reference
        out = M.transform_mesh("ref", translate=[1, 0, 0])
        assert M.S.compared == {} and "'a', 'b'" in out
        compare_all()
        out = M.undo("ref")
        assert M.S.compared == {} and "'a', 'b'" in out
        compare_all()
        M.open_mesh(str(tmp_path / "ref.stl"))          # re-opened under the same name
        assert M.S.compared == {}
        compare_all()
        M.close_mesh("ref")
        assert M.S.compared == {}

        M.compare_meshes("b", "a", align="as_is")       # 'a' is a part here...
        M.compare_meshes("a", "b", align="as_is")       # ...and a reference here
        out = M.transform_mesh("a", translate=[0, 1, 0])
        assert M.S.compared == {} and "Its comparison" in out and "'b'" in out
    finally:
        for name in list(M.S.meshes):
            M.close_mesh(name)


@needs_mcp
def test_mcp_over_stdio(tmp_path):
    """The real thing: start the server with the launcher and talk MCP to it."""
    import asyncio
    from pathlib import Path

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from meshtools3d import files
    files.save_stl(_box(), tmp_path / "box.stl")
    launcher = Path(__file__).resolve().parents[1] / "3dmeshtools.py"

    async def go():
        params = StdioServerParameters(command=sys.executable,
                                       args=[str(launcher), "--mcp"], cwd=str(tmp_path))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                res = await s.call_tool("open_mesh", {"path": str(tmp_path / "box.stl")})
                res2 = await s.call_tool("section", {"name": "box", "axis": "Z",
                                                     "position": 5})
                return names, res, res2

    names, res, res2 = asyncio.run(go())
    assert {"open_mesh", "section", "export_sections_step", "compare_meshes"} <= names
    assert "Opened 'box'" in res.content[0].text
    assert [c.type for c in res2.content] == ["text", "image"]
