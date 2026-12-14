"""
Tests for the non-GUI parts of 3D Mesh Tools.  Run from the 3dmeshtools folder:
    python -m pip install pytest
    python -m pytest tests
"""

import numpy as np
import pytest
import pyvista as pv

from meshtools3d import cli, deviation, files, geometry as g, measure, repair
from meshtools3d.flatten import flatten_to_plane
from meshtools3d.history import History
from meshtools3d.reduce import reduce_mesh, stl_mb, triangles_for_mb


# ---------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------

def tag(mesh):
    mesh.clear_data()
    mesh.point_data["orig_id"] = np.arange(mesh.n_points, dtype=np.int32)
    return mesh


@pytest.fixture
def tilted_box():
    """60 x 40 x 10 box, noisy, tilted and moved - like a scan."""
    m = pv.Box(bounds=(0, 60, 0, 40, 0, 10), level=20).triangulate().clean()
    m.points += np.random.default_rng(1).normal(0, 0.02, m.points.shape)
    R = pv.Transform().rotate_x(17).rotate_y(-8).rotate_z(33).translate((5, -12, 40)).matrix
    return tag(m.transform(R, inplace=False)), R


@pytest.fixture
def holey_sphere():
    """Sphere (r=10) with three holes of different sizes plus two small loose pieces."""
    s = pv.Sphere(radius=10, theta_resolution=80, phi_resolution=80).triangulate()
    c = s.cell_centers().points
    keep = np.ones(s.n_cells, bool)
    for cen, r in [((10, 0, 0), 0.8), ((0, 10, 0), 1.6), ((0, 0, 10), 3.0)]:
        keep &= np.linalg.norm(c - np.array(cen), axis=1) > r
    s = repair.submesh(s, keep)
    debris = pv.Sphere(radius=0.5, center=(20, 0, 0), theta_resolution=8, phi_resolution=8)
    return tag(s + debris.triangulate())


# ---------------------------------------------------------------------------------------
# geometry & measure
# ---------------------------------------------------------------------------------------

def test_ransac_and_level_puts_face_on_z0(tilted_box):
    m, _ = tilted_box
    n, c, mask = g.ransac_plane(m.points, 0.2, seed=0)
    assert mask.sum() > 0.15 * m.n_points
    n = g.orient_normal(n, c, m, 0.2)
    out = m.transform(g.leveling_transform(n, c), inplace=False)
    assert abs(out.bounds[4]) < 0.15            # sits on Z=0, on one of the box faces
    assert min(abs(out.bounds[5] - h) for h in (10, 40, 60)) < 0.3


def test_yaw_and_scale():
    M, ang = g.yaw_transform([1, 1, 0], "X", (0, 0))
    assert ang == pytest.approx(-45)
    assert np.allclose(g.apply_to_points(M, [[1, 1, 0]])[0], [np.sqrt(2), 0, 0])
    S = g.scale_transform(2, (1, 1, 0))
    assert np.allclose(g.apply_to_points(S, [[1, 1, 0], [2, 1, 0]]), [[1, 1, 0], [3, 1, 0]])


def test_circle_and_angle():
    pts = [(5 + 3 * np.cos(a), -2 + 3 * np.sin(a), 7) for a in (0.1, 1.9, 4.0)]
    cen, r, n = measure.circle_from_points(*pts)
    assert np.allclose(cen, (5, -2, 7)) and r == pytest.approx(3)
    assert abs(n[2]) == pytest.approx(1)
    assert measure.angle_at((1, 0, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(90)
    with pytest.raises(ValueError):
        measure.circle_from_points((0, 0, 0), (1, 0, 0), (2, 0, 0))


# ---------------------------------------------------------------------------------------
# flatten / reduce
# ---------------------------------------------------------------------------------------

def test_flatten_makes_face_exactly_flat_and_leaves_rest(tilted_box):
    m, _ = tilted_box
    n, c, _ = g.ransac_plane(m.points, 0.2, seed=0)
    near = np.abs((m.points - c) @ n) <= 0.2
    n, c, rms = g.fit_plane_lsq(m.points[near])
    assert rms > 0.005
    new, snapped, _ = flatten_to_plane(m, n, c, depth=0.1)
    d_new = (new - c) @ n
    assert snapped > 0
    assert np.abs(d_new[near & (np.abs((m.points - c) @ n) <= 0.1)]).max() < 1e-9
    far = np.abs((m.points - c) @ n) > 0.3
    assert np.allclose(new[far], m.points[far])


def test_reduce_hits_size():
    assert stl_mb(triangles_for_mb(9.0)) <= 9.0
    m = pv.Sphere(theta_resolution=200, phi_resolution=200).triangulate()
    r = reduce_mesh(m, 5000)
    assert abs(r.n_cells - 5000) <= 2
    assert "orig_id" not in r.point_data


# ---------------------------------------------------------------------------------------
# repair
# ---------------------------------------------------------------------------------------

def test_report_finds_holes_and_pieces(holey_sphere):
    r = repair.mesh_report(holey_sphere)
    assert len(r["holes"]) == 3 and len(r["pieces"]) == 2
    assert not r["watertight"] and r["nonmanifold_edges"] == 0 and r["flipped_edges"] == 0


def test_remove_small_pieces(holey_sphere):
    m, n_pieces, n_tris = repair.remove_small_pieces(holey_sphere, 0.05)
    assert n_pieces == 1 and n_tris > 0
    assert len(repair.mesh_report(m)["pieces"]) == 1
    assert "orig_id" in m.point_data


def test_fill_holes_by_size_and_watertight(holey_sphere):
    m, _, _ = repair.remove_small_pieces(holey_sphere, 0.05)
    sizes = sorted(h["size"] for h in repair.boundary_loops(m))
    part, filled, left = repair.fill_holes(m, (sizes[0] + sizes[1]) / 2)
    assert (filled, left) == (1, 2)
    full, filled, left = repair.fill_holes(m, sizes[-1] * 1.01)
    r = repair.mesh_report(full)
    assert (filled, left) == (3, 0)
    assert r["watertight"] and r["flipped_edges"] == 0 and not r["inside_out"]
    assert r["volume"] == pytest.approx(4 / 3 * np.pi * 1000, rel=0.02)


def test_fill_never_makes_nonmanifold_edges():
    # A square hole whose diagonal already exists elsewhere (as found in real scans):
    # a naive "split along the diagonal" fill would make that edge non-manifold.
    s = tag(pv.Sphere(theta_resolution=30, phi_resolution=30).triangulate())
    F = repair.faces_of(s)
    gone = [0, 1]  # two triangles sharing an edge -> a 4-sided hole
    shared = set(F[0]) & set(F[1])
    assert len(shared) == 2
    m = repair.submesh(s, np.setdiff1d(np.arange(s.n_cells), gone))
    out, filled, left = repair.fill_holes(m, 10)
    r = repair.mesh_report(out)
    assert filled == 1 and r["nonmanifold_edges"] == 0 and r["watertight"]


# ---------------------------------------------------------------------------------------
# deviation
# ---------------------------------------------------------------------------------------

def test_deviation_exact_with_ids(tilted_box):
    m, _ = tilted_box
    moved = m.copy()
    moved.points[:10] += 0.5 * np.asarray(m.compute_normals()["Normals"])[:10]
    d = deviation.vertex_deviation(m, moved)
    assert np.allclose(d[:10], 0.5, atol=1e-6) and np.allclose(d[10:], 0)


def test_deviation_after_reduction():
    m = tag(pv.Sphere(radius=10, theta_resolution=120, phi_resolution=120).triangulate())
    r = reduce_mesh(m, 3000)
    s = deviation.summary(deviation.vertex_deviation(m, r))
    assert s["max"] < 0.2


# ---------------------------------------------------------------------------------------
# history & files & CLI
# ---------------------------------------------------------------------------------------

def test_history_spills_and_restores(holey_sphere):
    h = History()
    try:
        h.push(np.eye(4), 0, "move")
        new_id = h.push_new_base(np.eye(4) * 2, 0, holey_sphere, "flatten")
        assert new_id == 1 and h.has(0) and len(h) == 2
        M, bid, label = h.pop()
        assert bid == 0 and label == "flatten" and M[0, 0] == 2
        back = h.load(0)
        assert np.array_equal(back.regular_faces, holey_sphere.regular_faces)
        assert np.array_equal(back.point_data["orig_id"], holey_sphere.point_data["orig_id"])
        h.prune(0)
        assert h.has(0)
    finally:
        h.close()


def test_files_roundtrip(tmp_path, tilted_box):
    m, R = tilted_box
    p = tmp_path / "part.stl"
    files.save_stl(m, p)
    back = files.read_mesh(p)
    assert back.n_cells == m.n_cells and "orig_id" in back.point_data
    files.save_matrix(tmp_path / "m.txt", R, p)
    assert np.allclose(files.load_matrix(tmp_path / "m.txt"), R)


def test_cli_pipeline(tmp_path, holey_sphere):
    src = tmp_path / "scan.stl"
    files.save_stl(holey_sphere, src)
    out = tmp_path / "out.stl"
    assert cli.main([str(src), "--remove-pieces", "--fill-holes", "10", "--target-mb", "0.2",
                     "--center", "xyz", "-o", str(out)]) == 0
    res = files.read_mesh(out)
    r = repair.mesh_report(res)
    assert r["watertight"] and len(r["pieces"]) == 1
    assert stl_mb(res.n_cells) <= 0.2
    assert np.allclose(res.center, 0, atol=0.05)


# ---------------------------------------------------------------------------------------
# reduction quality
# ---------------------------------------------------------------------------------------

def test_damage_report_flags_new_holes(holey_sphere):
    from meshtools3d.reduce import damage_report

    m, _, _ = repair.remove_small_pieces(holey_sphere, 0.05)
    closed, _, _ = repair.fill_holes(m, 100)
    assert damage_report(closed, closed) == ""
    assert "3 hole" in damage_report(closed, m)


@pytest.mark.skipif(not __import__("meshtools3d.reduce", fromlist=["x"]).meshlab_available(),
                    reason="pymeshlab not installed")
def test_meshlab_reduction_keeps_mesh_intact(holey_sphere):
    from meshtools3d.reduce import reduce_mesh_meshlab

    m, _, _ = repair.remove_small_pieces(holey_sphere, 0.05)
    closed, _, _ = repair.fill_holes(m, 100)
    r = reduce_mesh_meshlab(closed, 2000)
    rep = repair.mesh_report(r)
    assert abs(r.n_cells - 2000) <= 2
    assert rep["watertight"] and rep["flipped_edges"] == 0 and len(rep["pieces"]) == 1


@pytest.mark.parametrize("method", ["vtk", "meshlab"])
def test_reduce_worker_process(tmp_path, holey_sphere, method):
    import subprocess

    from meshtools3d.reduce import meshlab_available, reduce_command, worker_env
    if method == "meshlab" and not meshlab_available():
        pytest.skip("pymeshlab not installed")
    src, dst = tmp_path / "in.npz", tmp_path / "out.npz"
    np.savez(src, points=holey_sphere.points, faces=holey_sphere.regular_faces)
    run = subprocess.run(reduce_command(src, dst, 1500, method), env=worker_env(), check=True,
                         capture_output=True, cwd=tmp_path)
    assert b"stage Checking" in run.stdout
    if method == "vtk":
        assert b"progress" in run.stdout
    with np.load(dst) as z:
        assert abs(len(z["faces"]) - 1500) <= 2
        assert len(z["dev"]) == 3


# ---------------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------------

def _reference():
    """A CAD-like part: a plate with a boss (big flat faces, few triangles)."""
    box = pv.Box(bounds=(0, 80, 0, 50, 0, 12), level=4).triangulate().clean()
    boss = pv.Cylinder(center=(60, 25, 17), direction=(0, 0, 1), radius=8, height=10,
                       resolution=48).triangulate()
    return tag((box + boss).clean())


def test_kabsch_recovers_transform():
    from meshtools3d.compare import kabsch
    R = pv.Transform().rotate_x(33).rotate_z(-71).translate((5, 6, 7)).matrix
    A = np.random.default_rng(0).random((5, 3)) * 40
    assert np.allclose(kabsch(A, g.apply_to_points(R, A)), R, atol=1e-9)


def test_best_fit_finds_pose_and_measures_dent():
    from meshtools3d import compare as C
    ref = _reference()
    test = ref.subdivide(2)
    test.points = test.points + np.random.default_rng(0).normal(0, 0.02, test.points.shape)
    dent = (np.linalg.norm(test.points[:, :2] - [15, 15], axis=1) < 6) & \
        (test.points[:, 2] > 11.9)
    test.points[dent, 2] -= 0.3
    R = pv.Transform().rotate_x(70).rotate_y(-40).rotate_z(130).translate((200, -50, 30)).matrix
    M, rms, frac, how = C.best_fit(test.transform(R, inplace=False), ref)
    E = M @ R
    assert np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))) < 0.1
    assert np.linalg.norm(E[:3, 3]) < 0.05 and rms < 0.05
    dev = C.signed_distance(g.apply_to_points(E, test.points), ref)
    assert dev[dent].mean() == pytest.approx(-0.3, abs=0.03)


def test_statistics_weighted_by_area():
    from meshtools3d.compare import statistics
    dev = np.array([0.0, 0.0, 1.0])
    s_pts = statistics(dev, 0.1)
    s_area = statistics(dev, 0.1, weights=np.array([1.0, 1.0, 8.0]))
    assert s_pts["above"] == pytest.approx(100 / 3)
    assert s_area["above"] == pytest.approx(80) and s_area["within"] == pytest.approx(20)


def test_compare_worker_process(tmp_path):
    import subprocess
    import sys

    from meshtools3d.reduce import worker_env
    ref = _reference()
    R = pv.Transform().rotate_z(20).translate((3, -2, 1)).matrix
    test = ref.subdivide(1).transform(R, inplace=False)
    job, out = tmp_path / "job.npz", tmp_path / "out.npz"
    np.savez(job, ref_points=ref.points, ref_faces=ref.regular_faces, test_points=test.points,
             test_faces=test.regular_faces, mode=np.array("auto"), M0=np.eye(4),
             pairs_ref=np.zeros((3, 3)), pairs_test=np.zeros((3, 3)), refine=True, keep=0.9)
    run = subprocess.run([sys.executable, "-m", "meshtools3d.compare_worker", str(job),
                          str(out)], env=worker_env(), capture_output=True, cwd=tmp_path)
    assert run.returncode == 0, run.stderr.decode()[-500:]
    with np.load(out) as z:
        assert np.allclose(z["M"] @ R, np.eye(4), atol=1e-3)
        assert np.abs(z["dev"]).max() < 0.01


def test_report_html_builds():
    from meshtools3d.compare import statistics
    from meshtools3d.report import build_html, histogram_png
    dev = np.random.default_rng(0).normal(0, 0.05, 2000)
    html = build_html({"ref": "a.stl", "test": "b.stl", "alignment": "best fit", "rms": 0.01},
                      statistics(dev, 0.1), {"iso": b"x"}, histogram_png(dev, 0.1, 0.3),
                      callouts=[((1, 2, 3), 0.05)])
    assert "Within tolerance" in html and "data:image/png;base64" in html and "a.stl" in html


def test_extreme_points():
    from meshtools3d.compare import extreme_points
    pts = np.arange(12, dtype=float).reshape(4, 3)
    ext = extreme_points(pts, np.array([0.1, -0.3, 0.5, 0.0]))
    assert [(lbl[:9], d) for lbl, _, d in ext] == [("Largest +", 0.5), ("Largest −", -0.3)]
    assert np.allclose(ext[0][1], pts[2])
    assert extreme_points(pts, np.zeros(4)) == []


def test_report_branding_job_and_footer_link():
    from meshtools3d import APP_URL
    from meshtools3d.compare import statistics
    from meshtools3d.report import build_html
    dev = np.random.default_rng(1).normal(0, 0.05, 500)
    html = build_html({"ref": "r.stl", "test": "t.stl", "alignment": "best fit", "rms": 0.01,
                       "title": "FAI <bracket>"}, statistics(dev, 0.1), {}, b"png",
                      branding={"company": "Acme & Co", "contact": "line 1\nline 2",
                                "logo": b"\x89PNG", "logo_mime": "image/png"},
                      job={"job": "J-1", "customer": "Cust", "part": "", "operator": "MC",
                           "notes": "two\nlines"},
                      extremes=[("Largest +", (1, 2, 3), 0.2)])
    assert "FAI &lt;bracket&gt;" in html and "Acme &amp; Co" in html  # escaped
    assert "line 1<br>line 2" in html and "data:image/png;base64," in html
    assert "J-1" in html and "Inspected by" in html and "Part</th>" not in html
    assert "Largest deviations" in html and "+0.2000" in html
    assert f'<a href="{APP_URL}/?utm_source=3dmeshcompare&utm_medium=report">' in html


def test_fill_holes_touching_at_a_point():
    # Two holes that share one vertex (a "figure 8") must be filled as two holes,
    # otherwise the fill leaves a non-manifold edge and the mesh isn't watertight.
    s = pv.Sphere(theta_resolution=40, phi_resolution=40).triangulate().clean()
    F = repair.faces_of(s)
    t0 = 500
    t1 = [t for t in np.flatnonzero((F == F[t0, 0]).any(1))
          if len(set(F[t]) & set(F[t0])) == 1][0]
    drop = np.zeros(len(F), bool)
    drop[[t0, t1]] = True
    m = tag(repair.submesh(s, ~drop))
    assert len(repair.mesh_report(m)["holes"]) == 2
    out, filled, left = repair.fill_holes(m, 10)
    r = repair.mesh_report(out)
    assert (filled, left) == (2, 0) and r["watertight"] and r["nonmanifold_edges"] == 0


def test_upper_case_extensions_in_file_filter():
    assert "*.STL" in files.MESH_FILTER and "*.stl" in files.MESH_FILTER


def _damaged_sphere():
    """A closed sphere with one hole, two flipped triangles and a non-manifold fin."""
    s = pv.Sphere(theta_resolution=30, phi_resolution=30).triangulate().clean()
    F = repair.faces_of(s).copy()
    P = np.asarray(s.points).copy()
    F = np.delete(F, [100, 101], axis=0)              # a hole
    F[400] = F[400][::-1]                             # flipped triangles
    F[401] = F[401][::-1]
    a, b = F[600, 0], F[600, 1]                       # a fin on an existing edge
    P = np.vstack([P, P[a] + [0, 0, 0.3]])
    F = np.vstack([F, [a, b, len(P) - 1]])
    return pv.PolyData.from_regular_faces(P, F)


def test_fix_damage_then_fill_makes_it_watertight():
    m = _damaged_sphere()
    r = repair.mesh_report(m)
    assert r["nonmanifold_edges"] and r["flipped_edges"] and repair.needs_fixing(r)
    fixed, removed, flipped = repair.fix_damage(m)
    r = repair.mesh_report(fixed)
    assert removed > 0 and flipped == 2
    assert r["nonmanifold_edges"] == 0 and r["flipped_edges"] == 0
    out, filled, left = repair.fill_holes(fixed, 10)
    r = repair.mesh_report(out)
    assert left == 0 and r["watertight"] and r["flipped_edges"] == 0 and not r["inside_out"]


def test_orient_faces_keeps_majority():
    T = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])   # middle one disagrees
    out, n = repair.orient_faces(T, 5)
    assert n == 1 and (out[0] == T[0]).all() and (out[2] == T[2]).all()


def test_mesh_tools_repairs_work_without_scipy():
    """3D Mesh Tools must run without scipy (only 3D Mesh Compare needs it)."""
    import subprocess
    import sys
    code = (
        "import builtins; real = builtins.__import__\n"
        "def block(n, *a, **k):\n"
        "    if n.startswith('scipy'): raise ModuleNotFoundError(n)\n"
        "    return real(n, *a, **k)\n"
        "builtins.__import__ = block\n"
        "import pyvista as pv; from meshtools3d import repair\n"
        "s = pv.Sphere().triangulate().clean()\n"
        "F = repair.faces_of(s).copy(); F[5] = F[5][::-1]; F = F[1:]\n"
        "m = pv.PolyData.from_regular_faces(s.points, F)\n"
        "m, _, _ = repair.fix_damage(m); m, _, _ = repair.fill_holes(m, 10)\n"
        "assert repair.mesh_report(m)['watertight']\n")
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------------------
# Compare: sections and probing
# ---------------------------------------------------------------------------------------

def _boxes():
    from meshtools3d import compare as C
    ref = pv.Box(bounds=(0, 40, 0, 20, 0, 10), level=6).triangulate().clean()
    part = ref.copy()
    part.points = np.asarray(part.points) * [1, 1, 1.02]   # 0.2 too tall at the top
    dev = C.signed_distance(part.points, ref)
    return ref, part, dev


def test_section_outlines_and_needles():
    from meshtools3d import section as S
    ref, part, dev = _boxes()
    sec = S.compute(ref, part, dev, S.axis_plane("X", 20))
    assert len(sec["ref_seg"]) and len(sec["part_seg"]) and len(sec["needle_dev"]) > 10
    assert sec["max"][1] == pytest.approx(0.2, abs=1e-6)
    top = sec["needle_dir"][sec["needle_dev"] > 0.1]
    assert len(top) and np.allclose(top, [0, 1], atol=1e-6)  # needles point up (out) at the top
    assert sec["plane"]["axis"] == "X" and S.axis_names(sec["plane"]) == ("Y", "Z")
    assert S.compute(ref, part, dev, S.axis_plane("X", 99)) is None   # misses the part
    assert S.png(sec, 0.1, 0.3)[:4] == b"\x89PNG"
    assert 1 <= S.nice_magnification(sec, 0.05) <= 100


def test_section_planes():
    from meshtools3d import section as S
    p = S.plane_from_3_points([0, 0, 5], [10, 0, 5], [0, 10, 5])
    assert np.allclose(np.abs(p["normal"]), [0, 0, 1])
    q = S.moved(p, 2.0)
    assert np.isclose(q["origin"] @ p["normal"], p["base"] @ p["normal"] + 2.0)
    lo, hi = S.offset_range(S.axis_plane("Z", 0), pv.Box(bounds=(0, 1, 0, 1, -2, 3)))
    assert (lo, hi) == pytest.approx((-2, 3))
    assert S.parse_cli("z=1.5")["axis"] == "Z"
    with pytest.raises(ValueError):
        S.plane_from_3_points([0, 0, 0], [1, 1, 1], [2, 2, 2])
    with pytest.raises(ValueError):
        S.parse_cli("Q")


def test_deviation_between_vertices():
    from meshtools3d import compare as C
    m = pv.PolyData.from_regular_faces(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]),
                                       np.array([[0, 1, 2]]))
    p, d = C.deviation_at(m, np.array([0.0, 1.0, 2.0]), [0.25, 0.25, 0.3])
    assert np.allclose(p, [0.25, 0.25, 0]) and d == pytest.approx(0.75)


@pytest.mark.render
def test_report_with_sections(tmp_path):
    from meshtools3d import report, section as S
    ref, part, dev = _boxes()
    out = tmp_path / "r.html"
    report.write_report(out, {"ref": "a", "test": "b", "alignment": "x", "rms": 0.0}, part,
                        dev, 0.1, ref=ref, section_planes=[S.axis_plane("X", 20),
                                                           S.axis_plane("Y", 10)])
    html = out.read_text(encoding="utf-8")
    assert html.count("figure class='section'") == 2 and "Section X = 20.000" in html
    assert 'href="https://3dmeshtools.com/?utm_source=3dmeshcompare&utm_medium=report"' in html


# ---------------------------------------------------------------------------------------
# 3D mouse
# ---------------------------------------------------------------------------------------

def _le(v):
    v &= 0xFFFF
    return [v & 0xFF, v >> 8]


def test_spacemouse_reports():
    from meshtools3d import spacemouse as SM
    st = SM.State()
    assert st.feed([1] + _le(100) + _le(-200) + _le(300)) == []
    assert np.allclose(st.t, [100, -200, 300])
    st.feed([2] + _le(-5) + _le(6) + _le(-7))
    assert np.allclose(st.r, [-5, 6, -7])
    # newer devices: all six axes in report 1
    st.feed([1] + _le(1) + _le(2) + _le(3) + _le(4) + _le(5) + _le(6))
    assert np.allclose(st.r, [4, 5, 6])
    # buttons: Fit is bit 1, Iso bit 10; only new presses are reported
    assert st.feed([3, 0b10, 0b100, 0, 0]) == ["Fit", "Iso"]
    assert st.feed([3, 0b10, 0b100, 0, 0]) == []
    assert st.feed([3, 0, 0, 0, 0b1000000]) == ["-"]
    two = SM.State(two_button=True)
    assert two.feed([3, 0b11]) == ["Left", "Right"]


def _front_camera():
    from vtkmodules.vtkRenderingCore import vtkCamera
    cam = vtkCamera()
    cam.SetPosition(0, -10, 0)       # looking along +Y, Z up: screen right = +X
    cam.SetFocalPoint(0, 0, 0)
    cam.SetViewUp(0, 0, 1)
    return cam


def _step(t=(0, 0, 0), r=(0, 0, 0), **cfg):
    from meshtools3d import spacemouse as SM
    cam = _front_camera()
    m = SM.screen_motion(np.array(t, float), np.array(r, float), dict(SM.DEFAULTS, **cfg))
    moved = SM.move_camera(cam, m, 0.1)
    return cam, moved


def test_spacemouse_directions_follow_the_cap():
    # push right: model moves right, so the camera moves left
    cam, moved = _step(t=(300, 0, 0))
    assert moved and cam.GetPosition()[0] < 0 and cam.GetFocalPoint()[0] < 0
    # lift the cap (raw z is down): model moves up, camera down
    cam, _ = _step(t=(0, 0, -300))
    assert cam.GetPosition()[2] < 0
    # pull towards you (raw +y): model comes closer
    cam, _ = _step(t=(0, 300, 0))
    assert cam.GetDistance() < 10
    # tilt the top of the cap away: the model's top tips away, so you see more of its
    # underside - the camera drops
    cam, _ = _step(r=(-300, 0, 0))
    assert cam.GetPosition()[2] < -0.1
    # twist clockwise seen from above: model's front swings left, camera goes right
    cam, _ = _step(r=(0, 0, 300))
    assert cam.GetPosition()[0] > 0.1
    # tilt the cap to the right: model rolls clockwise on screen, camera up tips left
    cam, _ = _step(r=(0, -300, 0))
    assert cam.GetViewUp()[0] < -0.01
    # reversing an axis reverses it; dead zone and switches stop motion
    cam, _ = _step(t=(300, 0, 0), invert_pan_x=True)
    assert cam.GetPosition()[0] > 0
    assert not _step(t=(10, 0, 0))[1]
    assert not _step(r=(300, 300, 300), rotate=False)[1]


def test_spacemouse_dominant_axis():
    from meshtools3d import spacemouse as SM
    m = SM.screen_motion(np.array([300.0, 100, 50]), np.array([20.0, 0, 0]),
                         dict(SM.DEFAULTS, dominant=True))
    assert m["pan_x"] > 0 and sum(abs(v) > 0 for v in m.values()) == 1


def test_dependency_check_offers_install(monkeypatch, capsys):
    from meshtools3d import deps
    assert deps.missing(["numpy", "no_such_module_xyz"]) == ["no_such_module_xyz"]
    assert deps.pip_names(["OCP", "hid", "shapely"]) == ["cadquery-ocp", "hidapi", "shapely"]
    # declining prints the command to run
    assert not deps.ensure(["no_such_module_xyz"], "Test", ask=lambda q: "n")
    assert "pip install no_such_module_xyz" in capsys.readouterr().out
    # accepting installs (stubbed here) and carries on
    calls = []
    monkeypatch.setattr(deps, "install", lambda mods, quiet=False: calls.append(mods) or True)
    assert deps.ensure(["no_such_module_xyz"], "Test", ask=lambda q: "")   # Enter = yes
    assert calls == [["no_such_module_xyz"]]
    assert deps.ensure(["numpy"], "Test", ask=lambda q: 1 / 0)             # nothing to ask


def test_worker_command_normal_and_packaged(monkeypatch):
    """Helper processes run as 'python -m' normally, and as the program itself with the
    hidden --worker option in a packaged build (where sys.executable is the app)."""
    import sys

    from meshtools3d import deps
    from meshtools3d.reduce import reduce_command

    assert deps.worker_command("compare", "a.npz", 3) == [
        sys.executable, "-m", "meshtools3d.compare_worker", "a.npz", "3"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert reduce_command("in.npz", "out.npz", 1000, "vtk", True) == [
        sys.executable, "--worker", "reduce", "in.npz", "out.npz", "1000", "vtk", "1"]
    assert deps.ensure(["no_such_module_xyz"], "Test") is True     # nothing to install
    assert deps.install(["no_such_module_xyz"]) is False
    assert deps.run_worker(["nope"]) == 2
    with pytest.raises(ValueError):
        deps.worker_command("nope")
