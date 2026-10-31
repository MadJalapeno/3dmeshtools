"""
Smoke tests that open the real windows. They need a display, so they only run when
RUN_GUI_TESTS=1 (the GitHub workflow runs them under a virtual display on Linux):

    RUN_GUI_TESTS=1 xvfb-run -a python -m pytest tests -m gui
"""

import os

import numpy as np
import pytest
import pyvista as pv

pytestmark = [pytest.mark.gui,
              pytest.mark.skipif(os.environ.get("RUN_GUI_TESTS") != "1",
                                 reason="set RUN_GUI_TESTS=1 (needs a display)")]


@pytest.fixture(scope="module")
def app():
    from qtpy import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def parts(tmp_path):
    from meshtools3d import files
    box = pv.Box(bounds=(0, 80, 0, 50, 0, 12), level=4).triangulate().clean()
    boss = pv.Cylinder(center=(60, 25, 17), direction=(0, 0, 1), radius=8, height=10,
                       resolution=48).triangulate()
    ref = (box + boss).clean()
    scan = ref.subdivide(2)
    scan.points = scan.points + np.random.default_rng(0).normal(0, 0.02, scan.points.shape)
    R = pv.Transform().rotate_x(25).rotate_z(40).translate((5, 2, -3)).matrix
    files.save_stl(ref, tmp_path / "ref.stl")
    files.save_stl(scan.transform(R, inplace=False), tmp_path / "scan.stl")
    return tmp_path / "ref.stl", tmp_path / "scan.stl"


def test_tools_window_levels_and_saves(app, parts, tmp_path):
    from meshtools3d.gui.window import AlignWindow
    w = AlignWindow(str(parts[1]), str(tmp_path / "out.stl"))
    w.show()
    app.processEvents()
    w.on_ransac()
    w.on_refine()
    n, c = w.plane
    on_face = np.abs((np.asarray(w.mesh.points) - c) @ n) < 0.1
    w.on_apply()
    z = np.asarray(w.mesh.points)[:, 2]
    assert np.abs(z[on_face]).max() < 0.15      # the face it found is now Z=0
    w.on_center("xy")
    w.on_save()
    assert (tmp_path / "out.stl").exists() and not w._dirty()
    w.on_undo()
    assert w._dirty()
    w.saved_M, w.saved_base_id = w.M_total, w.base_id
    w.close()


def test_compare_window_fits_and_reports(app, parts, tmp_path, monkeypatch):
    from qtpy import QtGui, QtWidgets

    import meshtools3d.gui.compare_window as cw
    monkeypatch.setattr(QtGui.QDesktopServices, "openUrl", staticmethod(lambda u: True))
    monkeypatch.setattr(cw, "ask_job", lambda *a, **k: {"title": "T", "job": "J-1",
                                                      "customer": "", "part": "",
                                                      "operator": "", "notes": ""})
    report = tmp_path / "report.html"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(report), "")))
    w = cw.CompareWindow(str(parts[0]), str(parts[1]))
    w.show()
    app.processEvents()
    w.run_job("auto")
    assert w.dev is not None and w.rms < 0.05
    assert len(w._extremes()) == 2
    # mouse-over readout
    W, H = w.p.window_size
    hits = [w.probe(x, y) for x in range(W // 4, 3 * W // 4, W // 8)
            for y in range(H // 4, 3 * H // 4, H // 8)]
    assert any(h is not None for h in hits)
    # histogram band and live colour range
    w.set_band((w.tol, np.inf))
    assert "above" in w.band_label.text()
    w.clear_callouts()                 # Esc clears the band first
    assert w.band is None
    w.clim_auto.setChecked(False)
    w._set_clim(0.5)
    w._apply_colours()
    assert w._limit() == 0.5
    # section view, into the report
    w.sec_action.setChecked(True)
    app.processEvents()
    assert w.sec is not None
    w.sec_cut.setChecked(True)
    w.add_section_to_report()
    w.on_report()
    html = report.read_text(encoding="utf-8")
    assert "J-1" in html and "figure class='section'" in html
    w.close()
