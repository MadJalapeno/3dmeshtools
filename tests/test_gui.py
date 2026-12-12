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


class _FakeMouse:
    """Stands in for a real 3D mouse: holds a deflection and queues button presses."""

    def __init__(self, two_button=False):
        from meshtools3d import spacemouse as SM
        self.name = "Test mouse"
        self.state = SM.State(two_button)
        self.queue = []

    def read(self):
        out, self.queue = self.queue, []
        return out

    def close(self):
        pass


@pytest.mark.parametrize("which", ["tools", "compare"])
def test_3d_mouse_moves_the_view(app, parts, which, monkeypatch):
    from meshtools3d.gui.compare_window import CompareWindow
    from meshtools3d.gui.window import AlignWindow
    ref, scan = parts
    w = AlignWindow(str(scan), None) if which == "tools" else CompareWindow(str(ref), str(scan))
    w.show()
    app.processEvents()
    ctl = w.spacemouse
    monkeypatch.setattr(w, "isActiveWindow", lambda: True)
    ctl.dev = _FakeMouse()
    cam = w.p.renderer.GetActiveCamera()
    before = np.array(cam.GetPosition())
    ctl.dev.state.t[:] = [250, 0, 0]          # push right
    ctl.dev.state.r[:] = [0, 0, 250]          # and twist
    ctl._t -= 0.03
    ctl.poll()
    assert not np.allclose(cam.GetPosition(), before)
    ctl.dev.state.t[:] = 0
    ctl.dev.state.r[:] = 0
    ctl.dev.queue = ["Top"]
    ctl.poll()
    assert np.allclose(np.abs(cam.GetDirectionOfProjection()), [0, 0, 1], atol=1e-6)
    speed = ctl.cfg["speed"]
    ctl.button("+")
    assert ctl.cfg["speed"] > speed
    ctl.button("-")
    ctl.button("Rotation")
    assert not ctl.cfg["rotate"]
    ctl.button("Rotation")
    ctl.show_settings()
    ctl.dialog.show_state(ctl.dev.state, ["Fit"])
    assert "Fit" in ctl.dialog.button_label.text()
    ctl.dialog.close()
    # only the active window responds
    monkeypatch.setattr(w, "isActiveWindow", lambda: False)
    ctl.dev.state.t[:] = [250, 0, 0]
    before = np.array(cam.GetPosition())
    ctl.poll()
    assert np.allclose(cam.GetPosition(), before)
    ctl.dev = None
    w.close()


def test_sections_window_previews_and_exports(app, tmp_path, monkeypatch):
    import importlib.util

    from meshtools3d import files, step_sections as T
    from meshtools3d.gui.sections_window import SectionsWindow
    disc = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=20, height=6,
                       resolution=120, capping=True).triangulate().clean()
    files.save_stl(disc, tmp_path / "disc.stl")
    w = SectionsWindow()
    w.show()
    app.processEvents()
    w.open_path(str(tmp_path / "disc.stl"))
    w.axis.setCurrentText("Z")              # (the window remembers the last settings)
    w.centre_mode.setCurrentIndex(0)
    w.auto_range.setChecked(True)
    w.mode_btns["rings"].setChecked(True)
    w.spacing.setValue(5)
    w.update_cuts()
    assert len(w.cuts) == 3 and len(w.outlines) == 3
    w.mode_btns["radial"].setChecked(True)
    w.angle.setValue(60)
    w.update_cuts()
    assert len(w.cuts) == 3
    w.mode_btns["parallel"].setChecked(True)
    w.axis.setCurrentText("X")
    w.spacing.setValue(10)
    w.update_cuts()
    assert [c["offset"] for c in w.cuts] == [-10, 0, 10]
    if T.available() and importlib.util.find_spec("shapely"):
        w.on_preview()
        assert w.built is not None and w.results.count() == 3
        out = tmp_path / "out.step"
        from qtpy import QtWidgets
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(out), "")))
        w.on_export()
        assert out.exists()
        w.spacing.setValue(5)          # settings change: the preview is out of date
        w.update_cuts()
        assert w.built is None
    # colours: picking a section colour switches to one colour; the scan colour is used
    w._set_color("section_color", "#ff7043")
    assert w.section_mode.currentIndex() == 1 and w.cut_color(5) == "#ff7043"
    w._set_color("scan_color", "#123456")
    assert w.settings.value("scan_color") == "#123456"
    w.section_mode.setCurrentIndex(0)
    assert w.cut_color(0) != w.cut_color(1)
    # 3D mouse window: without hidapi it offers to install it, bars greyed out
    from meshtools3d import spacemouse as SM
    monkeypatch.setattr(SM, "available", lambda: False)
    w.spacemouse.show_settings()
    d = w.spacemouse.dialog
    assert not d.install.isHidden() and d.reconnect.isHidden()
    assert not any(b.isEnabled() for b in d.bars.values())
    d.close()
    w.close()
