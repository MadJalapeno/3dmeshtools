"""
Smoke test for the packaged build: real work with the frozen programs, not just --help.

    python packaging/smoke.py [--dist "dist/3D Mesh Tools"] [--keep]
    python packaging/smoke.py --installer dist/installer/3DMeshTools-X.Y.Z-setup.exe

With --installer (Windows): install it silently for the current user into a temporary
folder (no shortcuts), run every check against the installed programs, then uninstall
it and check that nothing is left behind.

Run it with the build Python (it needs pyvista to make test meshes and mcp for the MCP
check). Each check has a 180 s timeout. Prints a pass/fail table and exits non-zero if
anything failed. --keep leaves the temporary folder with the test files and outputs.
"""

import argparse
import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 180
EXE = ".exe" if os.name == "nt" else ""

results = []   # (name, ok, detail, seconds)


def check(name):
    def wrap(fn):
        t0 = time.time()
        try:
            detail = fn() or ""
            results.append((name, True, detail, time.time() - t0))
        except Skip as e:
            results.append((name, None, str(e), time.time() - t0))
        except Exception as e:
            msg = str(e) or type(e).__name__
            if not isinstance(e, AssertionError):
                msg = traceback.format_exc(limit=2).strip().splitlines()[-1]
            results.append((name, False, msg, time.time() - t0))
        return fn
    return wrap


class Skip(Exception):
    pass


def run(cmd, expect=0, **kw):
    """Run a program, return (stdout, stderr); raise with the output tail on failure."""
    r = subprocess.run([str(c) for c in cmd], capture_output=True, timeout=TIMEOUT, **kw)
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    if expect is not None and r.returncode != expect:
        tail = "\n".join((out + err).strip().splitlines()[-6:])
        raise AssertionError(f"exit code {r.returncode}: {tail}")
    return out, err


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", default=str(ROOT / "dist" / "3D Mesh Tools"))
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    ap.add_argument("--installer", help="test this setup.exe: install, check, uninstall")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp(prefix="meshtools_smoke_"))
    dist = Path(args.dist).resolve()
    if args.installer:
        dist = tmp / "installed"

        @check("0 installer: silent install")
        def _():
            setup = Path(args.installer).resolve()
            run([setup, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
                 "/NOICONS", f"/DIR={dist}", f"/LOG={tmp / 'install.log'}"])
            n = sum(1 for f in dist.rglob("*") if f.is_file())
            assert n > 100, f"only {n} files installed"
            return f"{n:,} files in {dist}"

    cli = dist / f"3dmeshtools-cli{EXE}"
    tools, compare, sections = (dist / f"{n}{EXE}" for n in
                                ("3D Mesh Tools", "3D Mesh Compare", "3D Mesh Sections"))
    for p in (cli, tools, compare, sections):
        if not p.exists():
            print(f"missing: {p}  (build first: python packaging/build.py)")
            _table()
            return 2

    import pyvista as pv

    print(f"Build:   {dist}\nWorking: {tmp}\n")
    box = pv.Box(bounds=(-10, 10, -10, 10, 0, 10), level=3).triangulate().clean()
    sphere = pv.Icosphere(radius=20.0, nsub=7)                  # 163,842 points
    assert sphere.n_points > 150_000
    scaled = sphere.scale(1.01, inplace=False)                  # 0.2 mm bigger everywhere
    for name, m in (("box", box), ("sphere", sphere), ("sphere_scaled", scaled)):
        m.save(str(tmp / f"{name}.stl"))
    box.save(str(tmp / "box.ply"))     # every format the programs open: VTK's readers
    box.save(str(tmp / "box.obj"))     # are picked by hand in app.spec

    @check("1 cli --version / --help")
    def _():
        version, _ = run([cli, "--version"])
        assert "3D Mesh Tools" in version, version
        out, _ = run([cli, "--help"])
        assert "usage" in out.lower()
        return version.strip()

    @check("2 cli --info box.stl / .ply / .obj")
    def _():
        for ext in ("stl", "ply", "obj"):
            out, _ = run([cli, "--info", tmp / f"box.{ext}"])
            assert f"{box.n_cells:,}" in out or str(box.n_cells) in out, f"{ext}: {out[-300:]}"
        return f"all three formats read, {box.n_cells:,} triangles each"

    @check("3 reduce helper (--worker reduce)")
    def _():
        src, dst = tmp / "reduce_in.npz", tmp / "reduce_out.npz"
        np.savez(src, points=np.asarray(sphere.points), faces=np.asarray(sphere.regular_faces))
        out, _ = run([tools, "--worker", "reduce", src, dst, 20000, "vtk", "1"])
        assert dst.exists(), "no output file"
        with np.load(dst) as z:
            n = len(z["faces"])
        assert 15_000 <= n <= 25_000, f"{n} triangles"
        return f"{sphere.n_cells:,} -> {n:,} triangles"

    @check("3m MeshLab reduce: helper + command line")
    def _():
        assert (dist / "_internal" / "pymeshlab").is_dir(), "pymeshlab isn't in the build"
        src, dst = tmp / "reduce_in.npz", tmp / "reduce_ml.npz"
        run([tools, "--worker", "reduce", src, dst, 20000, "meshlab", "1"])
        assert dst.exists(), "no output file"
        with np.load(dst) as z:
            faces = z["faces"]
        e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
        _, counts = np.unique(e, axis=0, return_counts=True)
        open_edges = int((counts == 1).sum())
        assert open_edges == 0, f"MeshLab left {open_edges} open edges (should stay closed)"
        out_stl = tmp / "sphere_ml.stl"
        out, _ = run([cli, tmp / "sphere.stl", "--target-mb", "1", "--reducer", "meshlab",
                      "-o", out_stl])
        assert out_stl.exists() and out_stl.stat().st_size <= 1.05 * 2 ** 20, \
            f"command line: {out[-200:]}"
        return f"{sphere.n_cells:,} -> {len(faces):,} triangles, still closed; CLI 1 MB ok"

    @check("4 3D Mesh Compare: --report")
    def _():
        report = tmp / "r.html"
        run([compare, tmp / "sphere.stl", tmp / "sphere_scaled.stl", "--align", "asis",
             "--tol", "0.1", "--report", report])
        assert report.exists(), "no report"
        html = report.read_text(encoding="utf-8", errors="replace")
        assert "<img" in html, "report has no pictures"
        return f"{report.stat().st_size / 1024:,.0f} KB, {html.count('<img')} picture(s)"

    @check("4b compare helper: process pool (--worker compare)")
    def _():
        job, dst = tmp / "job.npz", tmp / "out.npz"
        np.savez(job, ref_points=sphere.points, ref_faces=sphere.regular_faces,
                 test_points=scaled.points, test_faces=scaled.regular_faces,
                 mode=np.array("asis"), M0=np.eye(4), pairs_ref=np.zeros((3, 3)),
                 pairs_test=np.zeros((3, 3)), refine=False, keep=0.9)
        out, _ = run([compare, "--worker", "compare", job, dst])
        assert dst.exists(), "no output file"
        with np.load(dst) as z:
            dev = z["dev"]
        assert len(dev) == scaled.n_points
        assert abs(dev.mean() - 0.2) < 0.02, f"mean deviation {dev.mean():.4f}, want 0.2"
        steps = out.count("progress ")
        return f"{len(dev):,} points, mean {dev.mean():+.3f}, {steps} progress lines"

    @check("5 3D Mesh Sections: rings -> STEP")
    def _():
        step = tmp / "out.step"
        run([sections, tmp / "box.stl", "--mode", "rings", "--axis", "Z", "--spacing", "2",
             "--step", step])
        assert step.exists(), "no STEP file"
        text = step.read_text(errors="ignore")
        assert "CYLINDRICAL_SURFACE" in text, "no cylindrical surfaces"
        return (f"{step.stat().st_size / 1024:,.0f} KB,"
                f" {text.count('CYLINDRICAL_SURFACE')} cylindrical surface(s)")

    @check("6 MCP server (cli --mcp)")
    def _():
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        async def go():
            params = StdioServerParameters(command=str(cli), args=["--mcp"], cwd=str(tmp))
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as s:
                    await s.initialize()
                    return {t.name for t in (await s.list_tools()).tools}

        names = asyncio.run(asyncio.wait_for(go(), TIMEOUT))
        want = {"open_mesh", "export_section_set_step"}
        assert want <= names, f"missing tools: {want - names}"
        return f"{len(names)} tools"

    for prog in (tools, compare, sections):
        @check(f"7 window starts: {prog.stem}")
        def _(prog=prog):
            if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
                raise Skip("no display")
            p = subprocess.Popen([str(prog)], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE)
            try:
                time.sleep(15)
                code = p.poll()
                if code is not None:
                    err = p.stderr.read().decode("utf-8", "replace").strip()
                    raise AssertionError(f"exited with {code} within 15 s: {err[-300:]}")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(10)
            return "still running after 15 s, then closed"

    @check("8 icons: in every program, and the window icon")
    def _():
        assert (dist / "_internal" / "meshtools3d" / "icon.png").is_file(), \
            "meshtools3d/icon.png (the window icon) isn't in the build"
        if os.name != "nt":
            return "window icon shipped"
        ico = ROOT / "packaging" / "icon.ico"
        for exe in (cli, tools, compare, sections):
            assert _has_our_icon(exe, ico), f"{exe.name} doesn't have the 3D Mesh Tools icon"
        return "all 4 programs have the icon; window icon shipped"

    if args.installer:
        @check("9 uninstaller removes everything")
        def _():
            unins = sorted(dist.glob("unins*.exe"))
            assert unins, "no uninstaller in the install folder"
            run([unins[-1], "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
            for _ in range(60):  # it deletes its own file a moment after it exits
                if not dist.exists() or not any(dist.iterdir()):
                    break
                time.sleep(1)
            left = [str(f.relative_to(dist)) for f in dist.rglob("*")] if dist.exists() else []
            assert not left, f"left behind: {left[:5]}"
            return "install folder emptied"

    _table()
    failed = [r for r in results if r[1] is False]
    if args.keep:
        print(f"Kept: {tmp}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if failed else 0


def _has_our_icon(exe, ico):
    """True if a Windows program's built-in icon is ours: one of its icon images is
    byte-for-byte an image from the .ico (PyInstaller's default icon would not be)."""
    import struct

    from PyInstaller.utils.win32.winresource import get_resources

    data = Path(ico).read_bytes()
    count = struct.unpack_from("<H", data, 4)[0]
    ours = set()
    for i in range(count):    # ICONDIRENTRY: ..., size of the image (4 bytes), offset (4)
        size, offset = struct.unpack_from("<II", data, 6 + 16 * i + 8)
        ours.add(data[offset:offset + size])
    icons = get_resources(str(exe), [3]).get(3, {})            # RT_ICON
    theirs = {blob for langs in icons.values() for blob in langs.values()}
    return bool(ours & theirs)


def _table():
    width = max(len(r[0]) for r in results)
    print(f"{'check'.ljust(width)}  result  time   detail")
    print("-" * (width + 50))
    for name, ok, detail, secs in results:
        mark = "ok" if ok else ("skip" if ok is None else "FAIL")
        print(f"{name.ljust(width)}  {mark:6}  {secs:5.1f}s {detail}")
    failed = [r for r in results if r[1] is False]
    print(f"\n{len(results) - len(failed)} of {len(results)} passed"
          + (f", {len(failed)} FAILED" if failed else ""))


if __name__ == "__main__":
    sys.exit(main())
