"""
Command line for 3D Mesh Compare. With no options (or just file names) it opens the window.

    3dmeshcompare.py reference.stl scan.stl --tol 0.1 --report report.html
"""

import argparse
from pathlib import Path

import numpy as np

from . import __version__
from .files import output_paths, read_mesh, save_matrix, save_stl

APP_NAME = "3D Mesh Compare"


def build_parser():
    ap = argparse.ArgumentParser(
        prog="3dmeshcompare",
        description=f"{APP_NAME} {__version__} - align a mesh (e.g. a scan) to a reference"
                    " (STL/PLY/OBJ) and measure the deviation."
                    " Run with no options to open the window.")
    ap.add_argument("reference", nargs="?", help="reference: STL, PLY or OBJ")
    ap.add_argument("test", nargs="?", help="mesh to compare against it")
    ap.add_argument("--align", choices=["auto", "asis"], default=None,
                    help="auto = automatic best fit (default in batch mode); asis = no"
                         " alignment")
    ap.add_argument("--tol", type=float, default=0.1, help="tolerance (+/-), default 0.1")
    ap.add_argument("--keep", type=float, default=90,
                    help="%% of points used for the fit; the rest are ignored as outliers"
                         " (default 90)")
    ap.add_argument("--report", metavar="HTML", help="write an HTML deviation report")
    rg = ap.add_argument_group("report details (with --report)")
    rg.add_argument("--title", help="report title")
    rg.add_argument("--job", help="job number")
    rg.add_argument("--customer")
    rg.add_argument("--part", help="part name / number")
    rg.add_argument("--operator", help="inspected by")
    rg.add_argument("--notes")
    rg.add_argument("--company", help="your company name, shown at the top")
    rg.add_argument("--contact", help="contact lines, separated by | (e.g. 'phone|email')")
    rg.add_argument("--logo", help="logo image (PNG, JPG or SVG)")
    rg.add_argument("--section", action="append", default=[], metavar="AXIS=VALUE",
                    help="add a section view, e.g. --section Z=6 (repeat for more)")
    rg.add_argument("--no-extremes", action="store_true",
                    help="don't label the largest + and - deviations")
    ap.add_argument("--save-aligned", metavar="STL", nargs="?", const="",
                    help="save the aligned mesh (and its matrix)")
    ap.add_argument("--csv", metavar="CSV", help="write x,y,z,deviation for every point")
    ap.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    return ap


def run(args):
    from . import compare as C
    from .geometry import apply_to_points

    ref, test = read_mesh(args.reference), read_mesh(args.test)
    print(f"reference: {Path(args.reference).name} ({ref.n_cells:,} triangles)")
    print(f"test:      {Path(args.test).name} ({test.n_cells:,} triangles)")
    hint = C.size_ratio_hint(test, ref)
    if hint:
        print(f"note: {hint[1]}")
    keep = args.keep / 100.0
    if (args.align or "auto") == "auto":
        M, rms, frac, how = C.best_fit(test, ref, keep=keep,
                                       stage=lambda s: print("  " + s, flush=True))
    else:
        M, how = np.eye(4), "as loaded"
        src, _ = C.surface_sample(test, 20000, seed=1)
        rms, frac = C.fit_quality(apply_to_points(M, src), C.Target(ref), keep)
    print(f"alignment: {how}; fit RMS {rms:.4f} ({frac * 100:.0f}% of points within 2x)")
    aligned = test.transform(M, inplace=False)
    print("measuring deviation...", flush=True)
    dev = C.signed_distance(aligned.points, ref)
    s = C.statistics(dev, args.tol, C.vertex_areas(aligned))
    print(f"by surface area - within +/-{args.tol:g}: {s['within']:.1f}%   above: {s['above']:.1f}%   below:"
          f" {s['below']:.1f}%")
    print(f"mean {s['mean']:+.4f}  mean abs {s['mean_abs']:.4f}  std {s['std']:.4f}  rms"
          f" {s['rms']:.4f}  max +{s['max']:.4f} / {s['min']:.4f}")
    if args.save_aligned is not None:
        stl, mtx = output_paths(args.test, args.save_aligned or None, "_aligned")
        save_stl(aligned, stl)
        save_matrix(mtx, M, args.test)
        print(f"saved {stl}\n      {mtx}")
    if args.csv:
        np.savetxt(args.csv, np.c_[np.asarray(aligned.points), dev], delimiter=",",
                   fmt="%.5f", header="x,y,z,deviation", comments="")
        print(f"saved {args.csv}")
    if args.report:
        from .report import write_report

        branding = {"company": args.company or "",
                    "contact": "\n".join((args.contact or "").split("|"))}
        if args.logo:
            ext = Path(args.logo).suffix.lower()
            branding["logo"] = Path(args.logo).read_bytes()
            branding["logo_mime"] = {".svg": "image/svg+xml", ".jpg": "image/jpeg",
                                     ".jpeg": "image/jpeg"}.get(ext, "image/png")
        job = {k: getattr(args, k) or "" for k in ("job", "customer", "part", "operator",
                                                   "notes")}
        from .section import parse_cli
        planes = [parse_cli(t) for t in args.section]
        write_report(args.report, {"title": args.title or f"Deviation report -"
                                   f" {Path(args.test).stem}",
                                   "ref": Path(args.reference).name,
                                   "test": Path(args.test).name, "alignment": how,
                                   "rms": rms}, aligned, dev, args.tol, branding=branding,
                     job=job, auto_extremes=not args.no_extremes, ref=ref,
                     section_planes=planes)
        print(f"saved {args.report}")
    return 0


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    batch = any([args.align, args.report, args.save_aligned is not None, args.csv])
    if batch:
        if not (args.reference and args.test):
            ap.error("give a reference and a test mesh")
        return run(args)
    from .gui.compare_window import run_compare_gui

    return run_compare_gui(args.reference, args.test)
