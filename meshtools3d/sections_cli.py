"""
Command line for 3D Mesh Sections. With no output option it opens the window.

    3dmeshsections.py scan.stl --mode rings --axis Z --spacing 5 --step rings.step
"""

import argparse
from pathlib import Path

from . import __version__

APP_NAME = "3D Mesh Sections"


def parse_centre(text):
    """'origin', 'middle' or 'x,y,z'."""
    if text in (None, "", "origin"):
        return "origin"
    if text == "middle":
        return "middle"
    try:
        x, y, z = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("centre must be origin, middle or x,y,z") from None
    return (x, y, z)


def resolve_centre(mesh, centre):
    import numpy as np

    if centre in (None, "origin"):
        return (0.0, 0.0, 0.0)
    if centre == "middle":
        b = np.asarray(mesh.bounds).reshape(3, 2)
        return tuple(float(v) for v in b.mean(1))
    return tuple(float(v) for v in centre)


def parse_axis(text):
    if text.upper() in ("X", "Y", "Z"):
        return text.upper()
    try:
        v = [float(t) for t in text.split(",")]
        assert len(v) == 3
        return v
    except Exception:
        raise argparse.ArgumentTypeError("axis must be X, Y, Z or a direction x,y,z") from None


def build_parser():
    ap = argparse.ArgumentParser(
        prog="3dmeshsections",
        description=f"{APP_NAME} {__version__} - cut a scan into sections as STEP surfaces: flat"
                    " sections, radial planes around an axis, or cylindrical rings."
                    " Run with no output option to open the window.")
    ap.add_argument("mesh", nargs="?", help="STL, PLY or OBJ")
    ap.add_argument("--mode", choices=["parallel", "radial", "rings"], default="parallel",
                    help="parallel: flat sections square to the axis; radial: planes through"
                         " the axis every --angle degrees; rings: cylinders around the axis")
    ap.add_argument("--axis", type=parse_axis, default="Z",
                    help="X, Y, Z or a direction x,y,z (default Z)")
    ap.add_argument("--centre", "--center", type=parse_centre, default="origin",
                    help="point the axis passes through: origin (default), middle (of the"
                         " part's extents) or x,y,z")
    ap.add_argument("--spacing", type=float, default=5.0,
                    help="mm between sections / between rings (default 5)")
    ap.add_argument("--angle", type=float, default=30.0,
                    help="degrees between radial planes (default 30)")
    ap.add_argument("--start", type=float, help="first section position / ring radius /"
                    " radial angle (default: from the part)")
    ap.add_argument("--end", type=float, help="last section position / ring radius")
    ap.add_argument("--edges", choices=["spline", "polyline"], default="spline",
                    help="spline: smooth curves split at corners (default); polyline:"
                         " straight segments between outline points")
    ap.add_argument("--smoothing", type=int, default=2, help="noise smoothing passes (0-5)")
    ap.add_argument("--point-spacing", type=float, default=0.0,
                    help="outline point spacing before fitting (0 = automatic)")
    ap.add_argument("--step", metavar="STEP", help="write the surfaces to this STEP file")
    ap.add_argument("--list", action="store_true", help="just list the cuts")
    ap.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    return ap


def cuts_from_args(mesh, args):
    from . import section_sets as SL

    centre = resolve_centre(mesh, args.centre)
    if args.mode == "radial":
        return SL.radial_cuts(args.axis, args.angle, args.start or 0.0, centre)
    return SL.make_cuts(mesh, args.mode, args.axis, centre, spacing=args.spacing,
                        start=args.start, end=args.end)


def run(args):
    from . import section_sets as SL
    from .files import read_mesh

    mesh = read_mesh(args.mesh)
    print(f"{Path(args.mesh).name}: {mesh.n_cells:,} triangles")
    cuts = cuts_from_args(mesh, args)
    print(SL.describe_cuts(cuts))
    if args.list or not args.step:
        for c in cuts:
            print("  " + c["label"])
        return 0

    def progress(i, n):
        print(f"  {i}/{n}", end="\r", flush=True)

    built = SL.build(mesh, cuts, args.edges, args.point_spacing or None, args.smoothing,
                     progress)
    print()
    for _, _, i in built:
        extra = []
        if i["open_outlines"]:
            extra.append(f"{i['open_outlines']} open outline(s) as curves")
        if i["failed"]:
            extra.append(f"{i['failed']} failed")
        print(f"  {i['section']}: {i['faces']} face(s), {i['holes']} hole(s), area"
              f" {i['area']:.3f}" + ("; " + ", ".join(extra) if extra else ""))
    out = Path(args.step)
    if out.suffix.lower() not in (".step", ".stp"):
        out = out.with_suffix(".step")
    SL.write(str(out), built)
    print(f"saved {out}")
    return 0


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.step or args.list:
        if not args.mesh:
            ap.error("give a mesh file")
        return run(args)
    from .gui.sections_window import run_sections_gui

    return run_sections_gui(args.mesh)
