"""
Command-line interface. Steps run in this order, each optional:

  repair (--remove-pieces, --fill-holes) -> find plane & flatten (--auto --flatten)
  -> reduce (--target-mb) -> level (--auto) or apply a saved matrix (--apply-matrix)
  -> centre (--center)

Running with just a file name (or nothing) opens the window instead.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from . import APP_NAME, __version__
from .files import load_matrix, output_paths, read_mesh, save_matrix, save_stl
from .flatten import flatten_to_plane, suggest_flatten_depth
from .geometry import (centering_transform, fit_plane_lsq, leveling_transform, orient_normal,
                       ransac_plane, tilt_degrees)
from .reduce import (damage_report, meshlab_available, reduce_mesh, reduce_mesh_meshlab,
                     stl_mb, surface_deviation, triangles_for_mb)
from .repair import fill_holes, fix_damage, mesh_report, remove_small_pieces


def format_report(r, units=""):
    sx, sy, sz = r["size"]
    lines = [
        f"triangles        {r['triangles']:,}  ({stl_mb(r['triangles']):.1f} MB as binary STL)",
        f"vertices         {r['vertices']:,}",
        f"size             {sx:.4g} x {sy:.4g} x {sz:.4g} {units}".rstrip(),
        f"surface area     {r['area']:.6g}",
        f"watertight       {'yes' if r['watertight'] else 'no'}",
    ]
    if r["volume"] is not None:
        lines.append(f"volume           {r['volume']:.6g}")
    holes = r["holes"]
    hole_txt = (f"{len(holes)} (largest {holes[0]['size']:.4g} across, {r['open_edges']:,}"
                " open edges)") if holes else "none"
    lines += [f"holes            {hole_txt}",
              f"separate pieces  {len(r['pieces'])}" + (
                  f" (largest {r['pieces'][0]:,} triangles, smallest {r['pieces'][-1]:,})"
                  if len(r["pieces"]) > 1 else ""),
              f"non-manifold     {r['nonmanifold_edges']:,} edges",
              f"flipped faces    {r['flipped_edges']:,} edges where neighbours disagree",
              f"degenerate       {r['degenerate']:,} zero-area triangles"]
    if r["inside_out"]:
        lines.append("WARNING: the mesh is inside-out (normals point inwards)")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(
        prog="3dmeshtools",
        description=f"{APP_NAME} {__version__} - level, flatten, repair, reduce, scale and "
                    "re-origin STL meshes. Run with no options to open the window.")
    ap.add_argument("stl", nargs="?", help="input mesh (STL/PLY/OBJ)")
    ap.add_argument("-o", "--out", help="output STL path")
    ap.add_argument("--info", action="store_true",
                    help="print a mesh health report (holes, pieces, watertight...)")
    ap.add_argument("--remove-pieces", type=float, nargs="?", const=5.0, metavar="PCT",
                    help="remove separate pieces smaller than PCT%% of the largest (default 5)")
    ap.add_argument("--fill-holes", type=float, nargs="?", const=0.0, metavar="SIZE",
                    help="fill holes up to SIZE across, in model units (default: 2%% of the"
                         " part size)")
    ap.add_argument("--auto", action="store_true",
                    help="find the largest flat face (RANSAC) and level the part on it")
    ap.add_argument("--tol", type=float, help="plane tolerance in model units (--auto)")
    ap.add_argument("--flatten", type=float, nargs="?", const=0.0, metavar="DEPTH",
                    help="(--auto) flatten that face onto its plane first; DEPTH in model"
                         " units (omit for automatic)")
    ap.add_argument("--target-mb", type=float, metavar="MB",
                    help="reduce the mesh so the saved STL is about this size")
    ap.add_argument("--reducer", choices=["auto", "meshlab", "vtk"], default="auto",
                    help="(--target-mb) meshlab keeps the mesh intact (needs pymeshlab); vtk"
                         " is faster but can leave small defects; auto = meshlab if installed")
    ap.add_argument("--apply-matrix", metavar="TXT",
                    help="apply a 4x4 matrix saved by the window or --auto")
    ap.add_argument("--center", choices=["xy", "xyz"],
                    help="move the bounding-box centre to the origin (xy keeps Z)")
    ap.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    return ap


def run(args):
    path = args.stl
    mesh = read_mesh(path)
    print(f"{Path(path).name}: {mesh.n_cells:,} triangles")
    if args.info:
        print(format_report(mesh_report(mesh)))
    only_info = args.info and not any([args.remove_pieces is not None,
                                       args.fill_holes is not None, args.auto,
                                       args.target_mb, args.apply_matrix, args.center])
    if only_info:
        return 0

    if args.remove_pieces is not None:
        mesh, np_, nt = remove_small_pieces(mesh, args.remove_pieces / 100.0)
        print(f"removed {np_} small piece(s), {nt:,} triangles")
    if args.fill_holes is not None:
        size = args.fill_holes if args.fill_holes > 0 else mesh.length * 0.02
        mesh, removed, flipped = fix_damage(mesh)
        if removed or flipped:
            print(f"fixed damage: removed {removed:,} triangle(s), flipped {flipped:,}")
        mesh, nf, left = fill_holes(mesh, size)
        print(f"filled {nf} hole(s) up to {size:.4g} across; {left} larger hole(s) left open")

    M = np.eye(4)
    plane = None
    if args.auto:
        tol = args.tol or mesh.length * 0.003
        res = ransac_plane(mesh.points, tol, seed=0)
        if res is None:
            sys.exit("no flat face found - try a larger --tol")
        n, c, _ = res
        near = np.abs((mesh.points - c) @ n) <= tol
        n2, c, _ = fit_plane_lsq(mesh.points[near])
        n = n2 if n2 @ n > 0 else -n2
        if args.flatten is not None:
            depth = args.flatten if args.flatten > 0 else suggest_flatten_depth(
                mesh.points, n, c, tol)
            new_pts, snapped, eased = flatten_to_plane(mesh, n, c, depth)
            mesh = mesh.copy()
            mesh.points = new_pts
            print(f"flattened face: {snapped:,} vertices snapped, {eased:,} eased"
                  f" (depth {depth:.4g})")
        plane = (n, c, tol)

    # Reduce after repairs and flattening: a flat face needs few triangles.
    if args.target_mb:
        target = triangles_for_mb(args.target_mb)
        if target < mesh.n_cells:
            method = args.reducer
            if method == "auto":
                method = "meshlab" if meshlab_available() else "vtk"
            if method == "meshlab" and not meshlab_available():
                sys.exit("--reducer meshlab needs:  python -m pip install pymeshlab")
            print(f"reducing {mesh.n_cells:,} -> {target:,} triangles ({method}) ...",
                  flush=True)
            red = reduce_mesh_meshlab(mesh, target) if method == "meshlab" else \
                reduce_mesh(mesh, target)
            mean, p95, mx = surface_deviation(mesh, red)
            print(f"  {stl_mb(mesh.n_cells):.1f} MB -> {stl_mb(red.n_cells):.2f} MB;"
                  f" surface moved mean {mean:.4g}, 95% {p95:.4g}, max {mx:.4g}")
            if method == "vtk":
                damage = damage_report(mesh, red)
                if damage:
                    print(f"  note: the fast (vtk) method left {damage}; install pymeshlab"
                          " for a clean result")
            mesh = red
        else:
            print(f"already {stl_mb(mesh.n_cells):.2f} MB - no reduction needed")

    if plane is not None:
        n, c, tol = plane
        n = orient_normal(n, c, mesh, tol)
        M = leveling_transform(n, c)
        print(f"levelled: corrected {tilt_degrees(n):.3f} deg of tilt")
    elif args.apply_matrix:
        M = load_matrix(args.apply_matrix)
    mesh = mesh.transform(M, inplace=False)
    if args.center:
        C = centering_transform(mesh.bounds, args.center)
        mesh = mesh.transform(C, inplace=False)
        M = C @ M

    aligned = args.auto or args.apply_matrix or args.center
    if aligned:
        suffix = "_aligned"
    elif args.target_mb and args.remove_pieces is None and args.fill_holes is None:
        suffix = "_reduced"
    else:
        suffix = "_processed"
    stl, mtx = output_paths(path, args.out, suffix)
    save_stl(mesh, stl)
    print(f"saved {stl}")
    if aligned and not args.apply_matrix:
        save_matrix(mtx, M, path)
        print(f"      {mtx}")
    return 0


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    batch = any([args.info, args.remove_pieces is not None, args.fill_holes is not None,
                 args.auto, args.target_mb, args.apply_matrix, args.center])
    if batch:
        if not args.stl:
            ap.error("an input file is required with these options")
        return run(args)
    from .gui import run_gui

    return run_gui(args.stl, args.out)
