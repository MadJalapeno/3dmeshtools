"""
Build the packaged programs for this OS with PyInstaller, and optionally the Windows
installer that sets up the whole suite.

    python packaging/build.py                     the programs, in dist/3D Mesh Tools/
    python packaging/build.py --installer         ...then the setup.exe
    python packaging/build.py --installer-only    setup.exe from the existing build

Run it with the build Python (a fresh 3.12 / 3.13 venv with PyInstaller and every
package installed). The programs go to dist/3D Mesh Tools/, the installer to
dist/installer/. The installer needs Inno Setup 6 (ISCC.exe), Windows only.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "3D Mesh Tools"


def folder_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def app_version():
    """__version__ from meshtools3d/__init__.py, read without importing the package."""
    text = (ROOT / "meshtools3d" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def find_iscc():
    """Inno Setup's compiler: on PATH, or in its usual per-user / per-machine folders."""
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return found
    env = os.environ.get
    candidates = [Path(env("LOCALAPPDATA", "")) / "Programs",     # installed for one user
                  Path(env("ProgramFiles(x86)", "")), Path(env("ProgramFiles", ""))]
    for base in candidates:
        p = base / "Inno Setup 6" / "ISCC.exe"
        if str(base) not in ("", ".") and p.exists():
            return str(p)
    return None


def build_programs():
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--distpath", "dist", "--workpath", "build", "packaging/app.spec"]
    print("Running:", " ".join(cmd), flush=True)
    code = subprocess.call(cmd, cwd=ROOT)
    if code != 0:
        print(f"PyInstaller failed (exit code {code})")
        return code
    out = ROOT / "dist" / APP
    n = sum(1 for f in out.rglob("*") if f.is_file())
    print(f"\nBuilt: {out}")
    print(f"Size: {folder_size(out) / 1024 ** 2:,.0f} MB in {n:,} files")
    return 0


def build_installer():
    if os.name != "nt":
        print("The installer is Windows only (Inno Setup).")
        return 1
    iscc = find_iscc()
    if not iscc:
        print("Inno Setup 6 isn't installed: get it from https://jrsoftware.org/isinfo.php"
              " or run:  winget install --id JRSoftware.InnoSetup -e --scope user")
        return 1
    src = ROOT / "dist" / APP
    if not (src / f"{APP}.exe").exists():
        print(f"No build in {src}: run without --installer-only first.")
        return 1
    version = app_version()
    cmd = [iscc, "/Q", f"/DAppVersion={version}", f"/DSourceDir={src}",
           str(ROOT / "packaging" / "installer.iss")]
    print("\nRunning:", " ".join(cmd), flush=True)
    code = subprocess.call(cmd, cwd=ROOT / "packaging")
    if code != 0:
        print(f"Inno Setup failed (exit code {code})")
        return code
    setup = ROOT / "dist" / "installer" / f"3DMeshTools-{version}-setup.exe"
    print(f"\nInstaller: {setup}")
    print(f"Size: {setup.stat().st_size / 1024 ** 2:,.0f} MB")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--installer", action="store_true",
                    help="also make the Windows installer (needs Inno Setup 6)")
    ap.add_argument("--installer-only", action="store_true",
                    help="only make the installer, from the existing dist/ build")
    args = ap.parse_args(argv)

    if not args.installer_only:
        code = build_programs()
        if code != 0:
            return code
    if args.installer or args.installer_only:
        return build_installer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
