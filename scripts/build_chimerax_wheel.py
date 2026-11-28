"""Sync `src/mtgeom` into `chimerax_bundle/src/_mtgeom` and build a standalone ChimeraX wheel.

Usage:
    python scripts/build_chimerax_wheel.py --chimerax "D:/ChimeraX 1.10/bin/ChimeraX-console.exe"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone ChimeraX-mtgeom wheel.")
    parser.add_argument(
        "--chimerax",
        default="ChimeraX",
        help="Path to ChimeraX executable (or ChimeraX-console.exe on Windows).",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Also install the built wheel into ChimeraX via `toolshed install`.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    src_core = repo_root / "src" / "mtgeom"
    bundle_dir = repo_root / "chimerax_bundle"
    dst_core = bundle_dir / "src" / "_mtgeom"

    if dst_core.exists():
        shutil.rmtree(dst_core)
    shutil.copytree(src_core, dst_core, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    for d in (bundle_dir / "build", bundle_dir / "dist"):
        if d.exists():
            shutil.rmtree(d)

    subprocess.run(
        [args.chimerax, "--nogui", "--exit", "--cmd", "devel build ."],
        cwd=str(bundle_dir),
        check=True,
    )

    wheels = sorted((bundle_dir / "dist").glob("*.whl"))
    if not wheels:
        raise RuntimeError("No .whl file generated in chimerax_bundle/dist/")
    whl = wheels[-1]
    print(f"Built standalone wheel: {whl}")

    if args.install:
        subprocess.run(
            [
                args.chimerax,
                "--nogui",
                "--exit",
                "--cmd",
                f'toolshed install "{whl.as_posix()}" reinstall true',
            ],
            check=True,
        )
        print("Installed into ChimeraX successfully.")


if __name__ == "__main__":
    main()
