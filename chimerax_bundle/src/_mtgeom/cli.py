"""Command-line interface for mtgeom (`mtgeom analyze`, `mtgeom compare`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from .pipeline import analyze_static, analyze_trajectory


def _parse_range(text: str) -> tuple[int, int]:
    parts = text.split("-")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected range 'start-end', got '{text}'.")
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mtgeom",
        description="Microtubule protofilament geometry, integrity, and disassembly analysis (v6.1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze a static microtubule structure or MD trajectory.")
    p_an.add_argument("topology", help="Structure/topology file (PDB, mmCIF, GRO).")
    p_an.add_argument("--traj", default=None, help="Optional MD trajectory file (DCD, XTC).")
    p_an.add_argument("--ref", default=None, help="Optional user reference structure (PDB/mmCIF/GRO).")
    p_an.add_argument("--timeline", default=None, help="Optional per-frame timestamp TSV/CSV.")
    p_an.add_argument("--dt-ns", type=float, default=0.1, help="Frame interval in ns when no timeline is supplied.")
    p_an.add_argument(
        "--length-unit",
        choices=("A", "nm", "auto"),
        default="auto",
        help="Input coordinate length unit for topology/trajectory (required explicitly for DCD).",
    )
    p_an.add_argument(
        "--traj-length-unit",
        choices=("A", "nm", "auto"),
        default=None,
        help="Override length unit specifically for trajectory file (defaults to --length-unit).",
    )
    p_an.add_argument(
        "--selection",
        choices=("full", "core", "auto_trim_ctt"),
        default="full",
        help="Backbone atom selection mode (default: full chain, never silently trims atoms).",
    )
    p_an.add_argument("--core-alpha", type=_parse_range, default=(1, 430), help="Alpha-tubulin core residue range.")
    p_an.add_argument("--core-beta", type=_parse_range, default=(1, 426), help="Beta-tubulin core residue range.")
    p_an.add_argument(
        "--axis-mode",
        choices=("anchored", "per_frame"),
        default="anchored",
        help="Trajectory central axis mode.",
    )
    p_an.add_argument(
        "--slice-mode",
        choices=("local_ptf", "global_z"),
        default="local_ptf",
        help="Cross-section slicing mode (default: local_ptf Parallel Transport Frame).",
    )
    p_an.add_argument("--curve-cutoff-nm", type=float, default=None, help="Optional protofilament 3D curve smoothing cutoff wavelength in nm; default None = auto 4.5 * L_mon.")
    p_an.add_argument("--ref-frame", type=int, default=0, help="Reference frame index (0-based).")
    p_an.add_argument(
        "--ref-window",
        default=None,
        help="Optional equilibrium reference window 'start:end' in ns (enables BH-FDR statistical testing; omitted = pure physical persistence gating).",
    )
    p_an.add_argument("--start", type=int, default=0, help="Start frame index.")
    p_an.add_argument("--stop", type=int, default=None, help="Stop frame index (exclusive).")
    p_an.add_argument("--stride", type=int, default=1, help="Frame stride.")
    p_an.add_argument("--min-persistence-ns", type=float, default=1.0, help="Minimum event persistence (ns).")
    p_an.add_argument("--fdr-alpha", type=float, default=0.05, help="BH-FDR significance threshold.")
    p_an.add_argument("--out", required=True, help="Output directory.")
    p_an.add_argument("--plots", action="store_true", help="Generate publication figures (PNG + PDF/SVG).")
    p_an.add_argument("--chimerax", action="store_true", help="Export ChimeraX geometry and PF labels (BILD + CXC).")
    p_an.add_argument("--lang", choices=("en", "zh"), default="en", help="Plot label language.")
    p_an.add_argument("--vector", choices=("pdf", "svg"), default="pdf", help="Vector figure format.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError, IndexError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:

    if args.command == "analyze":
        if args.traj is None:
            res = analyze_static(
                args.topology,
                ref_path=args.ref,
                length_unit=args.length_unit,
                ref_length_unit=args.length_unit,
                selection_mode=args.selection,
                core_alpha_range=args.core_alpha,
                core_beta_range=args.core_beta,
                slice_mode=args.slice_mode,
                curve_cutoff_nm=args.curve_cutoff_nm,
                out_dir=args.out,
                make_plots=args.plots,
                export_chimerax=args.chimerax,
                lang=args.lang,
                vector_fmt=args.vector,
            )
        else:
            traj_u = args.traj_length_unit if args.traj_length_unit is not None else args.length_unit
            res = analyze_trajectory(
                args.topology,
                args.traj,
                ref_path=args.ref,
                timeline_path=args.timeline,
                dt_ns_fallback=args.dt_ns,
                top_length_unit=args.length_unit,
                traj_length_unit=traj_u,
                ref_frame=args.ref_frame,
                ref_window=args.ref_window,
                start=args.start,
                stop=args.stop,
                stride=args.stride,
                selection_mode=args.selection,
                core_alpha_range=args.core_alpha,
                core_beta_range=args.core_beta,
                axis_mode=args.axis_mode,
                slice_mode=args.slice_mode,
                curve_cutoff_nm=args.curve_cutoff_nm,
                min_persistence_ns=args.min_persistence_ns,
                fdr_alpha=args.fdr_alpha,
                out_dir=args.out,
                make_plots=args.plots,
                export_chimerax=args.chimerax,
                lang=args.lang,
                vector_fmt=args.vector,
            )
        print(json.dumps(res.summary_dict["stage0_integrity_report"], indent=2, ensure_ascii=False))
        print(f"mtgeom complete -> {Path(args.out).resolve()}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
