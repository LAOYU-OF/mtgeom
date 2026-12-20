"""Unified static & trajectory analysis pipeline, multi-run comparison, and JSON/CSV export."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal, Optional, Sequence
import numpy as np

from . import __version__
from .baselines import (
    ContactCalibrationProfile,
    UserReferenceBaseline,
    build_user_reference_baseline,
    default_contact_profile,
)
from .retention import Retention
from .curves import calibrate_lattice_zigzag
from .events import DetectedEvent, ReferenceWindowDiagnostics, detect_separation_events
from .geometry import (
    FrameGeometryResult,
    NativeContactBank,
    build_native_contact_bank,
    evaluate_frame_geometry,
)
from .graph import DynamicConnectivityAnalyzer, FrameGraphResult, core_anchor_from_topology
from .io_readers import (
    StructureTopology,
    load_structure,
    load_timeline_ns,
    open_trajectory,
    reference_for_target,
)
from .topology import (
    MicrotubuleTopology,
    analyze_stage0_topology,
    compute_monomer_centroids,
    compute_monomer_polarity_vectors,
)


def _json_clean(obj):
    """Convert numpy types and NaN/Inf cleanly for strict JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (not np.isfinite(val)) else val
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


@dataclass
class AnalysisResult:
    """Complete result bundle returned by Python API and serialized by CLI / ChimeraX."""

    mode: Literal["static", "trajectory"]
    structure: StructureTopology
    topology: MicrotubuleTopology
    user_baseline: UserReferenceBaseline
    contact_profile: ContactCalibrationProfile
    frame_results: list[FrameGeometryResult]
    graph_results: list[FrameGraphResult]
    lateral_events: list[DetectedEvent] = field(default_factory=list)
    longitudinal_events: list[DetectedEvent] = field(default_factory=list)
    ref_window_diagnostics: Optional[ReferenceWindowDiagnostics] = None
    event_provenance: dict = field(default_factory=dict)
    unit_provenance_traj: Optional[dict] = None
    summary_dict: dict = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)
    final_coords_nm: Optional[np.ndarray] = None


def trajectory_graph_results(
    structure,
    topology,
    frame_results,
    diagnostics,
    *,
    min_persistence_ns: float = 1.0,
):
    if diagnostics is not None:
        graph_persistence = max(1, int(np.ceil(diagnostics.persistence_gate_ns / max(diagnostics.dt_ns, 1e-6))))
    else:
        times = np.array([fr.time_ns for fr in frame_results], dtype=np.float64)
        dt_ns = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        graph_persistence = max(1, int(np.ceil(min_persistence_ns / max(dt_ns, 1e-6))))
    analyzer = DynamicConnectivityAnalyzer(
        len(structure.monomers),
        [m.subunit_type for m in structure.monomers],
        core_anchor_nodes=core_anchor_from_topology(topology),
        min_persistence_frames=graph_persistence,
    )
    return [analyzer.evaluate_frame(fr, apply_persistence=True) for fr in frame_results]


def _build_interface_neighbors(topology: MicrotubuleTopology) -> dict[str, list[str]]:
    native_ids = [ifc.interface_id for ifc in topology.interfaces if ifc.kind == "native_interface"]
    nb_map: dict[str, list[str]] = {nid: [] for nid in native_ids}
    if len(native_ids) <= 1:
        return nb_map
    for idx, ifc in enumerate(topology.interfaces):
        if ifc.kind != "native_interface":
            continue
        prev_ifc = topology.interfaces[(idx - 1) % len(topology.interfaces)]
        next_ifc = topology.interfaces[(idx + 1) % len(topology.interfaces)]
        if prev_ifc.kind == "native_interface" and prev_ifc.interface_id != ifc.interface_id:
            nb_map[ifc.interface_id].append(prev_ifc.interface_id)
        if next_ifc.kind == "native_interface" and next_ifc.interface_id != ifc.interface_id:
            nb_map[ifc.interface_id].append(next_ifc.interface_id)
    return nb_map


def _parse_ref_window(
    ref_window: Optional[tuple[float, float] | str],
    times_ns: np.ndarray,
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """Resolve optional equilibrium reference window [start_idx, end_idx) in frame indices.

    When `ref_window is None`, returns (None, None, None) so the pipeline uses pure physical
    dual-threshold + persistence event gating without fabricating a provisional reference window.
    """
    n = len(times_ns)
    if n == 0 or ref_window is None:
        return None, None, None

    if isinstance(ref_window, str):
        parts = ref_window.replace("ns", "").split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid ref_window '{ref_window}'. Expected 'start:end' in ns.")
        t0, t1 = float(parts[0]), float(parts[1])
    else:
        t0, t1 = float(ref_window[0]), float(ref_window[1])

    idx = np.where((times_ns >= t0) & (times_ns <= t1))[0]
    if len(idx) == 0:
        raise ValueError(
            f"Reference window [{t0}, {t1}] ns contains 0 frames "
            f"(trajectory spans [{times_ns[0]:.3f}, {times_ns[-1]:.3f}] ns)."
        )
    return int(idx[0]), int(idx[-1]) + 1, None


def _compose_summary(result: AnalysisResult) -> dict:
    """Compose Layer-1 summary dictionary with complete v6.1 provenance."""
    first_card = dict(result.frame_results[0].summary_card)
    last_card = dict(result.frame_results[-1].summary_card)
    first_g = result.graph_results[0].counts_dict()
    last_g = result.graph_results[-1].counts_dict()
    first_card.update(first_g)
    last_card.update(last_g)

    all_warnings: list[str] = list(result.topology.integrity_report.warnings)
    for fr in result.frame_results:
        for w in fr.warnings:
            if w not in all_warnings:
                all_warnings.append(w)
    if result.ref_window_diagnostics:
        for w in result.ref_window_diagnostics.warnings:
            if w not in all_warnings:
                all_warnings.append(w)

    # Peak values across trajectory
    def _safe_peak(key: str, fn=np.nanmax):
        vals = [fr.summary_card.get(key, float("nan")) for fr in result.frame_results]
        arr = np.array([float(v) if v is not None else np.nan for v in vals], dtype=np.float64)
        return float(fn(arr)) if np.any(np.isfinite(arr)) else None

    peak_summary = {
        "Q_lat_mean_min": _safe_peak("Q_lat_mean", np.nanmin),
        "F_lat_sep_max": _safe_peak("F_lat_sep", np.nanmax),
        "rmsd_ref_max_nm": _safe_peak("rmsd_ref_nm", np.nanmax),
        "e_memet_max_peak": _safe_peak("e_memet_max", np.nanmax),
        "eta_max_peak": _safe_peak("eta_max", np.nanmax),
        "theta_tip_max_peak_deg": _safe_peak("theta_tip_max_deg", np.nanmax),
        "kappa_shaft_max_nm_inv": _safe_peak("kappa_shaft_mag_nm_inv", np.nanmax),
        "N_detached_max": max(gr.N_detached for gr in result.graph_results),
        "N_detached_components_max": max(gr.N_detached_components for gr in result.graph_results),
    }

    pbc_note = (
        "Ensure whole-chain PBC reconstruction / axial unwrapping before analysis; "
        "periodic boundaries suppress supertwist and terminal flaring."
    )

    return _json_clean(
        {
            "mtgeom_version": __version__,
            "analysis_mode": result.mode,
            "n_frames_analyzed": len(result.frame_results),
            "resolution_type": result.structure.resolution,
            "backbone_atom_name": result.structure.backbone_atom_name,
            "selection_mode": result.structure.selection_mode,
            "selection_details": result.structure.selection_details,
            "unit_provenance_topology": result.structure.unit_provenance.to_dict(),
            "unit_provenance_trajectory": result.unit_provenance_traj,
            "user_reference_baseline": result.user_baseline.to_dict(),
            "contact_calibration": result.contact_profile.to_dict(),
            "slice_coordinate_mode": result.frame_results[0].summary_card["slice_coordinate_mode"],
            "pbc_note": pbc_note,
            "stage0_integrity_report": result.topology.integrity_report.to_dict(),
            "summary_card_initial": first_card,
            "summary_card_final": last_card,
            "summary_card_peak": peak_summary,
            "reference_window_diagnostics": (
                result.ref_window_diagnostics.to_dict() if result.ref_window_diagnostics else None
            ),
            "event_testing_provenance": result.event_provenance,
            "events_lateral": [e.to_dict() for e in result.lateral_events],
            "events_longitudinal": [e.to_dict() for e in result.longitudinal_events],
            "warnings": all_warnings,
        }
    )


def write_outputs(
    result: AnalysisResult,
    out_dir: str | Path,
    *,
    make_plots: bool = False,
    export_chimerax: bool = False,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
    chimerax_snapshot_coords_nm: Optional[np.ndarray] = None,
) -> dict[str, str]:
    """Write Layer 1-3 JSON/CSV outputs, optional 6 plots, and optional ChimeraX 3D layers."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    # Layer 1 JSONs
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(result.summary_dict, indent=2, ensure_ascii=False), encoding="utf-8")
    files["summary_json"] = str(summary_path)

    integ_path = out / "integrity_report.json"
    integ_path.write_text(
        json.dumps(_json_clean(result.topology.integrity_report.to_dict()), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    files["integrity_json"] = str(integ_path)

    # Layer 2 timeseries.csv
    ts_rows = []
    for fr, gr in zip(result.frame_results, result.graph_results):
        row = dict(fr.summary_card)
        row.update(gr.counts_dict())
        row["resolution_type"] = result.contact_profile.resolution_type
        row["calibration_profile"] = result.contact_profile.calibration_profile
        ts_rows.append(row)
    ts_path = out / "timeseries.csv"
    _write_csv(ts_path, ts_rows)
    files["timeseries_csv"] = str(ts_path)

    # Layer 3 per_pf.csv
    pf_rows = []
    for fr in result.frame_results:
        for pm in fr.pf_metrics:
            pf_rows.append(
                {
                    "frame_idx": fr.frame_idx,
                    "time_ns": fr.time_ns,
                    "pf_id": pm["pf_id"],
                    "slot_idx": pm["slot_idx"],
                    "n_monomers": pm["n_monomers"],
                    "has_internal_vacancy": pm["has_internal_vacancy"],
                    "line_rmse_nm": pm["line_rmse_nm"],
                    "theta_total_deg": pm["theta_total_deg"],
                    "theta_rad_deg": pm["theta_rad_deg"],
                    "theta_tan_deg": pm["theta_tan_deg"],
                    "delta_theta_tan_deg": pm["delta_theta_tan_deg"],
                    "theta_tip_deg": pm["theta_tip_deg"],
                    "beta_dimer_rad_mean_deg": pm["beta_dimer_rad_mean_deg"],
                    "beta_dimer_rad_max_deg": pm["beta_dimer_rad_max_deg"],
                    "beta_dimer_tan_mean_deg": pm["beta_dimer_tan_mean_deg"],
                    "menger_kappa_mean_nm_inv": pm["menger_kappa_mean_nm_inv"],
                    "radius_mean_nm": pm["radius_mean_nm"],
                    "radius_plus_end_nm": pm["radius_plus_end_nm"],
                    **{key: pm.get(key) for key in ("theta_tip_tan_deg", "theta_tip_chord_deg", "s_phi_plus_end_nm", "delta_s_phi_plus_nm", "kappa_mean_nm_inv", "kappa_max_nm_inv", "curve_fit_rmse_nm", "curve_edf", "curve_cutoff_nm", "curve_kink_warning")},
                }
            )
    pf_path = out / "per_pf.csv"
    _write_csv(pf_path, pf_rows)
    files["per_pf_csv"] = str(pf_path)

    # Layer 3 per_interface.csv (pair-level rows with Q & Z_Q provenance)
    ifc_rows = []
    cp = result.contact_profile
    for fr in result.frame_results:
        for im in fr.interface_metrics:
            for p in im["pairs"]:
                ifc_rows.append(
                    {
                        "frame_idx": fr.frame_idx,
                        "time_ns": fr.time_ns,
                        "interface_id": im["interface_id"],
                        "pf_i": im["pf_i"],
                        "pf_j": im["pf_j"],
                        "kind": im["kind"],
                        "lattice_kind": im["lattice_kind"],
                        "S_e_nm_inv3": im.get("S_e_nm_inv3"),
                        "ILR_pct": im.get("ILR_pct"),
                        "local_ILR_pct": p.get("local_ILR_pct"),
                        "axial_rank": p["axial_rank"],
                        "axial_position_nm": p.get("axial_position_nm"),
                        "monomer_i": p["monomer_i"],
                        "monomer_j": p["monomer_j"],
                        "pair_type": p["pair_type"],
                        "d_perp_nm": p["d_perp_nm"],
                        "d_3d_nm": p["d_3d_nm"],
                        "d_phi_nm": p["d_phi_nm"],
                        "d_r_nm": p["d_r_nm"],
                        "delta_d_perp_nm": p["delta_d_perp_nm"],
                        "Q_lat": p["Q_lat"],
                        "Q_lat_hard": p["Q_lat_hard"],
                        "delta_Q_lat": p["delta_Q_lat"],
                        "Z_Q_lat": p["Z_Q_lat"],
                        "n_native_contacts": p["n_native_contacts"],
                        "state": p["state"],
                        "resolution_type": cp.resolution_type,
                        "contact_definition": cp.contact_definition,
                        "native_contact_cutoff": cp.native_contact_cutoff,
                        "beta_Q": cp.beta_Q,
                        "lambda_Q": cp.lambda_Q,
                        "calibration_profile": cp.calibration_profile,
                        "alpha_ij_plus_deg": im.get("alpha_ij_plus_deg"),
                        "alpha_ij_max_deg": im.get("alpha_ij_max_deg"),
                    }
                )
    ifc_path = out / "per_interface.csv"
    _write_csv(ifc_path, ifc_rows)
    files["per_interface_csv"] = str(ifc_path)

    # Layer 3 per_slice.csv
    sl_rows = []
    for fr in result.frame_results:
        for sm in fr.slice_metrics:
            sl_rows.append(
                {
                    "frame_idx": fr.frame_idx,
                    "time_ns": fr.time_ns,
                    "s_nm": sm["s_nm"],
                    "z_nm": sm.get("z_nm", sm["s_nm"]),
                    "slice_coordinate_mode": sm["slice_coordinate_mode"],
                    "n_points": sm["n_points"],
                    "r_mean_nm": sm.get("r_mean_nm"),
                    "valid_ellipse": sm["valid_ellipse"],
                    "azimuthal_coverage_deg": sm["azimuthal_coverage_deg"],
                    "a_nm": sm["a_nm"],
                    "b_nm": sm["b_nm"],
                    "ellipse_angle_deg": sm.get("ellipse_angle_deg"),
                    "e_memet": sm["e_memet"],
                    "eta": sm["eta"],
                    "flattening": sm["flattening"],
                    "arc_radius_ratio": sm["arc_radius_ratio"],
                    "shape_note": sm["shape_note"],
                    "center_x_nm": sm["center_nm"][0],
                    "center_y_nm": sm["center_nm"][1],
                    "center_z_nm": sm["center_nm"][2],
                    "tangent_x": sm["tangent_unit"][0],
                    "tangent_y": sm["tangent_unit"][1],
                    "tangent_z": sm["tangent_unit"][2],
                }
            )
    sl_path = out / "per_slice.csv"
    _write_csv(sl_path, sl_rows)
    files["per_slice_csv"] = str(sl_path)

    # Layer 3 graph_components.csv
    g_rows = []
    for gr in result.graph_results:
        for c in gr.components:
            if c.kind == "main_lattice":
                continue
            g_rows.append(
                {
                    "frame_idx": gr.frame_idx,
                    "time_ns": gr.time_ns,
                    "component_id": c.component_id,
                    "kind": c.kind,
                    "size": c.size,
                    "is_persistent_detached": c.is_persistent_detached,
                    "nodes": ";".join(str(x) for x in c.nodes),
                }
            )
    g_path = out / "graph_components.csv"
    _write_csv(g_path, g_rows)
    files["graph_components_csv"] = str(g_path)

    # Layer 1 events.csv
    ev_rows = [e.to_dict() for e in (result.lateral_events + result.longitudinal_events)]
    ev_path = out / "events.csv"
    _write_csv(ev_path, ev_rows)
    files["events_csv"] = str(ev_path)

    if make_plots:
        from .plotting import generate_all_plots

        plot_files = generate_all_plots(result, out / "figures", lang=lang, vector_fmt=vector_fmt)
        files.update(plot_files)

    if export_chimerax:
        from .chimerax_export import export_chimerax_overlay

        cx_files = export_chimerax_overlay(
            result,
            out / "chimerax",
            frame_position=-1,
            snapshot_coords_nm=chimerax_snapshot_coords_nm,
        )
        files.update(cx_files)

    result.output_files = files
    return files


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {
                k: ("" if (isinstance(v, float) and not np.isfinite(v)) else v)
                for k, v in row.items()
            }
            writer.writerow(clean)


def analyze_static(
    structure_path: str | Path,
    *,
    ref_path: Optional[str | Path] = None,
    length_unit: str = "auto",
    ref_length_unit: str = "auto",
    selection_mode: Literal["full", "core", "auto_trim_ctt"] = "full",
    core_alpha_range: tuple[int, int] = (1, 430),
    core_beta_range: tuple[int, int] = (1, 426),
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
    contact_profile: Optional[ContactCalibrationProfile] = None,
    curve_cutoff_nm: Optional[float] = None,
    baseline_metadata_overrides: Optional[dict] = None,
    out_dir: Optional[str | Path] = None,
    make_plots: bool = False,
    export_chimerax: bool = False,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> AnalysisResult:
    """Analyze a single static PDB / mmCIF / GRO microtubule structure (optionally vs `--ref`)."""
    struct = load_structure(
        structure_path,
        length_unit=length_unit,
        selection_mode=selection_mode,
        core_alpha_range=core_alpha_range,
        core_beta_range=core_beta_range,
    )
    ref_struct = None
    if ref_path is not None:
        ref_struct = load_structure(
            ref_path,
            length_unit=ref_length_unit,
            selection_mode=selection_mode,
            core_alpha_range=core_alpha_range,
            core_beta_range=core_beta_range,
        )
    res = _analyze_static_structure(
        struct, ref_struct=ref_struct, slice_mode=slice_mode,
        contact_profile=contact_profile, curve_cutoff_nm=curve_cutoff_nm, baseline_metadata_overrides=baseline_metadata_overrides,
    )
    if out_dir is not None:
        write_outputs(
            res,
            out_dir,
            make_plots=make_plots,
            export_chimerax=export_chimerax,
            lang=lang,
            vector_fmt=vector_fmt,
        )
    return res


def _analyze_static_structure(
    struct: StructureTopology,
    *,
    ref_struct: Optional[StructureTopology] = None,
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
    contact_profile: Optional[ContactCalibrationProfile] = None,
    curve_cutoff_nm: Optional[float] = None,
    baseline_metadata_overrides: Optional[dict] = None,
) -> AnalysisResult:
    prof = contact_profile or default_contact_profile(struct.resolution)
    if ref_struct is not None:
        ref_orig_coords_nm = ref_struct.coords_nm
        ref_struct = reference_for_target(struct, ref_struct)
        ref_centroids = compute_monomer_centroids(ref_struct)
        sub_types = [m.subunit_type for m in ref_struct.monomers]
        mon_labels = [m.segid or m.chain_id or m.label for m in ref_struct.monomers]
        topo = analyze_stage0_topology(
            ref_centroids, sub_types, monomer_labels=mon_labels,
            monomer_polarity_vectors=compute_monomer_polarity_vectors(ref_struct),
        )
        user_bl = build_user_reference_baseline(
            topo,
            ref_struct,
            reference_source="external_user_ref",
            metadata_overrides=baseline_metadata_overrides,
        )
        contact_bank = build_native_contact_bank(ref_struct, topo, prof)
        target_centroids = compute_monomer_centroids(struct)
        axis_mode: Literal["anchored", "per_frame"] = "per_frame"
        crr_baseline = (
            Retention(ref_struct, topo).compute_baseline(topo, ref_orig_coords_nm) or None
            if struct.resolution == "CG"
            else None
        )
    else:
        target_centroids = compute_monomer_centroids(struct)
        sub_types = [m.subunit_type for m in struct.monomers]
        mon_labels = [m.segid or m.chain_id or m.label for m in struct.monomers]
        topo = analyze_stage0_topology(
            target_centroids, sub_types, monomer_labels=mon_labels,
            monomer_polarity_vectors=compute_monomer_polarity_vectors(struct),
        )
        user_bl = build_user_reference_baseline(
            topo,
            struct,
            reference_source="self_structure_only",
            metadata_overrides=baseline_metadata_overrides,
        )
        contact_bank = None
        axis_mode = "anchored"
        crr_baseline = None

    return _analyze_static_frame(
        struct, topo, user_bl, prof, contact_bank,
        target_centroids=target_centroids, core_anchors=core_anchor_from_topology(topo),
        axis_mode=axis_mode, slice_mode=slice_mode, curve_cutoff_nm=curve_cutoff_nm,
        crr_baseline=crr_baseline,
    )


def _analyze_static_frame(
    struct: StructureTopology,
    topo: MicrotubuleTopology,
    user_bl: UserReferenceBaseline,
    prof: ContactCalibrationProfile,
    contact_bank: Optional[NativeContactBank],
    *,
    target_centroids: np.ndarray,
    core_anchors: set[int],
    axis_mode: Literal["anchored", "per_frame"],
    slice_mode: Literal["local_ptf", "global_z"],
    frame_idx: int = 0,
    time_ns: float = 0.0,
    curve_cutoff_nm: Optional[float] = None,
    zigzag_offset_nm: Optional[np.ndarray] = None,
    crr_baseline: Optional[dict] = None,
    crr_groups: Optional[list[np.ndarray]] = None,
    crr_coords_nm: Optional[np.ndarray] = None,
) -> AnalysisResult:
    fr = evaluate_frame_geometry(
        frame_idx=frame_idx,
        time_ns=time_ns,
        centroids_nm=target_centroids,
        full_coords_nm=struct.coords_nm,
        topology=topo,
        user_baseline=user_bl,
        contact_bank=contact_bank,
        contact_profile=prof,
        monomer_atom_indices=[m.atom_indices for m in struct.monomers],
        axis_mode=axis_mode,
        slice_mode=slice_mode,
        curve_cutoff_nm=curve_cutoff_nm,
        zigzag_offset_nm=zigzag_offset_nm,
    )
    if crr_baseline:
        Retention(struct, topo, crr_groups, baseline=crr_baseline).add(
            fr, struct.coords_nm if crr_coords_nm is None else crr_coords_nm
        )

    graph_engine = DynamicConnectivityAnalyzer(
        len(struct.monomers),
        [m.subunit_type for m in struct.monomers],
        core_anchor_nodes=core_anchors,
        min_persistence_frames=1,
    )
    gr = graph_engine.evaluate_frame(fr, apply_persistence=False)

    res = AnalysisResult(
        mode="static",
        structure=struct,
        topology=topo,
        user_baseline=user_bl,
        contact_profile=prof,
        frame_results=[fr],
        graph_results=[gr],
        final_coords_nm=struct.coords_nm,
    )
    res.summary_dict = _compose_summary(res)
    return res


def analyze_trajectory(
    top_path: str | Path,
    traj_path: str | Path,
    *,
    ref_path: Optional[str | Path] = None,
    timeline_path: Optional[str | Path] = None,
    top_length_unit: str = "auto",
    traj_length_unit: str = "auto",
    traj_metadata_unit: Optional[str] = None,
    ref_frame: int = 0,
    ref_window: Optional[tuple[float, float] | str] = None,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1,
    frame_indices: Optional[Sequence[int]] = None,
    dt_ns_fallback: float = 0.1,
    selection_mode: Literal["full", "core", "auto_trim_ctt"] = "full",
    core_alpha_range: tuple[int, int] = (1, 430),
    core_beta_range: tuple[int, int] = (1, 426),
    axis_mode: Literal["anchored", "per_frame"] = "anchored",
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
    contact_profile: Optional[ContactCalibrationProfile] = None,
    curve_cutoff_nm: Optional[float] = None,
    baseline_metadata_overrides: Optional[dict] = None,
    min_persistence_ns: float = 1.0,
    fdr_alpha: float = 0.05,
    out_dir: Optional[str | Path] = None,
    make_plots: bool = False,
    export_chimerax: bool = False,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> AnalysisResult:
    """Analyze an MD trajectory (DCD / XTC) with full v6.1 provenance, dynamic graph & event stats."""
    struct = load_structure(
        top_path,
        length_unit=top_length_unit,
        selection_mode=selection_mode,
        core_alpha_range=core_alpha_range,
        core_beta_range=core_beta_range,
    )
    reader = open_trajectory(
        top_path,
        traj_path,
        length_unit=traj_length_unit,
        metadata_unit=traj_metadata_unit,
    )
    if reader.n_atoms != struct.n_atoms:
        raise ValueError(
            f"Atom count mismatch: topology {top_path} has {struct.n_atoms} atoms, "
            f"trajectory {traj_path} has {reader.n_atoms} atoms."
        )

    prof = contact_profile or default_contact_profile(struct.resolution)
    sub_types = [m.subunit_type for m in struct.monomers]

    # Build reference topology, baseline & native contact bank
    if ref_path is not None:
        ref_struct = load_structure(
            ref_path,
            length_unit=top_length_unit,
            selection_mode=selection_mode,
            core_alpha_range=core_alpha_range,
            core_beta_range=core_beta_range,
        )
        ref_struct = reference_for_target(struct, ref_struct)
        ref_coords_nm = ref_struct.coords_nm
        ref_centroids = compute_monomer_centroids(ref_struct)
        ref_labels = [m.segid or m.chain_id or m.label for m in ref_struct.monomers]
        topo = analyze_stage0_topology(
            ref_centroids, [m.subunit_type for m in ref_struct.monomers], monomer_labels=ref_labels,
            monomer_polarity_vectors=compute_monomer_polarity_vectors(ref_struct),
        )
        user_bl = build_user_reference_baseline(
            topo,
            ref_struct,
            reference_source="external_user_ref",
            metadata_overrides=baseline_metadata_overrides,
        )
        contact_bank = build_native_contact_bank(ref_struct, topo, prof, ref_coords_nm=ref_coords_nm)
    else:
        ref_coords_nm = reader.read_frame_nm(ref_frame)
        ref_centroids = compute_monomer_centroids(struct, coords_nm=ref_coords_nm)
        mon_labels = [m.segid or m.chain_id or m.label for m in struct.monomers]
        topo = analyze_stage0_topology(
            ref_centroids, sub_types, monomer_labels=mon_labels,
            monomer_polarity_vectors=compute_monomer_polarity_vectors(struct, coords_nm=ref_coords_nm),
        )
        user_bl = build_user_reference_baseline(
            topo,
            struct,
            reference_source="trajectory_ref_frame",
            metadata_overrides=baseline_metadata_overrides,
        )
        contact_bank = build_native_contact_bank(struct, topo, prof, ref_coords_nm=ref_coords_nm)

    zigzag_offset_nm = calibrate_lattice_zigzag(topo, ref_centroids)

    # Optional external timeline table
    timeline_arr = load_timeline_ns(timeline_path, reader.n_frames) if timeline_path is not None else None
    if timeline_arr is None and (not np.isfinite(dt_ns_fallback) or dt_ns_fallback <= 0):
        raise ValueError("The frame interval must be finite and positive when no timeline is supplied.")

    mon_bb_indices = [m.atom_indices for m in struct.monomers]
    retention = Retention(struct, topo)
    frame_results: list[FrameGeometryResult] = []
    for fi, coords_nm in reader.iter_frames_nm(
        start=start, stop=stop, stride=stride, frame_indices=frame_indices
    ):
        if timeline_arr is not None:
            t_ns = float(timeline_arr[fi])
        else:
            t_ns = float(fi * dt_ns_fallback)
        cents = compute_monomer_centroids(struct, coords_nm=coords_nm)
        fr = evaluate_frame_geometry(
            frame_idx=fi,
            time_ns=t_ns,
            centroids_nm=cents,
            full_coords_nm=coords_nm,
            topology=topo,
            user_baseline=user_bl,
            contact_bank=contact_bank,
            contact_profile=prof,
            monomer_atom_indices=mon_bb_indices,
            axis_mode=axis_mode,
            slice_mode=slice_mode,
            curve_cutoff_nm=curve_cutoff_nm,
            zigzag_offset_nm=zigzag_offset_nm,
        )
        retention.add(fr, coords_nm, getattr(reader, "box_nm", None))
        frame_results.append(fr)

    if not frame_results:
        raise ValueError(
            f"No trajectory frames selected from {reader.n_frames} frames "
            f"(start={start}, stop={stop}, stride={stride})."
        )
    res = _summarize_trajectory(
        struct, topo, user_bl, prof, frame_results,
        final_coords_nm=coords_nm,
        unit_provenance_traj=reader.unit_provenance.to_dict(),
        ref_window=ref_window, min_persistence_ns=min_persistence_ns, fdr_alpha=fdr_alpha,
    )
    if out_dir is not None:
        write_outputs(
            res,
            out_dir,
            make_plots=make_plots,
            export_chimerax=export_chimerax,
            lang=lang,
            vector_fmt=vector_fmt,
        )
    return res


def _summarize_trajectory(
    struct: StructureTopology,
    topo: MicrotubuleTopology,
    user_bl: UserReferenceBaseline,
    prof: ContactCalibrationProfile,
    frame_results: list[FrameGeometryResult],
    *,
    final_coords_nm: np.ndarray,
    unit_provenance_traj: dict,
    ref_window: Optional[tuple[float, float] | str],
    min_persistence_ns: float,
    fdr_alpha: float,
) -> AnalysisResult:
    """Apply the same calibration, event detection and graph analysis to every trajectory source."""
    times_ns = np.asarray([fr.time_ns for fr in frame_results], dtype=np.float64)
    ref_s, ref_e, ref_warn = _parse_ref_window(ref_window, times_ns)

    # Calibrate reference_Q_mean & reference_Q_std ONLY when an explicit reference window was supplied
    if ref_s is not None and ref_e is not None:
        if prof.reference_Q_mean is None or prof.reference_Q_std is None:
            ref_q_lat = [
                p["Q_lat"]
                for fr in frame_results[ref_s:ref_e]
                for im in fr.interface_metrics
                if im["kind"] == "native_interface"
                for p in im["pairs"]
                if np.isfinite(p["Q_lat"])
            ]
            if ref_q_lat:
                prof.reference_Q_mean = float(np.mean(ref_q_lat))
                prof.reference_Q_std = float(np.std(ref_q_lat, ddof=1)) if len(ref_q_lat) > 1 else 0.0
                prof.calibration_profile = f"{prof.contact_definition}_ref_window_calibrated"
        if prof.reference_Q_long_mean is None or prof.reference_Q_long_std is None:
            ref_q_long = [
                lp["Q_long"]
                for fr in frame_results[ref_s:ref_e]
                for lp in fr.longitudinal_metrics
                if lp["kind"] == "inter-dimer" and np.isfinite(lp["Q_long"])
            ]
            if ref_q_long:
                prof.reference_Q_long_mean = float(np.mean(ref_q_long))
                prof.reference_Q_long_std = float(np.std(ref_q_long, ddof=1)) if len(ref_q_long) > 1 else 0.0

        # Back-populate delta_Q and Z_Q across all frames cleanly
        for fr in frame_results:
            for im in fr.interface_metrics:
                for p in im["pairs"]:
                    if np.isfinite(p["Q_lat"]):
                        if prof.reference_Q_mean is not None:
                            p["delta_Q_lat"] = float(p["Q_lat"] - prof.reference_Q_mean)
                        p["Z_Q_lat"] = prof.standardize_q(p["Q_lat"], kind="lateral")
            q_m = fr.summary_card["Q_lat_mean"]
            if np.isfinite(q_m):
                fr.summary_card["Z_Q_lat_mean"] = prof.standardize_q(q_m, kind="lateral")

    # Event detection: Lateral interface family
    native_ifcs = [ifc for ifc in topo.interfaces if ifc.kind == "native_interface"]
    n_f = len(frame_results)
    lat_ids = [ifc.interface_id for ifc in native_ifcs]
    lat_kinds = [ifc.lattice_kind for ifc in native_ifcs]
    lat_dd = np.full((len(native_ifcs), n_f), np.nan, dtype=np.float64)
    lat_q = np.full((len(native_ifcs), n_f), np.nan, dtype=np.float64)
    lat_sep_cnt = np.zeros((len(native_ifcs), n_f), dtype=np.int64)

    for fi, fr in enumerate(frame_results):
        im_map = {im["interface_id"]: im for im in fr.interface_metrics}
        for ei, iid in enumerate(lat_ids):
            im = im_map[iid]
            lat_dd[ei, fi] = im["delta_d_perp_max_nm"]
            lat_q[ei, fi] = im["Q_lat_min"]
            lat_sep_cnt[ei, fi] = im["n_separated_pairs"]

    lat_events, ref_diag, lat_prov = detect_separation_events(
        family="lateral_interface",
        entity_ids=lat_ids,
        lattice_kinds=lat_kinds,
        neighbor_map=_build_interface_neighbors(topo),
        delta_d_matrix=lat_dd,
        q_matrix=lat_q,
        sep_pairs_matrix=lat_sep_cnt,
        times_ns=times_ns,
        ref_start_idx=ref_s,
        ref_end_idx=ref_e,
        delta_warn_nm=prof.lateral_warning_delta_nm,
        delta_sep_nm=prof.lateral_sep_delta_nm,
        q_sep=prof.lateral_Q_sep,
        fdr_alpha=fdr_alpha,
        min_persistence_ns=min_persistence_ns,
    )
    if ref_warn and ref_diag is not None:
        ref_diag.warnings.insert(0, ref_warn)

    # Event detection: Longitudinal inter-dimer family
    inter_lps = [lp for lp in topo.longitudinal_pairs if lp.kind == "inter-dimer"]
    long_events: list[DetectedEvent] = []
    long_prov: dict = {"family": "longitudinal_inter_dimer", "n_total_tests": 0}
    if inter_lps:
        long_ids = [f"PF{lp.pf_id:02d}:{lp.monomer_minus}-{lp.monomer_plus}" for lp in inter_lps]
        long_kinds = ["inter-dimer"] * len(inter_lps)
        long_dd = np.full((len(inter_lps), n_f), np.nan, dtype=np.float64)
        long_q = np.full((len(inter_lps), n_f), np.nan, dtype=np.float64)
        for fi, fr in enumerate(frame_results):
            lp_map = {(lp["monomer_minus"], lp["monomer_plus"]): lp for lp in fr.longitudinal_metrics}
            for ei, lp in enumerate(inter_lps):
                rec = lp_map[(lp.monomer_minus, lp.monomer_plus)]
                long_dd[ei, fi] = rec["delta_d_ax_nm"]
                long_q[ei, fi] = rec["Q_long"]
        long_events, _, long_prov = detect_separation_events(
            family="longitudinal_inter_dimer",
            entity_ids=long_ids,
            lattice_kinds=long_kinds,
            neighbor_map={},
            delta_d_matrix=long_dd,
            q_matrix=long_q,
            sep_pairs_matrix=None,
            times_ns=times_ns,
            ref_start_idx=ref_s,
            ref_end_idx=ref_e,
            delta_warn_nm=prof.long_warning_delta_nm,
            delta_sep_nm=prof.long_sep_delta_nm,
            q_sep=prof.long_Q_sep,
            fdr_alpha=fdr_alpha,
            min_persistence_ns=min_persistence_ns,
        )

    # Dynamic connectivity graph G(t) with persistence matching event gate
    graph_results = trajectory_graph_results(
        struct, topo, frame_results, ref_diag, min_persistence_ns=min_persistence_ns
    )

    res = AnalysisResult(
        mode="trajectory",
        structure=struct,
        topology=topo,
        user_baseline=user_bl,
        contact_profile=prof,
        frame_results=frame_results,
        graph_results=graph_results,
        lateral_events=lat_events,
        longitudinal_events=long_events,
        ref_window_diagnostics=ref_diag,
        event_provenance={"lateral": lat_prov, "longitudinal": long_prov},
        unit_provenance_traj=unit_provenance_traj,
        final_coords_nm=final_coords_nm,
    )
    res.summary_dict = _compose_summary(res)
    return res
