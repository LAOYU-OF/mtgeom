"""ChimeraX command, cached live-trajectory adapter, and full-trajectory exporter for `mtgeom` v6.1."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Optional
import weakref
import numpy as np

from . import _ensure_mtgeom_importable

_ensure_mtgeom_importable()

from mtgeom.baselines import build_user_reference_baseline, default_contact_profile
from mtgeom.chimerax_export import (
    PF_LABEL_HEIGHT_A,
    PF_LABEL_OFFSET_A,
    export_chimerax_overlay,
    protofilament_labels,
)
from mtgeom.events import detect_separation_events
from mtgeom.geometry import build_native_contact_bank, evaluate_frame_geometry
from mtgeom.graph import DynamicConnectivityAnalyzer, core_anchor_from_topology
from mtgeom.io_readers import (
    MonomerRecord,
    StructureTopology,
    _apply_core_selection,
    infer_subunit_type,
    load_structure,
    load_timeline_ns,
    reference_for_target,
)
from mtgeom.pipeline import AnalysisResult, _compose_summary, _parse_ref_window, trajectory_graph_results, write_outputs
from mtgeom.topology import analyze_stage0_topology, compute_monomer_centroids
from mtgeom.units import UnitProvenance


@dataclass
class _CachedRefState:
    bb_indices_global: np.ndarray
    template_struct: StructureTopology
    topology: object
    user_baseline: object
    contact_bank: object
    contact_profile: object
    sub_types: list[str]
    core_anchors: set[int]
    has_ref: bool


# Session-lifetime cache keyed by (model_id, ref_model_id, selection_mode, cutoff, num_coordsets)
_REF_CACHE: dict[tuple, _CachedRefState] = {}


def clear_ref_cache() -> None:
    _REF_CACHE.clear()


def _extract_backbone_and_topology(
    model,
    *,
    selection_mode: str = "core",
    coordset_id: Optional[int] = None,
) -> tuple[np.ndarray, StructureTopology]:
    """Extract backbone global atom indices and a `StructureTopology` (nm) from a ChimeraX Structure."""
    atoms = model.atoms
    names = atoms.names
    bb_mask = names == "BB"
    if bool(np.any(bb_mask)):
        bb_name = "BB"
        resolution = "CG"
    else:
        bb_mask = names == "CA"
        bb_name = "CA"
        resolution = "AA"

    bb_indices_global = np.nonzero(bb_mask)[0]
    bb_atoms = atoms[bb_mask]
    if coordset_id is not None and getattr(model, "num_coordsets", 1) > 1:
        cs = model.coordset(coordset_id)
        coords_a = np.asarray(cs.xyzs, dtype=np.float64)[bb_indices_global]
    else:
        coords_a = np.asarray(bb_atoms.coords, dtype=np.float64)
    coords_nm = coords_a * 0.1

    monomers: list[MonomerRecord] = []
    # Split monomers on chain change OR residue-number reset (essential for Martini PDBs sharing chain 'A'/'B').
    groups: list[tuple[str, list[int], list[int], list[str]]] = []
    cur_chain = ""
    cur_idx: list[int] = []
    cur_resids: list[int] = []
    cur_resnames: list[str] = []
    prev_chain: Optional[str] = None
    prev_resid: Optional[int] = None

    for local_i, atom in enumerate(bb_atoms):
        res = atom.residue
        cid = str(res.chain_id)
        rnum = int(res.number)
        rname = str(res.name)
        if cur_idx and (cid != prev_chain or (prev_resid is not None and rnum < prev_resid - 50)):
            groups.append((cur_chain, cur_idx, cur_resids, cur_resnames))
            cur_idx, cur_resids, cur_resnames = [], [], []
        cur_chain = cid
        cur_idx.append(local_i)
        cur_resids.append(rnum)
        cur_resnames.append(rname)
        prev_chain = cid
        prev_resid = rnum
    if cur_idx:
        groups.append((cur_chain, cur_idx, cur_resids, cur_resnames))

    for cid, bb_indices, resids, resnames in groups:
        if len(bb_indices) < 100:
            continue
        sub_type, sub_src = infer_subunit_type(resnames, "", cid, len(bb_indices))
        idx_arr = np.array(bb_indices, dtype=np.int64)
        res_arr = np.array(resids, dtype=np.int64)
        sel_mask, _sel_info = _apply_core_selection(
            coords_nm,
            idx_arr,
            res_arr,
            sub_type,
            selection_mode=selection_mode,  # type: ignore[arg-type]
        )
        monomers.append(
            MonomerRecord(
                monomer_idx=len(monomers),
                label=f"{cid}_{len(monomers) + 1:02d}",
                chain_id=cid,
                segid="",
                subunit_type=sub_type,
                subunit_id_source=sub_src,
                atom_indices=idx_arr,
                resids=res_arr,
                resnames=resnames,
                all_backbone_count=len(bb_indices),
                selected_mask=sel_mask,
            )
        )

    struct = StructureTopology(
        n_atoms=len(bb_atoms),
        resolution=resolution,
        backbone_atom_name=bb_name,
        coords_nm=coords_nm,
        monomers=monomers,
        unit_provenance=UnitProvenance(
            input_format="chimerax_model",
            source_length_unit="A",
            internal_length_unit="nm",
            unit_scale_factor=0.1,
            unit_source="chimerax_internal_angstrom",
            auto_detected=True,
        ),
        source_path=str(getattr(model, "filename", model.name)),
        selection_mode=selection_mode,
    )
    return bb_indices_global, struct


def structure_from_chimerax_model(
    model,
    *,
    selection_mode: str = "core",
    coordset_id: Optional[int] = None,
) -> StructureTopology:
    """Extract a `StructureTopology` (nm) directly from an open ChimeraX Structure (Å)."""
    _, struct = _extract_backbone_and_topology(
        model, selection_mode=selection_mode, coordset_id=coordset_id
    )
    return struct


def _with_file_segment_ids(struct: StructureTopology) -> StructureTopology:
    """Recover PDB segment IDs that ChimeraX does not expose on residues."""
    path = Path(struct.source_path)
    if path.suffix.lower() != ".pdb" or not path.is_file():
        return struct
    if len({m.chain_id for m in struct.monomers}) == len(struct.monomers):
        return struct
    source = load_structure(path)
    if source.resolution != struct.resolution or len(source.monomers) != len(struct.monomers):
        return struct
    pairs = list(zip(struct.monomers, source.monomers))
    if not all(
        np.array_equal(current.resids, saved.resids) and current.resnames == saved.resnames
        for current, saved in pairs
    ):
        return struct
    return replace(struct, monomers=[replace(current, segid=saved.segid) for current, saved in pairs])


def _get_or_build_ref_state(
    model,
    *,
    ref_model=None,
    selection_mode: str = "core",
    cg_cutoff: float = 1.10,
    aa_cutoff: float = 0.80,
    use_cache: bool = True,
) -> _CachedRefState:
    num_cs = int(getattr(model, "num_coordsets", 1))
    ref_key = weakref.ref(ref_model) if ref_model is not None and ref_model is not model else None
    cache_key = (
        weakref.ref(model),
        ref_key,
        selection_mode,
        round(float(cg_cutoff), 4),
        round(float(aa_cutoff), 4),
        num_cs,
    )
    if use_cache and cache_key in _REF_CACHE:
        return _REF_CACHE[cache_key]

    cs_ids = list(model.coordset_ids) if num_cs > 1 else []
    first_cs_id = cs_ids[0] if cs_ids else None
    bb_idx, tmpl_struct = _extract_backbone_and_topology(
        model, selection_mode=selection_mode, coordset_id=first_cs_id
    )
    cutoff = cg_cutoff if tmpl_struct.resolution == "CG" else aa_cutoff
    prof = default_contact_profile(tmpl_struct.resolution, native_contact_cutoff=cutoff)

    if ref_model is not None and ref_model is not model:
        tmpl_struct = _with_file_segment_ids(tmpl_struct)
        ref_struct = _with_file_segment_ids(structure_from_chimerax_model(ref_model, selection_mode=selection_mode))
        ref_struct = reference_for_target(tmpl_struct, ref_struct)
        ref_cents = compute_monomer_centroids(ref_struct)
        sub_types = [m.subunit_type for m in ref_struct.monomers]
        ref_labels = [m.segid or m.chain_id or m.label for m in ref_struct.monomers]
        topo = analyze_stage0_topology(ref_cents, sub_types, monomer_labels=ref_labels)
        bl = build_user_reference_baseline(topo, ref_struct, reference_source="external_user_ref")
        contact_bank = build_native_contact_bank(ref_struct, topo, prof)
        has_ref = True
    elif num_cs > 1:
        tmpl_struct = _with_file_segment_ids(tmpl_struct)
        ref_cents = compute_monomer_centroids(tmpl_struct)
        sub_types = [m.subunit_type for m in tmpl_struct.monomers]
        mon_labels = [m.segid or m.chain_id or m.label for m in tmpl_struct.monomers]
        topo = analyze_stage0_topology(ref_cents, sub_types, monomer_labels=mon_labels)
        bl = build_user_reference_baseline(topo, tmpl_struct, reference_source="trajectory_ref_frame")
        contact_bank = build_native_contact_bank(tmpl_struct, topo, prof)
        has_ref = True
    else:
        tmpl_struct = _with_file_segment_ids(tmpl_struct)
        ref_cents = compute_monomer_centroids(tmpl_struct)
        sub_types = [m.subunit_type for m in tmpl_struct.monomers]
        mon_labels = [m.segid or m.chain_id or m.label for m in tmpl_struct.monomers]
        topo = analyze_stage0_topology(ref_cents, sub_types, monomer_labels=mon_labels)
        bl = build_user_reference_baseline(topo, tmpl_struct, reference_source="self_structure_only")
        contact_bank = None
        has_ref = False

    state = _CachedRefState(
        bb_indices_global=bb_idx,
        template_struct=tmpl_struct,
        topology=topo,
        user_baseline=bl,
        contact_bank=contact_bank,
        contact_profile=prof,
        sub_types=sub_types,
        core_anchors=core_anchor_from_topology(topo),
        has_ref=has_ref,
    )
    if use_cache:
        # Bound cache size cleanly
        if len(_REF_CACHE) > 8:
            _REF_CACHE.clear()
        _REF_CACHE[cache_key] = state
    return state


def analyze_chimerax_structure(
    struct: StructureTopology,
    *,
    ref_struct: Optional[StructureTopology] = None,
    slice_mode: str = "local_ptf",
    native_contact_cutoff: Optional[float] = None,
) -> AnalysisResult:
    """Run the exact same v6.1 core pipeline used by CLI/API on a ChimeraX-extracted topology."""
    sub_types = [m.subunit_type for m in struct.monomers]
    prof = default_contact_profile(
        struct.resolution,
        native_contact_cutoff=native_contact_cutoff,
    )

    if ref_struct is not None:
        ref_struct = reference_for_target(struct, ref_struct)
        ref_cents = compute_monomer_centroids(ref_struct)
        ref_labels = [m.segid or m.chain_id or m.label for m in ref_struct.monomers]
        topo = analyze_stage0_topology(
            ref_cents, [m.subunit_type for m in ref_struct.monomers], monomer_labels=ref_labels
        )
        bl = build_user_reference_baseline(topo, ref_struct, reference_source="external_user_ref")
        contact_bank = build_native_contact_bank(ref_struct, topo, prof)
        cents = compute_monomer_centroids(struct)
    else:
        cents = compute_monomer_centroids(struct)
        mon_labels = [m.segid or m.chain_id or m.label for m in struct.monomers]
        topo = analyze_stage0_topology(cents, sub_types, monomer_labels=mon_labels)
        bl = build_user_reference_baseline(topo, struct, reference_source="self_structure_only")
        contact_bank = None

    fr = evaluate_frame_geometry(
        frame_idx=0,
        time_ns=0.0,
        centroids_nm=cents,
        full_coords_nm=struct.coords_nm,
        topology=topo,
        user_baseline=bl,
        contact_bank=contact_bank,
        contact_profile=prof,
        axis_mode="anchored",
        slice_mode=slice_mode,  # type: ignore[arg-type]
    )
    gr = DynamicConnectivityAnalyzer(
        len(struct.monomers), sub_types, core_anchor_nodes=core_anchor_from_topology(topo)
    ).evaluate_frame(fr, apply_persistence=False)
    res = AnalysisResult(
        mode="static",
        structure=struct,
        topology=topo,
        user_baseline=bl,
        contact_profile=prof,
        frame_results=[fr],
        graph_results=[gr],
    )
    res.summary_dict = _compose_summary(res)
    return res


def render_overlay_in_chimerax(session, model, res: AnalysisResult, *, show_ref: bool = False):
    """Attach replaceable BILD and label layers to the analyzed structure."""
    from chimerax.core.models import Model  # type: ignore
    from chimerax.core.objects import Objects  # type: ignore
    from chimerax.atomic import Atoms  # type: ignore
    from chimerax.bild.bild import read_bild  # type: ignore
    from chimerax.label.label3d import label  # type: ignore
    from chimerax.markers import MarkerSet  # type: ignore

    group_name = f"mtgeom Overlay ({model.name})"
    existing = [m for m in model.child_models() if m.name == group_name]
    if existing:
        session.models.close(existing)

    tmp_dir = Path(tempfile.mkdtemp(prefix="mtgeom_cx_"))
    try:
        cx_files = export_chimerax_overlay(res, tmp_dir)
        group = Model(group_name, session)
        layer_specs = [
            ("MT_Axis", cx_files["chimerax_axis_bild"], True),
            ("PF_Lines", cx_files["chimerax_pf_lines_bild"], True),
            ("Interface_Links", cx_files["chimerax_links_bild"], True),
            ("Reference_Overlay", cx_files["chimerax_ref_bild"], show_ref),
        ]
        layer_models = {}
        for layer_name, path_str, visible in layer_specs:
            with open(path_str, "rb") as fh:
                models_loaded, _status = read_bild(session, fh, layer_name)
            if models_loaded:
                lm = models_loaded[0]
                lm.name = layer_name
                lm.display = visible
                group.add([lm])
                layer_models[layer_name] = lm
        markers = MarkerSet(session, name="PF_Labels")
        group.add([markers])
        layer_models["PF_Labels"] = markers
        for pf_id, anchor, text, is_seam in protofilament_labels(res.frame_results[-1], res.topology):
            marker = markers.create_marker(anchor, (255, 255, 255, 0), radius=0.05, id=pf_id)
            label(
                session,
                Objects(atoms=Atoms([marker])),
                object_type="atoms",
                text=text,
                height=PF_LABEL_HEIGHT_A,
                offset=PF_LABEL_OFFSET_A,
                color=(255, 215, 0, 255) if is_seam else "auto",
                bg_color=(36, 27, 16, 255) if is_seam else None,
            )
        model.add([group])
        return group, layer_models
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_analysis_on_chimerax_model(
    session,
    model,
    *,
    ref_model=None,
    selection_mode: str = "core",
    slice_mode: str = "local_ptf",
    cg_cutoff: float = 1.10,
    aa_cutoff: float = 0.80,
    render: bool = True,
    show_ref_layer: bool = False,
    use_cache: bool = True,
):
    """Fast cached entry point for both `mtgeom analyze` and `Live Trajectory Sync`."""
    state = _get_or_build_ref_state(
        model,
        ref_model=ref_model,
        selection_mode=selection_mode,
        cg_cutoff=cg_cutoff,
        aa_cutoff=aa_cutoff,
        use_cache=use_cache,
    )

    # Extract active frame backbone coordinates in < 1 ms using cached global indices
    if getattr(model, "num_coordsets", 1) > 1:
        active_cs = model.active_coordset
        coords_nm = np.asarray(active_cs.xyzs, dtype=np.float64)[state.bb_indices_global] * 0.1
        frame_idx = int(getattr(model, "active_coordset_id", 1)) - 1
    else:
        coords_nm = np.asarray(model.atoms.coords, dtype=np.float64)[state.bb_indices_global] * 0.1
        frame_idx = 0

    cur_struct = replace(state.template_struct, coords_nm=coords_nm)
    cents = compute_monomer_centroids(cur_struct, coords_nm)

    fr = evaluate_frame_geometry(
        frame_idx=frame_idx,
        time_ns=float(frame_idx),
        centroids_nm=cents,
        full_coords_nm=coords_nm,
        topology=state.topology,
        user_baseline=state.user_baseline,
        contact_bank=state.contact_bank,
        contact_profile=state.contact_profile,
        axis_mode="anchored",
        slice_mode=slice_mode,  # type: ignore[arg-type]
    )
    gr = DynamicConnectivityAnalyzer(
        len(cur_struct.monomers), state.sub_types, core_anchor_nodes=state.core_anchors
    ).evaluate_frame(fr, apply_persistence=False)

    res = AnalysisResult(
        mode="static",
        structure=cur_struct,
        topology=state.topology,
        user_baseline=state.user_baseline,
        contact_profile=state.contact_profile,
        frame_results=[fr],
        graph_results=[gr],
    )
    res.summary_dict = _compose_summary(res)

    group, layer_models = (None, {})
    if render:
        group, layer_models = render_overlay_in_chimerax(
            session, model, res, show_ref=show_ref_layer
        )
    return res, group, layer_models


def export_chimerax_full_trajectory(
    session,
    model,
    out_dir: str | Path,
    *,
    ref_model=None,
    selection_mode: str = "core",
    slice_mode: str = "local_ptf",
    cg_cutoff: float = 1.10,
    aa_cutoff: float = 0.80,
    stride: int = 10,
    ref_window: Optional[tuple[float, float] | str] = None,
    dt_ns_fallback: float = 0.1,
    timeline_path: Optional[str | Path] = None,
    min_persistence_ns: float = 1.0,
    fdr_alpha: float = 0.05,
    make_plots: bool = True,
    export_chimerax: bool = True,
    lang: str = "en",
    vector_fmt: str = "pdf",
    progress_cb: Optional[Callable[[int, int, str], bool]] = None,
) -> tuple[AnalysisResult, dict[str, str]]:
    """Run full v6.1 analysis across all frames of an open ChimeraX model & export CSV/JSON + plots."""
    state = _get_or_build_ref_state(
        model,
        ref_model=ref_model,
        selection_mode=selection_mode,
        cg_cutoff=cg_cutoff,
        aa_cutoff=aa_cutoff,
        use_cache=False,
    )
    num_cs = int(getattr(model, "num_coordsets", 1))
    stride = max(1, int(stride))

    if num_cs <= 1:
        res, _, _ = run_analysis_on_chimerax_model(
            session,
            model,
            ref_model=ref_model,
            selection_mode=selection_mode,
            slice_mode=slice_mode,
            cg_cutoff=cg_cutoff,
            aa_cutoff=aa_cutoff,
            render=False,
            use_cache=False,
        )
        files = write_outputs(
            res,
            out_dir,
            make_plots=make_plots,
            export_chimerax=export_chimerax,
            lang=lang,  # type: ignore[arg-type]
            vector_fmt=vector_fmt,  # type: ignore[arg-type]
        )
        return res, files

    cs_ids = list(model.coordset_ids)
    n_total = len(cs_ids)
    if timeline_path is not None:
        all_times = load_timeline_ns(timeline_path, n_total)
    else:
        if not np.isfinite(dt_ns_fallback) or dt_ns_fallback <= 0:
            raise ValueError("The frame interval must be finite and positive when no timeline is supplied.")
        all_times = np.arange(n_total, dtype=np.float64) * float(dt_ns_fallback)

    sel_positions = list(range(0, n_total, stride))
    if sel_positions[-1] != n_total - 1:
        sel_positions.append(n_total - 1)

    topo = state.topology
    user_bl = state.user_baseline
    prof = state.contact_profile
    contact_bank = state.contact_bank

    frame_results = []
    n_steps = len(sel_positions)
    for step_i, pos in enumerate(sel_positions):
        if progress_cb is not None:
            keep_going = progress_cb(step_i, n_steps, f"Analyzing frame {pos + 1}/{n_total}...")
            if keep_going is False:
                raise RuntimeError("Export cancelled by user.")
        cs = model.coordset(cs_ids[pos])
        all_coords_nm = np.asarray(cs.xyzs, dtype=np.float64) * 0.1
        coords_nm = all_coords_nm[state.bb_indices_global]
        cents = compute_monomer_centroids(state.template_struct, coords_nm)
        t_ns = float(all_times[pos])
        fr = evaluate_frame_geometry(
            frame_idx=pos,
            time_ns=t_ns,
            centroids_nm=cents,
            full_coords_nm=coords_nm,
            topology=topo,
            user_baseline=user_bl,
            contact_bank=contact_bank,
            contact_profile=prof,
            axis_mode="anchored",
            slice_mode=slice_mode,  # type: ignore[arg-type]
        )
        frame_results.append(fr)

    times_sel = np.array([fr.time_ns for fr in frame_results], dtype=np.float64)
    ref_start_idx, ref_end_idx, rw_warn = _parse_ref_window(ref_window, times_sel)

    # Calibrate reference Q distribution ONLY when an explicit reference window was supplied
    if ref_start_idx is not None and ref_end_idx is not None:
        ref_q_lat = [
            p["Q_lat"]
            for fr in frame_results[ref_start_idx:ref_end_idx]
            for im in fr.interface_metrics
            if im["kind"] == "native_interface"
            for p in im["pairs"]
            if np.isfinite(p["Q_lat"])
        ]
        ref_q_long = [
            lp["Q_long"]
            for fr in frame_results[ref_start_idx:ref_end_idx]
            for lp in fr.longitudinal_metrics
            if lp["kind"] == "inter-dimer" and np.isfinite(lp["Q_long"])
        ]
        if ref_q_lat:
            prof.reference_Q_mean = float(np.mean(ref_q_lat))
            prof.reference_Q_std = float(np.std(ref_q_lat, ddof=1)) if len(ref_q_lat) > 1 else 0.05
            prof.calibration_profile = f"{prof.contact_definition}_ref_window_calibrated"
        if ref_q_long:
            prof.reference_Q_long_mean = float(np.mean(ref_q_long))
            prof.reference_Q_long_std = float(np.std(ref_q_long, ddof=1)) if len(ref_q_long) > 1 else 0.05

        for fr in frame_results:
            for im in fr.interface_metrics:
                for p in im["pairs"]:
                    qv = p["Q_lat"]
                    if np.isfinite(qv) and prof.reference_Q_mean is not None:
                        p["delta_Q_lat"] = float(qv - prof.reference_Q_mean)
                        p["Z_Q_lat"] = prof.standardize_q(qv, kind="lateral")
            qm = fr.summary_card.get("Q_lat_mean")
            if qm is not None and np.isfinite(qm):
                fr.summary_card["Z_Q_lat_mean"] = prof.standardize_q(float(qm), kind="lateral")

    # Event detection (lateral + longitudinal inter-dimer)
    native_ifcs = [ifc for ifc in topo.interfaces if ifc.kind == "native_interface"]
    lat_ids = [ifc.interface_id for ifc in native_ifcs]
    lat_kinds = [ifc.lattice_kind for ifc in native_ifcs]
    lat_nb_map: dict[str, list[str]] = {}
    for idx_i, ifc in enumerate(native_ifcs):
        nbs = []
        for idx_j, other in enumerate(native_ifcs):
            if idx_i != idx_j and ({ifc.pf_i, ifc.pf_j} & {other.pf_i, other.pf_j}):
                nbs.append(other.interface_id)
        lat_nb_map[ifc.interface_id] = nbs

    n_f = len(frame_results)
    dd_lat = np.full((len(lat_ids), n_f), np.nan, dtype=np.float64)
    q_lat_mat = np.full((len(lat_ids), n_f), np.nan, dtype=np.float64)
    sep_cnt_mat = np.zeros((len(lat_ids), n_f), dtype=np.int64)
    id_to_row = {eid: r for r, eid in enumerate(lat_ids)}
    for fi, fr in enumerate(frame_results):
        for im in fr.interface_metrics:
            r = id_to_row.get(im["interface_id"])
            if r is not None:
                dd_lat[r, fi] = im["delta_d_perp_max_nm"]
                q_lat_mat[r, fi] = im["Q_lat_min"]
                sep_cnt_mat[r, fi] = im["n_separated_pairs"]

    lat_events, ref_diag, lat_prov = detect_separation_events(
        family="lateral_interface",
        entity_ids=lat_ids,
        lattice_kinds=lat_kinds,
        neighbor_map=lat_nb_map,
        delta_d_matrix=dd_lat,
        q_matrix=q_lat_mat,
        sep_pairs_matrix=sep_cnt_mat,
        times_ns=times_sel,
        ref_start_idx=ref_start_idx,
        ref_end_idx=ref_end_idx,
        delta_warn_nm=prof.lateral_warning_delta_nm,
        delta_sep_nm=prof.lateral_sep_delta_nm,
        q_sep=prof.lateral_Q_sep,
        fdr_alpha=fdr_alpha,
        min_persistence_ns=min_persistence_ns,
    )
    if rw_warn and ref_diag is not None:
        ref_diag.warnings.insert(0, rw_warn)
    graph_results = trajectory_graph_results(
        state.template_struct, topo, frame_results, ref_diag, min_persistence_ns=min_persistence_ns
    )

    # Longitudinal inter-dimer events (exact match to pipeline.analyze_trajectory)
    inter_lps = [lp for lp in topo.longitudinal_pairs if lp.kind == "inter-dimer"]
    long_events = []
    long_prov: dict = {"family": "longitudinal_inter_dimer", "n_total_tests": 0}
    if inter_lps:
        long_ids = [f"PF{lp.pf_id:02d}:{lp.monomer_minus}-{lp.monomer_plus}" for lp in inter_lps]
        dd_long = np.full((len(inter_lps), n_f), np.nan, dtype=np.float64)
        q_long_mat = np.full((len(inter_lps), n_f), np.nan, dtype=np.float64)
        for fi, fr in enumerate(frame_results):
            lp_map = {(lp["monomer_minus"], lp["monomer_plus"]): lp for lp in fr.longitudinal_metrics}
            for ei, lp in enumerate(inter_lps):
                rec = lp_map[(lp.monomer_minus, lp.monomer_plus)]
                dd_long[ei, fi] = rec["delta_d_ax_nm"]
                q_long_mat[ei, fi] = rec["Q_long"]
        long_events, _long_diag, long_prov = detect_separation_events(
            family="longitudinal_inter_dimer",
            entity_ids=long_ids,
            lattice_kinds=["inter-dimer"] * len(inter_lps),
            neighbor_map={},
            delta_d_matrix=dd_long,
            q_matrix=q_long_mat,
            sep_pairs_matrix=None,
            times_ns=times_sel,
            ref_start_idx=ref_start_idx,
            ref_end_idx=ref_end_idx,
            delta_warn_nm=prof.long_warning_delta_nm,
            delta_sep_nm=prof.long_sep_delta_nm,
            q_sep=prof.long_Q_sep,
            fdr_alpha=fdr_alpha,
            min_persistence_ns=min_persistence_ns,
        )

    if progress_cb is not None:
        progress_cb(n_steps, n_steps, "Writing CSV/JSON tables and generating publication plots...")

    res = AnalysisResult(
        mode="trajectory",
        structure=state.template_struct,
        topology=topo,
        user_baseline=user_bl,
        contact_profile=prof,
        frame_results=frame_results,
        graph_results=graph_results,
        lateral_events=lat_events,
        longitudinal_events=long_events,
        ref_window_diagnostics=ref_diag,
        event_provenance={"lateral": lat_prov, "longitudinal": long_prov},
        unit_provenance_traj=state.template_struct.unit_provenance.to_dict(),
        final_coords_nm=all_coords_nm,
    )
    res.summary_dict = _compose_summary(res)
    files = write_outputs(
        res,
        out_dir,
        make_plots=make_plots,
        export_chimerax=export_chimerax,
        lang=lang,  # type: ignore[arg-type]
        vector_fmt=vector_fmt,  # type: ignore[arg-type]
    )
    return res, files


def _analysis_structures(structures):
    from chimerax.markers import MarkerSet  # type: ignore

    return [model for model in (structures or ()) if not isinstance(model, MarkerSet)]


def format_metric(value, spec):
    return format(value, spec) if value is not None and np.isfinite(value) else "N/A"


def mtgeom_analyze_cmd(
    session,
    structures,
    ref=None,
    slice_mode="local_ptf",
    selection="core",
    cg_cutoff=1.10,
    aa_cutoff=0.80,
    render=True,
):
    """Execute `mtgeom analyze #1 [ref #2] [sliceMode local_ptf|global_z]` inside ChimeraX."""
    from chimerax.core.errors import UserError  # type: ignore

    models = _analysis_structures(structures)
    if not models:
        raise UserError("Select a microtubule structure to analyze.")
    ref_model = next(iter(_analysis_structures(ref)), None)
    results = []
    for model in models:
        res, _group, _layers = run_analysis_on_chimerax_model(
            session,
            model,
            ref_model=ref_model,
            selection_mode=selection,
            slice_mode=slice_mode,
            cg_cutoff=cg_cutoff,
            aa_cutoff=aa_cutoff,
            render=render,
        )
        rep = res.topology.integrity_report
        sc = res.summary_dict["summary_card_final"]
        q_str = f"{sc['Q_lat_mean']:.3f}" if sc["Q_lat_mean"] is not None else "N/A"
        rmsd_str = f"{sc['rmsd_ref_nm']:.2f} nm" if sc["rmsd_ref_nm"] is not None else "N/A"
        session.logger.info(
            f"[mtgeom v6.1] {model.name} ({res.structure.resolution}/{selection}, {slice_mode}): "
            f"{rep.topology_class} | PFs={rep.n_protofilaments} | Seam={rep.seam_interface_id} | "
            f"R={sc['radius_mean_nm']:.2f} nm | e_max={format_metric(sc['e_memet_max'], '.3f')} | "
            f"eta_max={format_metric(sc['eta_max'], '.2f')} | Q_lat={q_str} | F_sep={format_metric(sc['F_lat_sep'], '.1%')} | "
            f"RMSD_ref={rmsd_str} | N_det={sc['N_detached']} (abn={sc['N_lattice_attached_abnormal']})"
        )
        results.append(res)
    return results


def mtgeom_export_cmd(
    session,
    structures,
    out_dir,
    ref=None,
    slice_mode="local_ptf",
    selection="core",
    cg_cutoff=1.10,
    aa_cutoff=0.80,
    stride=10,
    ref_window=None,
    dt_ns=0.1,
    timeline=None,
    lang="en",
    vector="pdf",
):
    """Execute `mtgeom export #1 outDir "..."` inside ChimeraX."""
    from chimerax.core.errors import UserError  # type: ignore

    models = _analysis_structures(structures)
    if not models:
        raise UserError("Select a microtubule structure to export.")
    ref_model = next(iter(_analysis_structures(ref)), None)
    model = models[0]
    res, files = export_chimerax_full_trajectory(
        session,
        model,
        out_dir,
        ref_model=ref_model,
        selection_mode=selection,
        slice_mode=slice_mode,
        cg_cutoff=cg_cutoff,
        aa_cutoff=aa_cutoff,
        stride=stride,
        ref_window=ref_window,
        dt_ns_fallback=dt_ns,
        timeline_path=timeline,
        make_plots=True,
        export_chimerax=True,
        lang=lang,
        vector_fmt=vector,
    )
    session.logger.info(
        f"[mtgeom v6.1] Exported {len(res.frame_results)} frame(s), "
        f"{len(res.lateral_events)} lateral event(s), and {len(files)} file(s) to {out_dir}"
    )
    return res, files


def register_commands(ci, logger):
    from chimerax.atomic import StructuresArg  # type: ignore
    from chimerax.core.commands import (  # type: ignore
        BoolArg,
        CmdDesc,
        EnumOf,
        FloatArg,
        IntArg,
        StringArg,
        register,
    )

    desc_an = CmdDesc(
        required=[("structures", StructuresArg)],
        keyword=[
            ("ref", StructuresArg),
            ("slice_mode", EnumOf(("local_ptf", "global_z"))),
            ("selection", EnumOf(("core", "full"))),
            ("cg_cutoff", FloatArg),
            ("aa_cutoff", FloatArg),
            ("render", BoolArg),
        ],
        synopsis="Analyze microtubule geometry and display 3D overlays and protofilament labels.",
    )
    register("mtgeom analyze", desc_an, mtgeom_analyze_cmd, logger=logger)

    desc_ex = CmdDesc(
        required=[("structures", StructuresArg)],
        keyword=[
            ("out_dir", StringArg),
            ("ref", StructuresArg),
            ("slice_mode", EnumOf(("local_ptf", "global_z"))),
            ("selection", EnumOf(("core", "full"))),
            ("cg_cutoff", FloatArg),
            ("aa_cutoff", FloatArg),
            ("stride", IntArg),
            ("ref_window", StringArg),
            ("dt_ns", FloatArg),
            ("timeline", StringArg),
            ("lang", EnumOf(("en", "zh"))),
            ("vector", EnumOf(("pdf", "svg"))),
        ],
        required_arguments=["out_dir"],
        synopsis="Export full trajectory/static CSV/JSON tables, publication plots, and ChimeraX scripts.",
    )
    register("mtgeom export", desc_ex, mtgeom_export_cmd, logger=logger)
