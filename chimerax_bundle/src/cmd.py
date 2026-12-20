"""ChimeraX command, cached live-trajectory adapter, and full-trajectory exporter for mtgeom."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Optional
import weakref
import numpy as np

from ._mtgeom import __version__
from ._mtgeom.baselines import build_user_reference_baseline, default_contact_profile
from ._mtgeom.chimerax_export import (
    PF_LABEL_HEIGHT_A,
    PF_LABEL_OFFSET_A,
    export_chimerax_overlay,
    protofilament_labels,
)
from ._mtgeom.curves import calibrate_lattice_zigzag
from ._mtgeom.geometry import build_native_contact_bank, evaluate_frame_geometry
from ._mtgeom.graph import core_anchor_from_topology
from ._mtgeom.io_readers import (
    MonomerRecord,
    StructureTopology,
    _apply_core_selection,
    infer_subunit_type,
    load_structure,
    load_timeline_ns,
    reference_for_target,
)
from ._mtgeom.pipeline import (
    AnalysisResult,
    _analyze_static_frame,
    _analyze_static_structure,
    _compose_summary,
    _summarize_trajectory,
    write_outputs,
)
from ._mtgeom.retention import Retention, core_limit
from ._mtgeom.topology import (
    analyze_stage0_topology,
    compute_monomer_centroids,
    compute_monomer_polarity_vectors,
)
from ._mtgeom.units import UnitProvenance, detect_file_format


class ExportCancelledError(RuntimeError):
    """Raised when a user cancels an in-progress ChimeraX export."""


@dataclass
class _CachedRefState:
    bb_indices_global: np.ndarray
    template_struct: StructureTopology
    topology: object
    user_baseline: object
    contact_bank: object
    contact_profile: object
    core_anchors: set[int]
    has_external_ref: bool
    crr_groups: list[np.ndarray]
    crr_baseline: Optional[dict]
    zigzag_offset_nm: Optional[np.ndarray]


# Reuse trajectory reference analysis during frame scrubbing.
_REF_CACHE: dict[tuple, _CachedRefState] = {}


def clear_ref_cache() -> None:
    _REF_CACHE.clear()


def _extract_backbone_and_topology(
    model,
    *,
    selection_mode: str = "full",
    coordset_id: Optional[int] = None,
) -> tuple[np.ndarray, StructureTopology]:
    """Extract backbone global atom indices and a `StructureTopology` (nm) from a ChimeraX Structure."""
    atoms = model.atoms
    names = atoms.names
    n_bb = np.count_nonzero(names == "BB")
    n_ca = np.count_nonzero(names == "CA")
    if n_bb > 0 and n_bb >= n_ca:
        bb_name = "BB"
        resolution = "CG"
    else:
        bb_name = "CA"
        resolution = "AA"

    bb_indices_global = np.flatnonzero(names == bb_name)
    if not bb_indices_global.size:
        raise ValueError("Neither 'CA' nor 'BB' backbone atoms found in the ChimeraX model.")
    bb_atoms = atoms[names == bb_name]
    if getattr(model, "num_coordsets", 1) > 1:
        coord_indices = getattr(bb_atoms, "coord_indices", None)
        if coord_indices is not None:
            bb_indices_global = np.asarray(coord_indices, dtype=np.int64)
    if coordset_id is not None and getattr(model, "num_coordsets", 1) > 1:
        cs = model.coordset(coordset_id)
        coords_a = np.asarray(cs.xyzs, dtype=np.float64)[bb_indices_global]
    else:
        coords_a = np.asarray(bb_atoms.coords, dtype=np.float64)
    coords_nm = coords_a * 0.1

    source_path = str(getattr(model, "filename", None) or model.name)
    residues = [(str(a.residue.chain_id).strip(), int(a.residue.number), str(a.residue.name)) for a in bb_atoms]
    file_monomers = _source_monomers(source_path, resolution, residues)
    if file_monomers is not None:
        groups = [
            (m.chain_id, m.segid, m.atom_indices, m.resids, m.resnames)
            for m in file_monomers
        ]
    else:
        groups = _monomer_groups(residues)

    monomers: list[MonomerRecord] = []
    policy_counts: dict[str, int] = {}
    for cid, segid, bb_indices, resids, resnames in groups:
        if len(bb_indices) < 100:
            continue
        sub_type, sub_src = infer_subunit_type(resnames, segid, cid, len(bb_indices))
        idx_arr = np.array(bb_indices, dtype=np.int64)
        res_arr = np.array(resids, dtype=np.int64)
        sel_mask, sel_info = _apply_core_selection(
            coords_nm,
            idx_arr,
            res_arr,
            sub_type,
            selection_mode=selection_mode,  # type: ignore[arg-type]
        )
        policy = sel_info["policy"]
        policy_counts[policy] = policy_counts.get(policy, 0) + 1
        monomers.append(
            MonomerRecord(
                monomer_idx=len(monomers),
                label=segid or cid or f"M{len(monomers) + 1:03d}",
                chain_id=cid,
                segid=segid,
                subunit_type=sub_type,
                subunit_id_source=sub_src,
                atom_indices=idx_arr,
                resids=res_arr,
                resnames=resnames,
                all_backbone_count=len(bb_indices),
                selected_mask=sel_mask,
            )
        )

    if not monomers:
        raise ValueError(f"No tubulin monomers with >= 100 '{bb_name}' atoms found in the ChimeraX model.")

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
        source_path=source_path,
        selection_mode=selection_mode,
        selection_details={
            "policy_counts": policy_counts,
            "core_alpha_range": [1, 430] if selection_mode == "core" else None,
            "core_beta_range": [1, 426] if selection_mode == "core" else None,
        },
    )
    return bb_indices_global, struct


def structure_from_chimerax_model(
    model,
    *,
    selection_mode: str = "full",
    coordset_id: Optional[int] = None,
) -> StructureTopology:
    """Extract a nanometer-scale topology from an open ChimeraX structure."""
    _, struct = _extract_backbone_and_topology(
        model, selection_mode=selection_mode, coordset_id=coordset_id
    )
    return struct


def _extract_crr_groups(
    model, monomers: Sequence[MonomerRecord], resolution: str,
) -> list[np.ndarray]:
    """Collect coordinate indices of Martini core BB+SC beads per monomer."""
    if resolution != "CG":
        return []
    atoms = model.atoms
    names = atoms.names
    use_cs = int(getattr(model, "num_coordsets", 1)) > 1
    indices = None
    n_coord_slots = len(atoms)
    if use_cs:
        raw_indices = getattr(atoms, "coord_indices", None)
        if raw_indices is not None:
            indices = raw_indices
            cs_ids = getattr(model, "coordset_ids", None)
            if cs_ids is not None and len(cs_ids) > 0:
                n_coord_slots = len(model.coordset(int(cs_ids[0])).xyzs)

    groups_by_key: dict = {}
    bb_keys: list = []
    last_bb_key = None
    last_bb_res: Optional[tuple[str, int, str]] = None

    for i, atom in enumerate(atoms):
        name = str(names[i])
        if name != "BB" and not name.startswith("SC"):
            continue
        coord_idx = int(indices[i]) if indices is not None else i
        valid_idx = 0 <= coord_idx < n_coord_slots
        res = atom.residue
        pointer = getattr(res, "cpp_pointer", None)
        if pointer is not None:
            key = pointer
            if name == "BB":
                bb_keys.append(key)
        else:
            res_tuple = (str(res.chain_id).strip(), int(res.number), str(res.name))
            if name == "BB":
                key = ("bb", len(bb_keys))
                bb_keys.append(key)
                last_bb_key = key
                last_bb_res = res_tuple
            else:
                if last_bb_key is None or res_tuple != last_bb_res:
                    continue
                key = last_bb_key
        if valid_idx:
            groups_by_key.setdefault(key, []).append(coord_idx)

    groups: list[np.ndarray] = []
    for m in monomers:
        limit = core_limit(m) or 0
        groups.append(
            np.asarray(
                [
                    idx
                    for bb_i, r in zip(m.atom_indices, m.resids)
                    if 1 <= r <= limit and bb_i < len(bb_keys)
                    for idx in groups_by_key.get(bb_keys[bb_i], ())
                ],
                dtype=int,
            )
        )
    return groups


def _model_all_coords_nm(model, *, coordset_id: Optional[int] = None) -> np.ndarray:
    """Return all atom coordinates in nm matching `_extract_crr_groups` indexing."""
    if int(getattr(model, "num_coordsets", 1)) > 1:
        cs = model.coordset(coordset_id) if coordset_id is not None else model.active_coordset
        return np.asarray(cs.xyzs, dtype=np.float64) * 0.1
    return np.asarray(model.atoms.coords, dtype=np.float64) * 0.1


def _source_monomers(
    source_path: str, resolution: str, residues: list[tuple[str, int, str]],
) -> Optional[list[MonomerRecord]]:
    """Use file grouping and segment IDs when the live backbone identities match in order."""
    try:
        path = Path(source_path)
        if detect_file_format(path) not in {"pdb", "mmcif", "gro"} or not path.is_file():
            return None
        source = load_structure(path, min_monomer_residues=1)
    except (OSError, ValueError):
        return None
    if source.resolution != resolution or sum(len(m.atom_indices) for m in source.monomers) != len(residues):
        return None
    monomers = []
    start = 0
    for monomer in source.monomers:
        stop = start + len(monomer.atom_indices)
        live_rows = residues[start:stop]
        if list(zip(monomer.resids, monomer.resnames)) != [row[1:] for row in live_rows]:
            return None
        if source.unit_provenance.input_format != "gro" and any(row[0] != monomer.chain_id for row in live_rows):
            return None
        monomers.append(replace(monomer, atom_indices=np.arange(start, stop, dtype=np.int64)))
        start = stop
    return monomers


def _monomer_groups(residues: list[tuple[str, int, str]]):
    """Group in-memory backbones by chain changes and large residue-number resets."""
    groups = []
    prev_chain = None
    prev_resid = None
    for i, (chain, resid, resname) in enumerate(residues):
        if prev_resid is None or chain != prev_chain or resid < prev_resid - 50:
            indices, resids, resnames = [], [], []
            groups.append((chain, "", indices, resids, resnames))
        indices.append(i)
        resids.append(resid)
        resnames.append(resname)
        prev_chain, prev_resid = chain, resid
    return groups


def _prune_ref_cache() -> None:
    dead = [
        k for k in _REF_CACHE
        if k[0]() is None or (k[1] is not None and k[1]() is None)
    ]
    for k in dead:
        _REF_CACHE.pop(k, None)


def _get_or_build_ref_state(
    model,
    *,
    ref_model=None,
    selection_mode: str = "full",
    cg_cutoff: float = 1.10,
    aa_cutoff: float = 0.80,
    use_cache: bool = True,
) -> _CachedRefState:
    _prune_ref_cache()
    num_cs = int(getattr(model, "num_coordsets", 1))
    has_external_ref = ref_model is not None and ref_model is not model
    use_cache = use_cache and num_cs > 1
    if use_cache:
        cache_key = (
            weakref.ref(model),
            weakref.ref(ref_model) if has_external_ref else None,
            getattr(ref_model, "active_coordset_id", None) if has_external_ref else None,
            selection_mode,
            cg_cutoff,
            aa_cutoff,
            num_cs,
            getattr(model, "num_atoms", None),
        )
        if cache_key in _REF_CACHE:
            return _REF_CACHE[cache_key]

    first_cs_id = model.coordset_ids[0] if num_cs > 1 else None
    bb_idx, tmpl_struct = _extract_backbone_and_topology(
        model, selection_mode=selection_mode, coordset_id=first_cs_id
    )
    cutoff = cg_cutoff if tmpl_struct.resolution == "CG" else aa_cutoff
    prof = default_contact_profile(tmpl_struct.resolution, native_contact_cutoff=cutoff)

    if has_external_ref:
        ref_struct = structure_from_chimerax_model(ref_model, selection_mode=selection_mode)
        ref_struct = reference_for_target(tmpl_struct, ref_struct)
        ref_source = "external_user_ref"
    else:
        ref_struct = tmpl_struct
        ref_source = "trajectory_ref_frame" if num_cs > 1 else "self_structure_only"

    ref_cents = compute_monomer_centroids(ref_struct)
    sub_types = [m.subunit_type for m in ref_struct.monomers]
    mon_labels = [m.segid or m.chain_id or m.label for m in ref_struct.monomers]
    topo = analyze_stage0_topology(
        ref_cents, sub_types, monomer_labels=mon_labels,
        monomer_polarity_vectors=compute_monomer_polarity_vectors(ref_struct),
    )
    bl = build_user_reference_baseline(topo, ref_struct, reference_source=ref_source)
    contact_bank = build_native_contact_bank(ref_struct, topo, prof) if has_external_ref or num_cs > 1 else None
    zigzag_offset_nm = calibrate_lattice_zigzag(topo, ref_cents)

    crr_groups = (
        _extract_crr_groups(model, tmpl_struct.monomers, tmpl_struct.resolution)
        if tmpl_struct.resolution == "CG"
        else []
    )
    crr_baseline = None
    if tmpl_struct.resolution == "CG" and has_external_ref:
        ref_raw = structure_from_chimerax_model(ref_model, selection_mode=selection_mode)
        ref_crr_raw = _extract_crr_groups(ref_model, ref_raw.monomers, ref_raw.resolution)
        ref_raw_with_crr = replace(
            ref_raw,
            monomers=[replace(m, crr_indices=grp) for m, grp in zip(ref_raw.monomers, ref_crr_raw)],
        )
        ref_mapped = reference_for_target(tmpl_struct, ref_raw_with_crr)
        ref_crr_groups = [m.crr_indices for m in ref_mapped.monomers]
        ref_all_coords_nm = _model_all_coords_nm(ref_model)
        crr_baseline = Retention(ref_mapped, topo, ref_crr_groups).compute_baseline(topo, ref_all_coords_nm) or None
    elif tmpl_struct.resolution == "CG" and num_cs > 1:
        first_all_coords_nm = _model_all_coords_nm(model, coordset_id=first_cs_id)
        crr_baseline = Retention(tmpl_struct, topo, crr_groups).compute_baseline(topo, first_all_coords_nm) or None

    state = _CachedRefState(
        bb_indices_global=bb_idx,
        template_struct=tmpl_struct,
        topology=topo,
        user_baseline=bl,
        contact_bank=contact_bank,
        contact_profile=prof,
        core_anchors=core_anchor_from_topology(topo),
        has_external_ref=has_external_ref,
        crr_groups=crr_groups,
        crr_baseline=crr_baseline,
        zigzag_offset_nm=zigzag_offset_nm,
    )
    if use_cache:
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
    """Analyze an extracted structure with the bundled static pipeline."""
    prof = default_contact_profile(struct.resolution, native_contact_cutoff=native_contact_cutoff)
    return _analyze_static_structure(
        struct, ref_struct=ref_struct, contact_profile=prof, slice_mode=slice_mode
    )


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
    selection_mode: str = "full",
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

    trajectory = getattr(model, "num_coordsets", 1) > 1
    if trajectory:
        active_cs = model.active_coordset
        all_coords_nm = np.asarray(active_cs.xyzs, dtype=np.float64) * 0.1
        coords_nm = all_coords_nm[state.bb_indices_global]
        cs_ids = list(model.coordset_ids)
        active_id = model.active_coordset_id
        frame_idx = cs_ids.index(active_id) if active_id in cs_ids else 0
        cur_struct = replace(state.template_struct, coords_nm=coords_nm)
    else:
        cur_struct = state.template_struct
        all_coords_nm = np.asarray(model.atoms.coords, dtype=np.float64) * 0.1 if state.crr_baseline else None
        frame_idx = 0

    res = _analyze_static_frame(
        cur_struct, state.topology, state.user_baseline, state.contact_profile, state.contact_bank,
        target_centroids=compute_monomer_centroids(cur_struct),
        core_anchors=state.core_anchors,
        axis_mode="per_frame" if state.has_external_ref and not trajectory else "anchored",
        slice_mode=slice_mode,
        frame_idx=frame_idx,
        time_ns=frame_idx * 0.1,
        zigzag_offset_nm=state.zigzag_offset_nm,
        crr_baseline=state.crr_baseline,
        crr_groups=state.crr_groups,
        crr_coords_nm=all_coords_nm,
    )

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
    selection_mode: str = "full",
    slice_mode: str = "local_ptf",
    cg_cutoff: float = 1.10,
    aa_cutoff: float = 0.80,
    stride: int = 1,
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
    """Analyze an open ChimeraX model and export the bundled pipeline outputs."""
    num_cs = int(getattr(model, "num_coordsets", 1))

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

    state = _get_or_build_ref_state(
        model,
        ref_model=ref_model,
        selection_mode=selection_mode,
        cg_cutoff=cg_cutoff,
        aa_cutoff=aa_cutoff,
        use_cache=False,
    )
    cs_ids = list(model.coordset_ids)
    n_total = len(cs_ids)
    if timeline_path is not None:
        all_times = load_timeline_ns(timeline_path, n_total)
    else:
        if not np.isfinite(dt_ns_fallback) or dt_ns_fallback <= 0:
            raise ValueError("The frame interval must be finite and positive when no timeline is supplied.")
        all_times = np.arange(n_total, dtype=np.float64) * float(dt_ns_fallback)

    sel_positions = range(0, n_total, max(1, int(stride)))

    topo = state.topology
    user_bl = state.user_baseline
    prof = state.contact_profile
    contact_bank = state.contact_bank
    monomer_atom_indices = [m.atom_indices for m in state.template_struct.monomers]

    retention = Retention(state.template_struct, topo, state.crr_groups)
    frame_results = []
    n_steps = len(sel_positions)
    for step_i, pos in enumerate(sel_positions):
        if progress_cb is not None:
            keep_going = progress_cb(step_i, n_steps, f"Analyzing frame {pos + 1}/{n_total}...")
            if keep_going is False:
                raise ExportCancelledError("Export cancelled by user.")
        cs = model.coordset(cs_ids[pos])
        all_coords_a = np.asarray(cs.xyzs)
        coords_nm = np.asarray(all_coords_a[state.bb_indices_global], dtype=np.float64) * 0.1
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
            monomer_atom_indices=monomer_atom_indices,
            axis_mode="anchored",
            slice_mode=slice_mode,  # type: ignore[arg-type]
            zigzag_offset_nm=state.zigzag_offset_nm,
        )
        retention.add(fr, all_coords_a * .1)
        frame_results.append(fr)

    res = _summarize_trajectory(
        state.template_struct, topo, user_bl, prof, frame_results,
        final_coords_nm=coords_nm,
        unit_provenance_traj=state.template_struct.unit_provenance.to_dict(),
        ref_window=ref_window, min_persistence_ns=min_persistence_ns, fdr_alpha=fdr_alpha,
    )
    if progress_cb is not None:
        if progress_cb(n_steps, n_steps, "Writing CSV/JSON tables and generating publication plots...") is False:
            raise ExportCancelledError("Export cancelled by user.")

    files = write_outputs(
        res,
        out_dir,
        make_plots=make_plots,
        export_chimerax=export_chimerax,
        lang=lang,  # type: ignore[arg-type]
        vector_fmt=vector_fmt,  # type: ignore[arg-type]
        chimerax_snapshot_coords_nm=(
            np.asarray(all_coords_a, dtype=np.float64) * 0.1 if export_chimerax else None
        ),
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
    selection="full",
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
        try:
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
        except (ValueError, OSError, RuntimeError) as exc:
            raise UserError(str(exc)) from None
        rep = res.topology.integrity_report
        sc = res.summary_dict["summary_card_final"]
        q_val = sc.get("Q_lat_mean")
        q_str = f"{q_val:.3f}" if (q_val is not None and np.isfinite(q_val)) else "N/A"
        ilr_val = sc.get("ILR_pct")
        if ilr_val is not None and np.isfinite(ilr_val):
            ilr_str = "0.0%" if abs(ilr_val) < 0.05 else f"{ilr_val:+.1f}%"
        else:
            ilr_str = "N/A"
        session.logger.info(
            f"[mtgeom v{__version__}] {model.name} ({res.structure.resolution}/{selection}, {slice_mode}): "
            f"{rep.topology_class} | PFs={rep.n_protofilaments} | Seam={rep.seam_interface_id} | "
            f"R={format_metric(sc.get('radius_mean_nm'), '.2f')} nm | e_max={format_metric(sc.get('e_memet_max'), '.3f')} | "
            f"eta_max={format_metric(sc.get('eta_max'), '.2f')} | Q_lat={q_str} | F_sep={format_metric(sc.get('F_lat_sep'), '.1%')} | "
            f"ILR={ilr_str} | N_det={sc.get('N_detached', 0)} (abn={sc.get('N_lattice_attached_abnormal', 0)})"
        )
        results.append(res)
    return results


def mtgeom_export_cmd(
    session,
    structures,
    out_dir,
    ref=None,
    slice_mode="local_ptf",
    selection="full",
    cg_cutoff=1.10,
    aa_cutoff=0.80,
    stride=1,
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
    if len(models) > 1:
        raise UserError(f"Select a single microtubule structure to export (got {len(models)} models).")
    ref_model = next(iter(_analysis_structures(ref)), None)
    model = models[0]
    try:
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
    except (ValueError, OSError, RuntimeError) as exc:
        raise UserError(str(exc)) from None
    session.logger.info(
        f"[mtgeom v{__version__}] Exported {len(res.frame_results)} frame(s), "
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
