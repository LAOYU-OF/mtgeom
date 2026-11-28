"""ChimeraX command & live-model adapter invoking the identical `mtgeom` v6.1 core."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Optional
import numpy as np

from . import _ensure_mtgeom_importable

_ensure_mtgeom_importable()

from mtgeom.baselines import build_user_reference_baseline, default_contact_profile
from mtgeom.chimerax_export import export_chimerax_overlay
from mtgeom.geometry import build_native_contact_bank, evaluate_frame_geometry
from mtgeom.graph import DynamicConnectivityAnalyzer, core_anchor_from_topology
from mtgeom.io_readers import (
    MonomerRecord,
    StructureTopology,
    _apply_core_selection,
    infer_subunit_type,
)
from mtgeom.pipeline import AnalysisResult, _compose_summary
from mtgeom.topology import analyze_stage0_topology, compute_monomer_centroids
from mtgeom.units import UnitProvenance


def structure_from_chimerax_model(
    model,
    *,
    selection_mode: str = "core",
    coordset_id: Optional[int] = None,
) -> StructureTopology:
    """Extract a `StructureTopology` (nm) directly from an open ChimeraX AtomicStructure (Å)."""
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
    # Group backbone atoms in file order, splitting on chain change OR residue-number reset
    # (critical for Martini/GROMACS PDBs where multiple monomers share chain ID 'A'/'B').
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

    return StructureTopology(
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

    if ref_struct is not None and len(ref_struct.monomers) == len(struct.monomers):
        ref_cents = compute_monomer_centroids(ref_struct)
        topo = analyze_stage0_topology(ref_cents, [m.subunit_type for m in ref_struct.monomers])
        bl = build_user_reference_baseline(topo, ref_struct, reference_source="external_user_ref")
        contact_bank = build_native_contact_bank(ref_struct, topo, prof)
        cents = compute_monomer_centroids(struct)
        has_ref = True
    else:
        cents = compute_monomer_centroids(struct)
        topo = analyze_stage0_topology(cents, sub_types)
        bl = build_user_reference_baseline(topo, struct, reference_source="self_structure_only")
        contact_bank = None
        has_ref = False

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
    """Render 4 replaceable BILD layers grouped cleanly under one `mtgeom Overlay` parent model."""
    from chimerax.core.models import Model  # type: ignore
    from chimerax.bild.bild import read_bild  # type: ignore

    group_name = f"mtgeom Overlay ({model.name})"
    # Remove any prior overlay for this model so repeated runs / trajectory scrubbing stay clean
    existing = [m for m in session.models.list(type=Model) if m.name == group_name]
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
        session.models.add([group])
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
):
    """Unified entry point for both `mtgeom analyze` command and the interactive side-pane tool."""
    cur_struct = structure_from_chimerax_model(model, selection_mode=selection_mode)
    cutoff = cg_cutoff if cur_struct.resolution == "CG" else aa_cutoff

    ref_struct = None
    if ref_model is not None and ref_model is not model:
        ref_struct = structure_from_chimerax_model(ref_model, selection_mode=selection_mode)
    elif getattr(model, "num_coordsets", 1) > 1:
        # Automatically use coordset 1 (t=0) as trajectory user reference baseline
        cs_ids = list(model.coordset_ids)
        if cs_ids and model.active_coordset_id != cs_ids[0]:
            ref_struct = structure_from_chimerax_model(
                model, selection_mode=selection_mode, coordset_id=cs_ids[0]
            )
        elif cs_ids:
            ref_struct = cur_struct

    res = analyze_chimerax_structure(
        cur_struct,
        ref_struct=ref_struct,
        slice_mode=slice_mode,
        native_contact_cutoff=cutoff,
    )
    group, layer_models = (None, {})
    if render:
        group, layer_models = render_overlay_in_chimerax(
            session, model, res, show_ref=show_ref_layer
        )
    return res, group, layer_models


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
    ref_model = ref[0] if ref else None
    results = []
    for model in structures:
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
            f"R={sc['radius_mean_nm']:.2f} nm | e_max={sc['e_memet_max']:.3f} | "
            f"eta_max={sc['eta_max']:.2f} | Q_lat={q_str} | F_sep={sc['F_lat_sep']*100:.1f}% | "
            f"RMSD_ref={rmsd_str} | N_det={sc['N_detached']} (abn={sc['N_lattice_attached_abnormal']})"
        )
        results.append(res)
    return results


def register_commands(ci, logger):
    from chimerax.atomic import StructuresArg  # type: ignore
    from chimerax.core.commands import BoolArg, CmdDesc, EnumOf, FloatArg, register  # type: ignore

    desc = CmdDesc(
        required=[("structures", StructuresArg)],
        keyword=[
            ("ref", StructuresArg),
            ("slice_mode", EnumOf(("local_ptf", "global_z"))),
            ("selection", EnumOf(("core", "full"))),
            ("cg_cutoff", FloatArg),
            ("aa_cutoff", FloatArg),
            ("render", BoolArg),
        ],
        synopsis="Analyze microtubule protofilament 3D geometry and render 4-layer vector overlays.",
    )
    register("mtgeom analyze", desc, mtgeom_analyze_cmd, logger=logger)
