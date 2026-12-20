"""Comprehensive v6.1 acceptance test suite covering all 6 technical revisions."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mtgeom.baselines import build_user_reference_baseline, default_contact_profile
from mtgeom.chimerax_export import protofilament_labels
from mtgeom.events import detect_separation_events
from mtgeom.geometry import evaluate_frame_geometry
from mtgeom.graph import DynamicConnectivityAnalyzer, GraphEdge
from mtgeom.io_readers import DCDTrajectoryReader, load_structure
from mtgeom.pipeline import analyze_static, analyze_trajectory
from mtgeom.synthetic import (
    generate_synthetic_13pf_centroids,
    write_synthetic_dcd,
    write_synthetic_gro,
    write_synthetic_pdb,
)
from mtgeom.topology import analyze_stage0_topology
from mtgeom.units import UnitAmbiguityError, resolve_length_unit


# ---------------------------------------------------------------------------
# Revision 1: Parallel Transport Frame (PTF) Local Cross-Sections
# ---------------------------------------------------------------------------

def test_ptf_eliminates_false_flattening_on_bent_circular_tube():
    """Acceptance 1.5: Pure global banana bend must NOT trigger false flattening under local_ptf."""
    # 1. Straight circular
    c_str, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=10, bend_curvature_nm_inv=0.0, flattening_e=0.0)
    topo_s = analyze_stage0_topology(c_str, st)
    bl_s = _mock_baseline(topo_s, radius=11.13)
    res_str = evaluate_frame_geometry(0, 0.0, c_str, None, topo_s, user_baseline=bl_s, slice_mode="local_ptf")
    assert abs(res_str.summary_card["e_memet_max"]) < 0.02
    assert abs(res_str.summary_card["eta_max"] - 1.0) < 0.03

    # 2. Banana-bent circular (R_bend = 50 nm -> strong bend over 40 nm tube!)
    c_bent, st_b, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=10, bend_curvature_nm_inv=1.0 / 50.0, flattening_e=0.0
    )
    topo_b = analyze_stage0_topology(c_bent, st_b)
    bl_b = _mock_baseline(topo_b, radius=11.13)
    res_ptf = evaluate_frame_geometry(0, 0.0, c_bent, None, topo_b, user_baseline=bl_b, slice_mode="local_ptf")
    res_gz = evaluate_frame_geometry(0, 0.0, c_bent, None, topo_b, user_baseline=bl_b, slice_mode="global_z")

    # Under local_ptf, true circular bent tube stays circular (e ~ 0, eta ~ 1)!
    assert abs(res_ptf.summary_card["e_memet_max"]) < 0.03
    assert res_ptf.summary_card["eta_max"] < 1.06
    # Meanwhile naive global_z slicing suffers skew distortion at the bent ends!
    assert res_gz.summary_card["eta_max"] > res_ptf.summary_card["eta_max"]

    # 3 & 4. Bent + TRUE flattening (e_true = 0.20) at two different bend curvatures
    c_bf1, st1, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=10, bend_curvature_nm_inv=1.0 / 80.0, flattening_e=0.20
    )
    c_bf2, st2, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=10, bend_curvature_nm_inv=1.0 / 45.0, flattening_e=0.20
    )
    t1 = analyze_stage0_topology(c_bf1, st1)
    t2 = analyze_stage0_topology(c_bf2, st2)
    r1 = evaluate_frame_geometry(0, 0.0, c_bf1, None, t1, user_baseline=_mock_baseline(t1, 11.13), slice_mode="local_ptf")
    r2 = evaluate_frame_geometry(0, 0.0, c_bf2, None, t2, user_baseline=_mock_baseline(t2, 11.13), slice_mode="local_ptf")

    assert 0.17 <= r1.summary_card["e_memet_mean"] <= 0.23
    assert 0.17 <= r2.summary_card["e_memet_mean"] <= 0.23
    assert abs(r1.summary_card["e_memet_mean"] - r2.summary_card["e_memet_mean"]) < 0.03


# ---------------------------------------------------------------------------
# Stage 0 Incomplete Microtubules & Opposite-PF Curvature Decoupling
# ---------------------------------------------------------------------------

def test_stage0_complete_missing_pf_vacancy_and_arc():
    # Complete 13-PF
    c, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6)
    topo = analyze_stage0_topology(c, st)
    rep = topo.integrity_report
    assert rep.branch_mode == "complete_13pf"
    assert rep.n_protofilaments == 13
    assert rep.missing_pf_slots == []
    assert rep.internal_vacancies == []
    assert rep.seam_interface_id is not None

    # Missing whole PF (slot 12 removed)
    c_m, st_m, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6, missing_slots=[12])
    topo_m = analyze_stage0_topology(c_m, st_m)
    assert topo_m.integrity_report.branch_mode == "incomplete_or_defective"
    assert topo_m.integrity_report.n_protofilaments == 12
    assert any(i.kind == "open_boundary" for i in topo_m.interfaces)

    # Internal single-monomer vacancy in slot 5, axial 3 -> must be BRIDGED back into 13 PFs!
    c_v, st_v, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6, internal_vacancies=[(5, 3)])
    topo_v = analyze_stage0_topology(c_v, st_v)
    assert topo_v.integrity_report.n_protofilaments == 13
    assert len(topo_v.integrity_report.internal_vacancies) == 1
    assert topo_v.integrity_report.internal_vacancies[0]["missing_monomers"] == 1


def test_opposite_pf_curvature_decoupling():
    # 1. Pure global banana bend (R_bend = 60 nm -> kappa = 0.0167 nm^-1)
    c_b, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=8, bend_curvature_nm_inv=1.0 / 60.0)
    t_b = analyze_stage0_topology(c_b, st)
    r_b = evaluate_frame_geometry(0, 0.0, c_b, None, t_b, user_baseline=_mock_baseline(t_b, 11.13))
    cd_b = r_b.curvature_decomposition
    assert cd_b["available"] is True
    assert abs(cd_b["kappa_shaft_mag_nm_inv"] - (1.0 / 60.0)) < 0.004
    assert abs(cd_b["kappa_sym_nm_inv"]) < 0.004

    # 2. Pure symmetric radial flaring (kappa_sym = +0.02 nm^-1)
    c_f, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=8, symmetric_flare_kappa=0.02)
    t_f = analyze_stage0_topology(c_f, st)
    r_f = evaluate_frame_geometry(0, 0.0, c_f, None, t_f, user_baseline=_mock_baseline(t_f, 11.13))
    cd_f = r_f.curvature_decomposition
    assert cd_f["available"] is True
    assert cd_f["kappa_shaft_mag_nm_inv"] < 0.003
    assert abs(cd_f["kappa_sym_nm_inv"] - 0.02) < 0.004

    # 3. Single-side 2-PF flaring (slots 5, 6 flared; opposite side straight)
    c_s, st, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=8, single_side_flare_slots=[5, 6], single_side_flare_kappa=0.025
    )
    t_s = analyze_stage0_topology(c_s, st)
    r_s = evaluate_frame_geometry(0, 0.0, c_s, None, t_s, user_baseline=_mock_baseline(t_s, 11.13))
    cd_s = r_s.curvature_decomposition
    assert cd_s["available"] is True
    assert cd_s["kappa_shaft_mag_nm_inv"] < 0.006
    assert max(cd_s["per_pf_residual_nm_inv"].values()) > 0.015

    # 4. Small partial arc (only 4 adjacent PFs < 180 deg) -> must output available=False!
    c_a, st_a, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=8, missing_slots=list(range(4, 13)))
    t_a = analyze_stage0_topology(c_a, st_a)
    r_a = evaluate_frame_geometry(0, 0.0, c_a, None, t_a, user_baseline=_mock_baseline(t_a, 11.13))
    assert r_a.curvature_decomposition["available"] is False


# ---------------------------------------------------------------------------
# Revision 3: DCD Unit Enforcement & Format Equivalence
# ---------------------------------------------------------------------------

def test_dcd_unit_enforcement_and_format_equivalence(tmp_path: Path):
    # Unknown-unit DCD must NEVER silently convert
    with pytest.raises(UnitAmbiguityError):
        resolve_length_unit("dcd", length_unit="auto")

    c, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6)
    pdb_path = write_synthetic_pdb(tmp_path / "mt.pdb", c, st, atoms_per_monomer=110, length_unit="A")
    gro_path = write_synthetic_gro(tmp_path / "mt.gro", c, st, atoms_per_monomer=110)

    s_pdb = load_structure(pdb_path)
    s_gro = load_structure(gro_path)
    assert s_pdb.unit_provenance.source_length_unit == "A"
    assert s_gro.unit_provenance.source_length_unit == "nm"
    assert np.allclose(s_pdb.coords_nm, s_gro.coords_nm, atol=5e-3)

    # Write DCD in Angstroms AND DCD in nm; both must give identical nm coordinates when unit declared
    dcd_a = write_synthetic_dcd(tmp_path / "mt_A.dcd", [s_pdb.coords_nm * 10.0])
    dcd_nm = write_synthetic_dcd(tmp_path / "mt_nm.dcd", [s_pdb.coords_nm])

    with pytest.raises(UnitAmbiguityError):
        DCDTrajectoryReader(dcd_a, length_unit="auto")

    r_a = DCDTrajectoryReader(dcd_a, length_unit="A").read_frame_nm(0)
    r_nm = DCDTrajectoryReader(dcd_nm, length_unit="nm").read_frame_nm(0)
    assert np.allclose(r_a, s_pdb.coords_nm, atol=1e-4)
    assert np.allclose(r_nm, s_pdb.coords_nm, atol=1e-4)


# ---------------------------------------------------------------------------
# Revision 4: Dynamic Connectivity Graph G(t) — All 6 Acceptance Topologies
# ---------------------------------------------------------------------------

def test_dynamic_connectivity_graph_six_topologies():
    # Simple 8-monomer 2-PF patch:
    # PF1: 0(a)-1(b)-2(a)-3(b), PF2: 4(a)-5(b)-6(a)-7(b)
    subtypes = ["alpha", "beta", "alpha", "beta", "alpha", "beta", "alpha", "beta"]

    def _base_edges():
        return [
            # intra-dimer
            GraphEdge(0, 1, "intra-dimer", "intact"),
            GraphEdge(2, 3, "intra-dimer", "intact"),
            GraphEdge(4, 5, "intra-dimer", "intact"),
            GraphEdge(6, 7, "intra-dimer", "intact"),
            # inter-dimer
            GraphEdge(1, 2, "inter-dimer", "intact"),
            GraphEdge(5, 6, "inter-dimer", "intact"),
            # lateral
            GraphEdge(0, 4, "lateral", "intact"),
            GraphEdge(1, 5, "lateral", "intact"),
            GraphEdge(2, 6, "lateral", "intact"),
            GraphEdge(3, 7, "lateral", "intact"),
        ]

    # 1. Only longitudinal inter-dimer (1-2) broken; lateral intact -> NOT detached!
    eng = DynamicConnectivityAnalyzer(8, subtypes, core_anchor_nodes={0, 1, 4, 5})
    e1 = _base_edges()
    e1[4].state = "separated"
    r1 = eng.evaluate_edges(0, 0.0, e1)
    assert r1.N_detached == 0
    assert r1.N_longitudinally_separated == 1
    assert r1.N_lattice_attached_abnormal == 2

    # 2. Only lateral (2-6, 3-7) broken; longitudinal intact -> NOT detached!
    e2 = _base_edges()
    e2[8].state = "separated"
    e2[9].state = "separated"
    r2 = eng.evaluate_edges(1, 1.0, e2)
    assert r2.N_detached == 0
    assert r2.N_laterally_disconnected == 4

    # 3. Both lateral & longitudinal broken isolating single monomer 3 -> N_detached_monomer=1
    e3 = _base_edges()
    e3[1].state = "separated"  # 2-3
    e3[9].state = "separated"  # 3-7
    r3 = eng.evaluate_edges(2, 2.0, e3)
    assert r3.N_detached == 1
    assert r3.N_detached_monomer == 1
    assert r3.N_detached_components == 1

    # 4. Detached alpha-beta dimer {2, 3}
    e4 = _base_edges()
    e4[4].state = "separated"  # 1-2
    e4[8].state = "separated"  # 2-6
    e4[9].state = "separated"  # 3-7
    r4 = eng.evaluate_edges(3, 3.0, e4)
    assert r4.N_detached == 2
    assert r4.N_detached_dimer == 1
    assert r4.N_detached_components == 1

    # 5. Detached 4-monomer oligomer {2, 3, 6, 7}
    e5 = _base_edges()
    e5[4].state = "separated"  # 1-2
    e5[5].state = "separated"  # 5-6
    r5 = eng.evaluate_edges(4, 4.0, e5)
    assert r5.N_detached == 4
    assert r5.N_detached_oligomer == 1
    assert r5.N_detached_components == 1

    # 6. Reversible re-attachment back to intact
    r6 = eng.evaluate_edges(5, 5.0, _base_edges())
    assert r6.N_detached == 0
    assert any(ev["event"] == "fragment_reattached" for ev in r6.lifecycle_events)


# ---------------------------------------------------------------------------
# Revision 5: Event Statistics (Equilibrium FPR, Short Spike Rejection, Sustained & Rebound)
# ---------------------------------------------------------------------------

def test_event_statistics_fpr_spike_sustained_and_rebound():
    rng = np.random.default_rng(7)
    n_if, n_f = 13, 200
    times = np.arange(n_f, dtype=np.float64) * 0.1  # 0..19.9 ns

    # Base stationary equilibrium noise
    dd = rng.normal(0.0, 0.08, size=(n_if, n_f))
    q = np.clip(rng.normal(0.92, 0.03, size=(n_if, n_f)), 0.0, 1.0)
    ids = [f"PF{i+1:02d}-PF{(i+1)%13+1:02d}" for i in range(n_if)]
    kinds = ["Seam"] + ["B-lattice"] * 12

    # 1. Pure equilibrium -> 0 false events
    ev0, diag0, _ = detect_separation_events(
        family="lateral_interface", entity_ids=ids, lattice_kinds=kinds, neighbor_map={},
        delta_d_matrix=dd, q_matrix=q, sep_pairs_matrix=None,
        times_ns=times, ref_start_idx=0, ref_end_idx=50,
    )
    assert diag0.is_stationary is True
    assert len(ev0) == 0

    # 2. Short 2-frame spike (0.2 ns < 1.0 ns persistence) -> rejected!
    dd_sp, q_sp = dd.copy(), q.copy()
    dd_sp[0, 100:102] = 1.6
    q_sp[0, 100:102] = 0.02
    ev_sp, _, _ = detect_separation_events(
        family="lateral_interface", entity_ids=ids, lattice_kinds=kinds, neighbor_map={},
        delta_d_matrix=dd_sp, q_matrix=q_sp, sep_pairs_matrix=None,
        times_ns=times, ref_start_idx=0, ref_end_idx=50,
    )
    assert len(ev_sp) == 0

    # 3. Sustained separation on interface 0 from frame 100 onward + reversible separation on interface 3 [110..135]
    #    Plus partial contact retention on interface 5 (Q=0.20 >= 0.10) which must NOT trigger separation!
    dd_ev, q_ev = dd.copy(), q.copy()
    dd_ev[0, 100:] = 1.5
    q_ev[0, 100:] = 0.02
    dd_ev[3, 110:135] = 1.4
    q_ev[3, 110:135] = 0.04
    dd_ev[5, 110:160] = 1.5
    q_ev[5, 110:160] = 0.20
    evs, _, prov = detect_separation_events(
        family="lateral_interface", entity_ids=ids, lattice_kinds=kinds, neighbor_map={},
        delta_d_matrix=dd_ev, q_matrix=q_ev, sep_pairs_matrix=None,
        times_ns=times, ref_start_idx=0, ref_end_idx=50,
    )
    by_ent = {e.entity_id: e for e in evs}
    assert ids[0] in by_ent and by_ent[ids[0]].rebound_detected is False
    assert abs(by_ent[ids[0]].t_onset_ns - 10.0) <= 0.2
    assert ids[3] in by_ent and by_ent[ids[3]].rebound_detected is True
    assert ids[5] not in by_ent
    assert prov["n_total_tests"] > 0


# ---------------------------------------------------------------------------
# Revision 2 & 6: Independent AA/CG Q Profiles, User --ref Switching & Full Pipeline/Plots/CX
# ---------------------------------------------------------------------------

def test_end_to_end_user_ref_plots_and_chimerax(tmp_path: Path):
    c0, st, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6, radius_nm=11.13)
    c1, _, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=6, radius_nm=11.13, crack_slot_pair=(6, 7), crack_delta_nm=1.6
    )
    p_ref = write_synthetic_pdb(tmp_path / "ref.pdb", c0, st, atoms_per_monomer=110, atom_name="BB")
    p_end = write_synthetic_pdb(tmp_path / "end.pdb", c1, st, atoms_per_monomer=110, atom_name="BB")

    # Static with external user --ref + plots + ChimeraX
    res = analyze_static(
        p_end,
        ref_path=p_ref,
        out_dir=tmp_path / "out_static",
        make_plots=True,
        export_chimerax=True,
    )
    assert res.user_baseline.reference_source == "external_user_ref"
    assert res.contact_profile.contact_definition == "CG_BB"
    assert Path(res.output_files["fig_S1_ring_map_png"]).exists()
    assert Path(res.output_files["fig_S2_axial_heatmap_pdf"]).exists()
    cxc = Path(res.output_files["chimerax_cxc"]).read_text(encoding="utf-8")
    frame = res.frame_results[0]
    import csv
    from mtgeom.chimerax_export import export_chimerax_overlay

    for output, columns in {
        "per_pf_csv": {"theta_tip_tan_deg", "theta_tip_chord_deg", "s_phi_plus_end_nm", "delta_s_phi_plus_nm", "kappa_mean_nm_inv", "kappa_max_nm_inv", "curve_fit_rmse_nm", "curve_edf", "curve_cutoff_nm", "curve_kink_warning"},
        "per_interface_csv": {"alpha_ij_plus_deg", "alpha_ij_max_deg"},
        "timeseries_csv": {"centerline_fallback_reason"},
    }.items():
        with open(res.output_files[output], newline="", encoding="utf-8") as fh:
            assert columns <= set(next(csv.reader(fh)))

    frame.centerline_points_nm = [[0, 0, 0], [0, 0, 1], [1, 0, 2]]
    frame.pf_metrics[0]["curve_segments_nm"] = [[[0, 0, 0], [1, 0, 1], [1, 1, 2]]]
    overlay = export_chimerax_overlay(res, tmp_path / "curve_overlay")
    pf_bild = Path(overlay["chimerax_pf_lines_bild"]).read_text()
    axis_bild = Path(overlay["chimerax_axis_bild"]).read_text()
    assert ".sphere 10.000 0.000 10.000 2.2" in pf_bild
    assert ".cylinder 0.000 0.000 0.000 10.000 0.000 10.000 2.2" in pf_bild
    assert ".cylinder 0.000 0.000 10.000 10.000 0.000 20.000 3.5" in axis_bild
    assert ".cone 10.000 0.000 20.000 27.678 0.000 37.678 6.5" in axis_bild
    labels = list(protofilament_labels(frame, res.topology))
    assert {pf_id for pf_id, *_ in labels} == set(range(1, 14))
    seam = next(
        interface for interface in res.topology.interfaces
        if interface.interface_id == res.topology.integrity_report.seam_interface_id
    )
    assert {pf_id for pf_id, _, _, is_seam in labels if is_seam} == {seam.pf_i, seam.pf_j}
    for pf_id, anchor, label, _ in labels:
        tip = next(pm["plus_end_nm"] for pm in frame.pf_metrics if pm["pf_id"] == pf_id)
        assert (anchor - 10 * np.asarray(tip)) @ np.asarray(frame.axis_unit) == pytest.approx(20.0)
        assert f'text "{label}"' in cxc

    # Trajectory test with DCD explicit unit + all 5 trajectory plots
    s0 = load_structure(p_ref)
    s1 = load_structure(p_end)
    frames = [s0.coords_nm * 10.0] * 12 + [s1.coords_nm * 10.0] * 12
    dcd_p = write_synthetic_dcd(tmp_path / "traj.dcd", frames)
    res_t = analyze_trajectory(
        p_ref,
        dcd_p,
        traj_length_unit="A",
        ref_window=(0.0, 0.9),
        dt_ns_fallback=0.1,
        min_persistence_ns=0.5,
        out_dir=tmp_path / "out_traj",
        make_plots=True,
        export_chimerax=True,
    )
    assert res_t.summary_dict["unit_provenance_trajectory"]["source_length_unit"] == "A"
    assert res_t.contact_profile.reference_Q_mean is not None
    assert Path(res_t.output_files["fig_T1_overview_png"]).exists()
    assert Path(res_t.output_files["fig_T2_interface_kymograph_png"]).exists()
    assert Path(res_t.output_files["fig_T3_pf_kymograph_png"]).exists()


def _mock_baseline(topo, radius: float):
    from mtgeom.baselines import UserReferenceBaseline

    return UserReferenceBaseline(
        reference_source="self_structure_only",
        reference_path="synthetic",
        radius_nm=radius,
        radius_std_nm=0.0,
        lateral_inplane_mean_nm=float(2.0 * radius * np.sin(np.pi / 13.0)),
        lateral_inplane_std_nm=0.0,
        lateral_3d_mean_nm=float(np.hypot(2.0 * radius * np.sin(np.pi / 13.0), 0.938)),
        monomer_rise_nm=4.07,
        z_stagger_nm=0.938,
        protofilament_number=topo.integrity_report.n_protofilaments,
        estimated_lattice_pf_count=topo.integrity_report.estimated_lattice_pf_count,
    )
