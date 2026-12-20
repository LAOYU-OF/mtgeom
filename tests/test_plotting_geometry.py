from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pytest

from mtgeom import plotting
from mtgeom.baselines import build_user_reference_baseline, default_contact_profile
from mtgeom.geometry import (
    _build_interface_axial_profiles,
    _evaluate_single_slice,
    build_native_contact_bank,
    evaluate_frame_geometry,
)
from mtgeom.pipeline import analyze_static, analyze_trajectory
from mtgeom.topology import analyze_stage0_topology
from mtgeom.synthetic import generate_synthetic_13pf_centroids, write_synthetic_dcd, write_synthetic_pdb


def test_heatmap_positions_follow_irregular_timestamps():
    times = np.array([0.0, 0.01, 0.02, 0.12, 0.22])
    fig, ax = plt.subplots()
    try:
        mesh = plotting._time_heatmap(ax, times, np.arange(5)[None, :], "viridis", None)
        bounds = mesh.get_coordinates()[0, :, 0]
        np.testing.assert_allclose(bounds, [0, 0.005, 0.015, 0.07, 0.17, 0.22])
        assert np.all(bounds[:-1] <= times)
        assert np.all(times <= bounds[1:])
    finally:
        plt.close(fig)


def test_cross_section_retains_measured_pf_positions_and_fit_orientation():
    theta = np.arange(13) * (2 * np.pi / 13)
    angle = np.deg2rad(33)
    c, s = np.cos(angle), np.sin(angle)
    points = np.column_stack([12 * np.cos(theta), 7 * np.sin(theta)]) @ np.array([[c, s], [-s, c]])
    points += [1.0, -0.5]
    section = _evaluate_single_slice(
        {i: np.r_[xy, 0] for i, xy in enumerate(points, 1)},
        np.zeros(3), np.array([0, 0, 1]), np.array([1, 0, 0]), np.array([0, 1, 0]), 11.1,
        coord_s=0, slice_mode="global_z",
    )
    assert section["valid_ellipse"]
    assert section["ellipse_angle_deg"] % 180 == pytest.approx(33)
    np.testing.assert_allclose(section["ellipse_center_xy_nm"], [1.0, -0.5], atol=1e-6)
    np.testing.assert_allclose(list(section["pf_xy_nm"].values()), points)
    assert plotting._interface_display_state({
        "kind": "native_interface", "pairs": [{"state": "intact"}, {"state": "warning"}],
    }) == "warning"


def test_continuous_axial_profiles_smooth_and_never_bridge_missing_gaps():
    # Two contiguous pair runs separated by a 2-monomer internal vacancy (gap > 1.6 * 4.07 nm)
    pair_rows = [
        {"axial_rank": 0, "axial_position_nm": -12.0, "d_perp_nm": 5.3, "Q_lat": 0.95, "state": "intact"},
        {"axial_rank": 1, "axial_position_nm": -8.0, "d_perp_nm": 5.4, "Q_lat": 0.80, "state": "intact"},
        {"axial_rank": 2, "axial_position_nm": 4.0, "d_perp_nm": 6.4, "Q_lat": 0.15, "state": "separated"},
        {"axial_rank": 3, "axial_position_nm": 8.0, "d_perp_nm": 6.6, "Q_lat": 0.05, "state": "separated"},
    ]
    ref_z = {r["axial_rank"]: r["axial_position_nm"] for r in pair_rows}
    # Dense bead-level native contacts around each pair
    rng = np.random.default_rng(7)
    contact_z_q = {}
    ref_contact_z_q = {}
    for r in pair_rows:
        cz = r["axial_position_nm"] + rng.uniform(-1.7, 1.7, size=35)
        cq = np.clip(r["Q_lat"] + rng.normal(0.0, 0.03, size=35), 0.0, 1.0)
        contact_z_q[r["axial_rank"]] = (cz, cq)
        ref_contact_z_q[r["axial_rank"]] = (cz, np.ones_like(cq))

    q_segs, d_segs = _build_interface_axial_profiles(
        pair_rows, ref_z, contact_z_q, ref_monomer_rise_nm=4.07,
        ref_contact_z_q_by_rank=ref_contact_z_q,
    )
    assert len(q_segs) == 2
    assert len(d_segs) == 2
    # Segment 1 covers minus run, Segment 2 covers plus run — gap (-5.9 .. +1.9) is NEVER bridged
    assert q_segs[0]["z_hi_nm"] < 0.0
    assert q_segs[1]["z_lo_nm"] > 0.0
    assert q_segs[0]["n_contacts"] == 70
    assert q_segs[1]["n_contacts"] == 70
    # Continuous smooth gradient within bounds [0, 1]
    q0 = np.asarray(q_segs[0]["q"])
    assert len(q0) >= 20
    assert np.all((q0 >= 0.0) & (q0 <= 1.0))
    assert np.max(np.abs(np.diff(q0))) < 0.05

    # Ribbon renderer must draw 2 separate meshes (leaving missing span empty/hatched) on pure white background
    fig, ax = plt.subplots()
    try:
        ifc = {
            "interface_id": "PF01-PF02",
            "kind": "native_interface",
            "lattice_kind": "B-lattice",
            "pairs": pair_rows,
            "axial_q_profile": q_segs,
            "axial_d_perp_profile": d_segs,
        }
        meshes, sigma = plotting._render_continuous_axial_ribbons(
            ax, [ifc], use_q=True, z_tube_lo=-14.0, z_tube_hi=10.0,
            rise_nm=4.07, cmap=plt.get_cmap("magma"), norm=Normalize(0.0, 1.0),
        )
        assert len(meshes) == 2
        assert sigma == pytest.approx(0.45 * 4.07, abs=0.05)
        assert ax.get_facecolor() == pytest.approx((1.0, 1.0, 1.0, 1.0))
    finally:
        plt.close(fig)


@pytest.mark.parametrize("resolution", ["CG", "AA"])
def test_lateral_q_tracks_replacement_core_contacts_and_excludes_tails(resolution):
    centroids, subtypes, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6)
    topology = analyze_stage0_topology(centroids, subtypes)
    interface = next(ifc for ifc in topology.interfaces if ifc.kind == "native_interface")
    pair = interface.pairs[len(interface.pairs) // 2]
    i, j = pair.monomer_i, pair.monomer_j
    midpoint = (centroids[i] + centroids[j]) / 2
    profile = default_contact_profile(resolution)
    cutoff = profile.native_contact_cutoff
    dist = cutoff - 0.1

    coords = np.repeat(centroids, 3, axis=0)
    monomers = [
        SimpleNamespace(atom_indices=np.arange(3 * k, 3 * k + 3),
                        selected_mask=np.array([True, True, False]))
        for k in range(len(centroids))
    ]
    a, b = monomers[i].atom_indices, monomers[j].atom_indices
    coords[a] = midpoint + [[0, 0, -1.5], [0, 0, 1.5], [0, 0, 4.0]]
    coords[b] = midpoint + [[dist, 0, -1.5], [dist, 0, 1.5], [2.0, 0, 4.0]]
    structure = SimpleNamespace(coords_nm=coords, monomers=monomers, selection_mode="core",
                                resolution=resolution, source_path="synthetic")
    baseline = build_user_reference_baseline(topology, structure, reference_source="trajectory_ref_frame")
    bank = build_native_contact_bank(structure, topology, profile)

    replacement = coords.copy()
    replacement[b[:2]] = coords[b[:2][::-1]]
    assert np.all(np.linalg.norm(replacement[a[:2]] - replacement[b[:2]], axis=1) > cutoff + 0.35)
    separated = coords.copy()
    separated[b] += [cutoff + 0.36, 0, 0]
    tails_touching = separated.copy()
    tails_touching[b[2]] = tails_touching[a[2]]

    for frame_idx, (frame, expected) in enumerate(
        [(coords, 1.0), (replacement, 1.0), (separated, 0.0), (tails_touching, 0.0)]
    ):
        result = evaluate_frame_geometry(
            frame_idx, float(frame_idx), centroids, frame, topology,
            user_baseline=baseline, contact_bank=bank,
        )
        metrics = next(row for row in result.interface_metrics if row["interface_id"] == interface.interface_id)
        row = next(row for row in metrics["pairs"] if row["axial_rank"] == pair.axial_rank)
        assert row["Q_lat"] == expected
        assert metrics["Q_lat_min"] == expected
        assert metrics["axial_q_profile"]
        for segment in metrics["axial_q_profile"]:
            np.testing.assert_array_equal(segment["q"], expected)


def test_s2_redesigned_renders_intact_with_ref_truncated_and_static_self_only(tmp_path: Path):
    # 1. Intact structure vs self ref -> populates real bead-level axial_q_profile
    pts_ref, sub_ref, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=8)
    pdb_ref = write_synthetic_pdb(tmp_path / "intact_ref.pdb", pts_ref, sub_ref, atoms_per_monomer=110, atom_name="BB")
    # Perturb plus-end outward flare slightly to produce realistic delta-R & Q_lat variation
    pts_def = pts_ref.copy()
    z_top = np.percentile(pts_def[:, 2], 70)
    mask_top = pts_def[:, 2] >= z_top
    pts_def[mask_top, 0] *= 1.12
    pts_def[mask_top, 1] *= 1.12
    pdb_def = write_synthetic_pdb(tmp_path / "intact_def.pdb", pts_def, sub_ref, atoms_per_monomer=110, atom_name="BB")

    prof = default_contact_profile("CG", native_contact_cutoff=2.2)
    res_q = analyze_static(pdb_def, ref_path=pdb_ref, contact_profile=prof, make_plots=False)
    fr_q = res_q.frame_results[0]
    assert fr_q.monomer_centroids_nm is not None
    assert fr_q.monomer_centroids_nm.shape == pts_def.shape
    native_profiles = [im["axial_q_profile"] for im in fr_q.interface_metrics if im["kind"] == "native_interface"]
    assert all(len(segs) == 1 for segs in native_profiles)
    assert all(segs[0]["n_contacts"] > 0 for segs in native_profiles)

    out_en = plotting.plot_s2_axial_dual_heatmap(res_q, tmp_path / "s2_q_en", lang="en")
    out_zh = plotting.plot_s2_axial_dual_heatmap(res_q, tmp_path / "s2_q_zh", lang="zh")
    assert Path(out_en["s2_q_en_png"]).exists() and Path(out_en["s2_q_en_pdf"]).exists()
    assert Path(out_zh["s2_q_zh_png"]).exists() and Path(out_zh["s2_q_zh_pdf"]).exists()

    # 2. Static self-only (no ref -> uses continuous d_perp_nm fallback) with truncated PF13
    # Keep first 2 monomers on PF13 (indices 12*8 .. 12*8+2) and drop last 6
    keep_idx = list(range(12 * 8)) + [12 * 8, 12 * 8 + 1]
    pdb_trunc = write_synthetic_pdb(
        tmp_path / "trunc_static.pdb",
        pts_ref[keep_idx],
        [sub_ref[i] for i in keep_idx],
        atoms_per_monomer=110,
        atom_name="BB",
    )
    res_self = analyze_static(pdb_trunc, make_plots=False)
    out_self_en = plotting.plot_s2_axial_dual_heatmap(res_self, tmp_path / "s2_self_en", lang="en")
    out_self_zh = plotting.plot_s2_axial_dual_heatmap(res_self, tmp_path / "s2_self_zh", lang="zh")
    assert Path(out_self_en["s2_self_en_png"]).exists()
    assert Path(out_self_zh["s2_self_zh_png"]).exists()


def test_cross_gap_closure_detection_and_s1_s2_rendering(tmp_path: Path, monkeypatch):
    """Truncated PF13 whose flanking PF12 and PF01 slide into contact at +end must report C_new(z) > 0."""
    # Build canonical left-handed 13_3 tube (10 monomers/PF) with PF13 truncated to 2 minus-end monomers
    n_mon = 10
    pts_full, sub_full, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=n_mon)
    keep_idx = list(range(12 * n_mon)) + [12 * n_mon, 12 * n_mon + 1]
    pts_ref = pts_full[keep_idx].copy()
    sub_ref = [sub_full[i] for i in keep_idx]

    # Create deformed frame where PF12 (slot 11) and PF01 (slot 0) slide together at the top 3 monomers (+end)
    # while remaining open in the middle (monomers 2..6).
    pts_closed = pts_ref.copy()
    for ax in range(n_mon - 3, n_mon):
        i_pf01 = 0 * n_mon + ax
        i_pf12 = 11 * n_mon + ax
        mid = 0.5 * (pts_closed[i_pf01] + pts_closed[i_pf12])
        dir_vec = pts_closed[i_pf12] - pts_closed[i_pf01]
        dir_vec /= np.linalg.norm(dir_vec) + 1e-12
        # Bring PF01 and PF12 centroids to 4.6 nm apart at +end (close enough for de novo contacts)
        pts_closed[i_pf01] = mid - 2.3 * dir_vec
        pts_closed[i_pf12] = mid + 2.3 * dir_vec

    pdb_ref = write_synthetic_pdb(tmp_path / "trunc_ref.pdb", pts_ref, sub_ref, atoms_per_monomer=110, atom_name="BB")
    pdb_cls = write_synthetic_pdb(tmp_path / "trunc_closed.pdb", pts_closed, sub_ref, atoms_per_monomer=110, atom_name="BB")

    prof = default_contact_profile("CG", native_contact_cutoff=2.2)
    res = analyze_static(pdb_cls, ref_path=pdb_ref, contact_profile=prof, make_plots=False)
    fr = res.frame_results[0]
    assert len(fr.closure_metrics) == 1
    cm = fr.closure_metrics[0]
    assert cm["source_kind"] == "truncated_pf"
    assert cm["n_closure_contacts"] > 0
    assert cm["c_new_max"] > 0.1
    assert np.isfinite(cm["min_gap_d_perp_nm"])
    assert cm["min_gap_d_perp_nm"] < 5.5
    assert len(cm["closure_pairs"]) >= 1

    # On the unclosed reference structure, W_open must be wide (> 8 nm)
    res_open = analyze_static(pdb_ref, ref_path=pdb_ref, contact_profile=prof, make_plots=False)
    cm_open = res_open.frame_results[0].closure_metrics[0]
    assert np.isfinite(cm_open["min_gap_d_perp_nm"])
    assert cm_open["min_gap_d_perp_nm"] > 8.0

    # Verify C_new(z) is high at +end (closed) and near zero in open mid gap
    z_prof = np.asarray(cm["closure_profile"]["z_nm"], dtype=np.float64)
    c_prof = np.asarray(cm["closure_profile"]["c_new"], dtype=np.float64)
    assert float(np.max(c_prof[z_prof > 6.0])) > 0.1
    assert float(np.min(c_prof[(z_prof > -10.0) & (z_prof < 0.0)])) < 0.05

    # Verify S1 draws emerald closure link on +end panel and includes Closure in legend
    captured_s1 = {}
    orig_save = plotting._save_dual

    def intercept_s1(fig, out_base, vector_fmt):
        try:
            plus_ax = fig.axes[2]
            captured_s1["plus_colors"] = [line.get_color() for line in plus_ax.lines]
            captured_s1["leg_labels"] = [
                t.get_text() for t in fig.axes[3].get_legend().get_texts()
            ]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept_s1)
    plotting.plot_s1_ring_map(res, tmp_path / "s1_closure", lang="en")
    assert "#059669" in captured_s1["plus_colors"]
    assert any("Closure" in lbl for lbl in captured_s1["leg_labels"])

    # Verify S1 & S2 render cleanly in EN and ZH with zero errors
    monkeypatch.setattr(plotting, "_save_dual", orig_save)
    for lang in ("en", "zh"):
        s1_out = plotting.plot_s1_ring_map(res, tmp_path / f"s1_cls_{lang}", lang=lang)
        s2_out = plotting.plot_s2_axial_dual_heatmap(res, tmp_path / f"s2_cls_{lang}", lang=lang)
        assert Path(s1_out[f"s1_cls_{lang}_png"]).exists()
        assert Path(s2_out[f"s2_cls_{lang}_png"]).exists()


def test_t1_t2_raw_panels(tmp_path, monkeypatch):
    frames = []
    for j, t in enumerate([0., .1, 2.]):
        frames.append(SimpleNamespace(time_ns=t, summary_card=dict(ILR_pct=[0,-35,15][j],
            T_nm_inv3=100+j,rmsd_ref_nm=j,kappa_shaft_mag_nm_inv=j/1000,
            e_memet_max=.5,e_memet_mean=.3,theta_tip_max_deg=20,theta_tip_mean_deg=10),
            interface_metrics=[dict(kind="native_interface",lattice_kind=kind,
                interface_id=label,ILR_pct=v) for kind,label,v in
                [("B-lattice","PF01-PF02",j),("Seam","PF13-PF01",-30*j)]]))
    res=SimpleNamespace(frame_results=frames)
    monkeypatch.setattr(plotting,"_save_dual",lambda fig,*a,**kw:fig)
    for lang in ("en","zh"):
        fig=plotting.plot_t1_trajectory_overview(res,tmp_path/"a",lang=lang)
        # 4 primary panels + 1 synced secondary y-axis for T on Panel 1
        assert len(fig.axes)==5
        assert [line.get_label() for line in fig.axes[1].lines] == ["管身曲率" if lang=="zh" else "Shaft curvature"]
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(),[0,.001,.002])
        np.testing.assert_equal(fig.axes[0].lines[0].get_ydata(),[0,-35,15])
        assert "T" in fig.axes[4].get_ylabel()
        assert "ILR" in fig.axes[0].get_ylabel()
        assert "RMSD" not in " ".join(ax.get_ylabel() + ax.get_title() for ax in fig.axes)
        fig.clear()
        fig=plotting.plot_t2_interface_kymograph(res,tmp_path/"b",lang=lang)
        assert len(fig.axes)==2 and not fig.axes[0].patches
        mesh,=fig.axes[0].collections
        assert mesh.cmap.name == "RdBu_r"
        assert mesh.norm(0)==.5 and mesh.norm.vmin<=-60 and mesh.norm.vmax>=100
        np.testing.assert_equal(mesh.get_array().reshape(2,3),[[0,-30,-60],[0,1,2]])
        assert "PF13" in fig.axes[0].get_yticklabels()[0].get_text()
        assert fig.axes[0].get_yticklabels()[0].get_color() == "#8a5a00"
        fig.clear()
    # Backward-compatibility fallback for legacy cached results containing only CRR_pct
    legacy_frames = [
        SimpleNamespace(time_ns=t, summary_card=dict(CRR_pct=[100, 125, 90][j],
            T_nm_inv3=[100.0, 125.0, 90.0][j], kappa_shaft_mag_nm_inv=0.0,
            e_memet_max=0.1, e_memet_mean=0.1, theta_tip_max_deg=1.0, theta_tip_mean_deg=1.0),
            interface_metrics=[dict(kind="native_interface", lattice_kind="Seam",
                interface_id="PF13-PF01", CRR_pct=[100, 125, 90][j])])
        for j, t in enumerate([0., 1., 2.])
    ]
    legacy_res = SimpleNamespace(frame_results=legacy_frames)
    fig = plotting.plot_t1_trajectory_overview(legacy_res, tmp_path / "legacy_t1", lang="en")
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [0.0, -25.0, 10.0])
    fig.clear()
    fig = plotting.plot_t2_interface_kymograph(legacy_res, tmp_path / "legacy_t2", lang="en")
    mesh, = fig.axes[0].collections
    np.testing.assert_allclose(mesh.get_array().reshape(1, 3), [[0.0, -25.0, 10.0]])
    fig.clear()
    assert not hasattr(plotting,"plot_c1_multi_run_comparison")


def test_contact_retention_weights_pbc_and_new_partners():
    from mtgeom.retention import Retention,weights,percent,loss_percent
    assert np.isnan(percent(10,0))
    assert np.isnan(loss_percent(10,0))
    assert weights(1.1)==0 and weights(.2)==weights(.46)
    assert weights(.9)==pytest.approx((.9**-3-1.1**-3)/3)
    pf=[SimpleNamespace(pf_id=i+1,monomer_indices=[i]) for i in range(3)]
    st=SimpleNamespace(resolution="CG",monomers=[SimpleNamespace(crr_indices=np.array(x))
        for x in ([0],[1,2],[3])])
    r=Retention(st,SimpleNamespace(protofilaments=pf))
    def evaluate(x):
        f=SimpleNamespace(summary_card={},interface_metrics=[dict(kind="native_interface",
            pf_i=i,pf_j=i+1,pairs=[dict(monomer_i=i-1,monomer_j=i)]) for i in (1,2)])
        r.add(f,np.array([[v,0,0] for v in x]),np.full(3,10.))
        return f
    first=evaluate([0,9.2,3,3.6])
    assert first.summary_card["ILR_pct"]==pytest.approx(0)
    final=evaluate([0,4,.5,6])
    assert final.interface_metrics[0]["ILR_pct"]==pytest.approx(100*(1-weights(.5)/weights(.8)))
    assert final.interface_metrics[1]["ILR_pct"]==pytest.approx(100)
    assert final.summary_card["ILR_pct"]==pytest.approx(100*(1-weights(.5)/(weights(.8)+weights(.6))))
    assert final.summary_card["T_gap_nm_inv3"]==0.0
    assert final.interface_metrics[0]["pairs"][0]["local_ILR_pct"]==pytest.approx(final.interface_metrics[0]["ILR_pct"])


def test_ilr_scheme_a_includes_gap_flanking_and_excludes_unrelated_pairs():
    from mtgeom.retention import Retention, weights

    # 3-PF system: PF1 (x=0), PF2 (x=0.8), PF3 (x=1.6)
    pfs = [SimpleNamespace(pf_id=i + 1, slot_idx=i, monomer_indices=[i]) for i in range(3)]
    st = SimpleNamespace(
        resolution="CG",
        monomers=[SimpleNamespace(crr_indices=np.array([i])) for i in range(3)],
    )

    def _run_case(interfaces, truncated):
        topo = SimpleNamespace(
            protofilaments=pfs,
            interfaces=interfaces,
            integrity_report=SimpleNamespace(
                estimated_lattice_pf_count=3,
                truncated_protofilaments=truncated,
            ),
        )
        r = Retention(st, topo)

        def eval_frame(xs):
            ifc_rows = [
                dict(
                    kind=ifc.kind,
                    pf_i=ifc.pf_i,
                    pf_j=ifc.pf_j,
                    pairs=[dict(monomer_i=ifc.pf_i - 1, monomer_j=ifc.pf_j - 1)],
                )
                for ifc in interfaces
            ]
            fr = SimpleNamespace(summary_card={}, interface_metrics=ifc_rows, warnings=[])
            r.add(fr, np.array([[v, 0.0, 0.0] for v in xs]))
            return fr

        f0 = eval_frame([0.0, 0.8, 1.6])
        # Frame 1: PF1 & PF3 come close (0.6 nm apart), PF2 moves far away (5.0 nm)
        f1 = eval_frame([0.0, 5.0, 0.6])
        return f0, f1

    # 1. Intact ring with only native (1,2) and (2,3): non-adjacent (1,3) collision is EXCLUDED
    intact_ifcs = [
        SimpleNamespace(kind="native_interface", pf_i=1, pf_j=2),
        SimpleNamespace(kind="native_interface", pf_i=2, pf_j=3),
    ]
    _, f1_intact = _run_case(intact_ifcs, [])
    assert f1_intact.summary_card["T_gap_nm_inv3"] == 0.0
    assert f1_intact.summary_card["T_nm_inv3"] == 0.0
    assert f1_intact.summary_card["ILR_pct"] == pytest.approx(100.0)

    # 2. open_boundary (PF1-PF3 flanking missing PF2): cross-gap S(1,3) IS INCLUDED in T & ILR
    open_ifcs = [
        SimpleNamespace(kind="native_interface", pf_i=1, pf_j=2),
        SimpleNamespace(kind="open_boundary", pf_i=1, pf_j=3),
    ]
    f0_open, f1_open = _run_case(open_ifcs, [])
    assert f0_open.summary_card["T_gap_nm_inv3"] == 0.0
    assert f1_open.summary_card["T_gap_nm_inv3"] == pytest.approx(weights(0.6))
    assert f1_open.summary_card["T_nm_inv3"] == pytest.approx(weights(0.6))
    assert f1_open.summary_card["ILR_pct"] == pytest.approx(100.0 * (1.0 - weights(0.6) / weights(0.8)))
    # open_boundary with s0=0 keeps ILR_pct as NaN rather than dividing by zero
    assert np.isnan(f1_open.interface_metrics[1]["ILR_pct"])
    assert f1_open.interface_metrics[1]["S_e_nm_inv3"] == pytest.approx(weights(0.6))

    # 3. Truncated PF2 (pf_id=2, slot_idx=1): flanking (PF1, PF3) IS INCLUDED even without open_boundary
    _, f1_trunc = _run_case(intact_ifcs, [{"pf_id": 2, "slot_idx": 1}])
    assert f1_trunc.summary_card["T_gap_nm_inv3"] == pytest.approx(weights(0.6))
    assert f1_trunc.summary_card["T_nm_inv3"] == pytest.approx(weights(0.6))
    assert f1_trunc.summary_card["ILR_pct"] == pytest.approx(100.0 * (1.0 - weights(0.6) / (2.0 * weights(0.8))))




def test_cg_threshold_110nm_and_optional_ref_window_modes(tmp_path: Path):
    """Verify CG lateral_sep_delta_nm=1.10 vs AA=1.00, lateral_Q_sep=0.10, and ref_window=None vs explicit ref_window."""
    assert default_contact_profile("CG").lateral_sep_delta_nm == pytest.approx(1.10)
    assert default_contact_profile("AA").lateral_sep_delta_nm == pytest.approx(1.00)
    assert default_contact_profile("CG").lateral_Q_sep == pytest.approx(0.10)
    assert default_contact_profile("AA").lateral_Q_sep == pytest.approx(0.10)

    pts_ref, sub_ref, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6)
    pdb = write_synthetic_pdb(tmp_path / "cg_ref.pdb", pts_ref, sub_ref, atoms_per_monomer=110, atom_name="BB")
    # Build 20-frame trajectory: frames 0..9 intact, frames 10..19 crack PF01-PF02 open by 2.2 nm
    from mtgeom.io_readers import load_structure
    st = load_structure(pdb)
    base_xyz = st.coords_nm * 10.0  # DCD in Angstroms
    frames_a = []
    for f in range(20):
        arr = base_xyz.copy()
        if f >= 10:
            # Shift PF01 (first 6 monomers) radially outward by 4.0 nm (40 A) so Δd_perp > 1.10 nm & Q < 0.10
            for m in st.monomers[:6]:
                arr[m.atom_indices, 0] += 40.0
        frames_a.append(arr)
    dcd = write_synthetic_dcd(tmp_path / "cg_crack.dcd", frames_a)

    # 1. Default ref_window=None -> pure physical persistence mode, no ref_window_diagnostics
    res_phys = analyze_trajectory(
        pdb, dcd, traj_length_unit="A", dt_ns_fallback=0.2, min_persistence_ns=0.6,
        ref_window=None, out_dir=tmp_path / "out_phys", make_plots=True,
    )
    assert res_phys.ref_window_diagnostics is None
    assert res_phys.event_provenance["lateral"]["detection_mode"] == "physical_persistence"
    assert res_phys.contact_profile.lateral_sep_delta_nm == pytest.approx(1.10)
    assert res_phys.contact_profile.lateral_Q_sep == pytest.approx(0.10)
    assert len(res_phys.lateral_events) >= 1
    assert all(ev.statistically_significant_bh is None for ev in res_phys.lateral_events)
    assert Path(res_phys.output_files["fig_T1_overview_png"]).exists()

    # 2. Explicit ref_window -> autocorrelation-aware BH-FDR mode with ref_window_diagnostics
    res_fdr = analyze_trajectory(
        pdb, dcd, traj_length_unit="A", dt_ns_fallback=0.2, min_persistence_ns=0.6,
        ref_window=(0.0, 1.8), out_dir=tmp_path / "out_fdr", make_plots=True,
    )
    assert res_fdr.ref_window_diagnostics is not None
    assert res_fdr.event_provenance["lateral"]["detection_mode"] == "ref_window_fdr"
    assert len(res_fdr.lateral_events) >= 1
    assert all(ev.statistically_significant_bh is True for ev in res_fdr.lateral_events)


def test_missing_values_are_not_filled_or_averaged_across():
    y = np.array([1.0, 2.0, np.nan, 8.0, 9.0])
    result = plotting._moving_average(y, 2)
    assert np.isnan(result[2])
    assert result[1] <= 2
    assert result[3] >= 8
    assert plotting._smoothing_window(np.r_[np.arange(80), 100.0], 40) == 1


def test_t3_pf_kymograph_dual_heatmaps_masking_and_final_bars(tmp_path: Path, monkeypatch):
    """T3 must render dual zero-centered RdBu_r heatmaps (θ_tip & ΔR_plus), bidirectional Final θ_tip
    bars with signed numeric labels, Seam-flank stars, and hatched masking for missing/missing-+end PFs."""
    times = np.linspace(0.0, 50.0, 6)

    def _make_t3_res(missing_pf_ids=(), missing_plus_pf_ids=()):
        missing_set = set(missing_pf_ids)
        frs = []
        for idx, t_ns in enumerate(times):
            pms = []
            for pid in range(1, 14):
                if pid in missing_set:
                    continue
                if pid == 1:
                    tip = 2.0 + 3.0 * idx
                    r_plus = 11.2 + 0.5 * idx
                elif pid == 5:
                    tip = -1.0 - 1.2 * idx
                    r_plus = 11.2 - 0.4 * idx
                elif pid == 10:
                    tip = -0.02  # near zero -> must format as "0.0", never "-0.0"
                    r_plus = 11.2
                else:
                    tip = 1.0 + 0.4 * idx
                    r_plus = 11.2 + 0.1 * idx
                pms.append(
                    {
                        "pf_id": pid,
                        "theta_rad_deg": tip * 0.5,
                        "theta_tip_deg": tip,
                        "radius_plus_end_nm": r_plus,
                    }
                )
            ims = [{"interface_id": "PF13-PF01", "pf_i": 13, "pf_j": 1, "lattice_kind": "Seam"}]
            frs.append(SimpleNamespace(time_ns=float(t_ns), pf_metrics=pms, interface_metrics=ims))
        trunc = [{"pf_id": pid, "missing_end": "plus"} for pid in missing_plus_pf_ids]
        rep = SimpleNamespace(missing_pf_ids=list(missing_pf_ids), truncated_protofilaments=trunc)
        topo = SimpleNamespace(integrity_report=rep, ref_radius_nm=11.2)
        bl = SimpleNamespace(radius_nm=11.2)
        return SimpleNamespace(frame_results=frs, topology=topo, user_baseline=bl)

    captured = {}
    orig_save = plotting._save_dual

    def intercept_t3(fig, out_base, vector_fmt):
        try:
            ax1, ax2, ax3 = fig.axes[0], fig.axes[2], fig.axes[4]
            captured["n_axes"] = len(fig.axes)
            captured["ax1_yticks"] = [lbl.get_text() for lbl in ax1.get_yticklabels()]
            captured["pf01_color"] = ax1.get_yticklabels()[0].get_color()
            captured["pf13_color"] = ax1.get_yticklabels()[-1].get_color()
            captured["ax1_patches"] = len(ax1.patches)
            captured["ax2_patches"] = len(ax2.patches)
            captured["ax1_texts"] = [txt.get_text() for txt in ax1.texts]
            captured["ax3_texts"] = [txt.get_text() for txt in ax3.texts]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept_t3)

    # 1. Intact 13-PF tube
    res_intact = _make_t3_res()
    plotting.plot_t3_pf_kymograph(res_intact, tmp_path / "t3_intact", lang="en")
    assert captured["n_axes"] == 5
    assert captured["ax1_yticks"][0] == "★ PF01"
    assert captured["ax1_yticks"][-1] == "★ PF13"
    assert captured["pf01_color"] == "#8a5a00"
    assert captured["pf13_color"] == "#8a5a00"
    assert captured["ax1_patches"] == 0
    assert captured["ax2_patches"] == 0
    assert "+17.0" in captured["ax3_texts"]
    assert "-7.0" in captured["ax3_texts"]
    assert "0.0" in captured["ax3_texts"]
    assert "-0.0" not in captured["ax3_texts"]

    # 2. Truncated +end (PF13) + whole missing PF (PF08) masking in EN and ZH
    res_def = _make_t3_res(missing_pf_ids=[8], missing_plus_pf_ids=[13])
    plotting.plot_t3_pf_kymograph(res_def, tmp_path / "t3_def_en", lang="en")
    assert len(captured["ax1_yticks"]) == 13
    assert captured["ax1_patches"] == 2
    assert captured["ax2_patches"] == 2
    assert captured["ax1_texts"] == ["missing PF", "missing +end"]
    assert captured["ax3_texts"].count("N/A") == 2
    assert captured["pf13_color"] == "#9a7b4f"

    plotting.plot_t3_pf_kymograph(res_def, tmp_path / "t3_def_zh", lang="zh")
    assert captured["ax1_texts"] == ["原丝缺失", "正端缺失"]

    # 3. Export real PNG + PDF in both EN and ZH with 0 warnings
    monkeypatch.setattr(plotting, "_save_dual", orig_save)
    for lang in ("en", "zh"):
        out = plotting.plot_t3_pf_kymograph(res_def, tmp_path / f"t3_real_{lang}", lang=lang)
        assert Path(out[f"t3_real_{lang}_png"]).exists()
        assert Path(out[f"t3_real_{lang}_pdf"]).exists()


def test_crr_box_tracks_each_dcd_frame(tmp_path):
    from mtgeom.io_readers import DCDTrajectoryReader
    import struct
    path=write_synthetic_dcd(tmp_path/"box.dcd",[np.zeros((2,3))]*2)
    reader = DCDTrajectoryReader(path,length_unit="A")
    binary = path.read_bytes()
    hdr = bytearray(binary[:reader.data_offset])
    struct.pack_into("<i",hdr,8+10*4,1)
    for i in range(2):
        start=reader.data_offset+i*reader.frame_bytes
        hdr.extend(struct.pack("<i6di",48,100+10*i,0,70,0,0,80,48))
        hdr.extend(binary[start:start+reader.frame_bytes])
    path.write_bytes(hdr)
    reader=DCDTrajectoryReader(path,length_unit="A")
    for i,_ in reader.iter_frames_nm():
        np.testing.assert_allclose(reader.box_nm,[10+i,7,8])
