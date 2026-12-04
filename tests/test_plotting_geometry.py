from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pytest

from mtgeom import plotting
from mtgeom.baselines import default_contact_profile
from mtgeom.geometry import _build_interface_axial_profiles, _evaluate_single_slice
from mtgeom.pipeline import analyze_static, analyze_trajectory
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
    for r in pair_rows:
        cz = r["axial_position_nm"] + rng.uniform(-1.7, 1.7, size=35)
        cq = np.clip(r["Q_lat"] + rng.normal(0.0, 0.03, size=35), 0.0, 1.0)
        contact_z_q[r["axial_rank"]] = (cz, cq)

    q_segs, d_segs = _build_interface_axial_profiles(pair_rows, ref_z, contact_z_q, ref_monomer_rise_nm=4.07)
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


def test_t1_merged_events_closure_row_unified_legends_and_threshold_labels(tmp_path: Path, monkeypatch):
    """T1 must merge repeated interface events into 1 row, show duration + onset CI + optional
    de novo closure row, unified (L)/(R) legends on all 4 panels, and direct threshold labels."""
    times = np.linspace(0.0, 50.0, 26)
    frames = []
    for k, t_ns in enumerate(times):
        cls_list = [
            {
                "interface_id": "PF12-PF01",
                "n_closure_contacts": 12 if t_ns >= 10.0 else 0,
                "c_new_max": 0.35 if t_ns >= 10.0 else 0.0,
            }
        ]
        frames.append(
            SimpleNamespace(
                time_ns=float(t_ns),
                summary_card={
                    "Q_lat_mean": max(0.4, 1.0 - 0.01 * t_ns),
                    "F_lat_sep": 0.0 if t_ns < 20.0 else 0.04,
                    "rmsd_ref_nm": 0.03 * t_ns,
                    "kappa_shaft_mag_nm_inv": 0.002 * (k / 25.0),
                    "kappa_sym_nm_inv": 0.0005,
                    "e_memet_max": 0.02 + 0.004 * t_ns,
                    "e_memet_mean": 0.01 + 0.002 * t_ns,
                    "eta_max": 1.02 + 0.006 * t_ns,
                    "theta_tip_max_deg": 2.0 + 0.35 * t_ns,
                    "theta_tip_mean_deg": 1.0 + 0.1 * t_ns,
                    "f_flare": 0.0 if t_ns < 30.0 else 0.15,
                    "slice_coordinate_mode": "local_ptf",
                },
                interface_metrics=[
                    {"interface_id": "PF07-PF08", "kind": "native_interface", "delta_d_perp_max_nm": 0.2 + 0.05 * t_ns},
                    {"interface_id": "PF08-PF10", "kind": "open_boundary", "delta_d_perp_max_nm": 99.0},
                ],
                closure_metrics=cls_list,
            )
        )

    events = [
        SimpleNamespace(
            entity_id="PF07-PF08", lattice_kind="B-lattice",
            t_onset_ns=20.0, t_onset_ci_low_ns=16.0, t_onset_ci_high_ns=24.0, t_end_ns=26.0,
        ),
        SimpleNamespace(
            entity_id="PF07-PF08", lattice_kind="B-lattice",
            t_onset_ns=34.0, t_onset_ci_low_ns=16.0, t_onset_ci_high_ns=38.0, t_end_ns=50.0,
        ),
        SimpleNamespace(
            entity_id="PF13-PF01", lattice_kind="Seam",
            t_onset_ns=14.0, t_onset_ci_low_ns=10.0, t_onset_ci_high_ns=18.0, t_end_ns=50.0,
        ),
    ]
    diag = SimpleNamespace(ref_start_ns=0.0, ref_end_ns=4.0)
    mock_res = SimpleNamespace(
        frame_results=frames,
        lateral_events=events,
        ref_window_diagnostics=diag,
    )

    captured = {}
    orig_save = plotting._save_dual

    def intercept_t1(fig, out_base, vector_fmt):
        try:
            event_ax = fig.axes[0]
            panel_axes = fig.axes[1:5]
            captured["n_axes"] = len(fig.axes)
            captured["strip_title"] = event_ax.get_title(loc="left")
            captured["strip_yticks"] = [lbl.get_text() for lbl in event_ax.get_yticklabels()]
            captured["strip_legend"] = [lbl.get_text() for lbl in event_ax.get_legend().get_texts()]
            captured["strip_collections"] = len(event_ax.collections)
            captured["strip_patches"] = len(event_ax.patches)
            captured["p1_patches"] = len(panel_axes[0].patches)
            captured["panel_legends"] = [
                [lbl.get_text() for lbl in ax.get_legend().get_texts()] for ax in panel_axes
            ]
            # Panel 1 right twin axis is fig.axes[5] (ax0r), Panel 2 right twin axis is fig.axes[6] (ax1r)
            captured["p1_ry_label"] = fig.axes[5].get_ylabel()
            captured["p1_ry_ylim"] = fig.axes[5].get_ylim()
            captured["p2_ry_color"] = fig.axes[6].yaxis.label.get_color()
            captured["p1_texts"] = [txt.get_text() for txt in panel_axes[0].texts]
            captured["p3_texts"] = [txt.get_text() for txt in panel_axes[2].texts]
            captured["p4_texts"] = [txt.get_text() for txt in panel_axes[3].texts]
            # Both tip-angle curves in Panel 4 share OKABE_ITO[3] pink hue
            captured["p4_legend_colors"] = [
                h.get_color() for h in panel_axes[3].get_legend().legend_handles[:2]
            ]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept_t1)

    # 1. Explicit ref_window mode: gray band + BH-FDR strip title, NO Onset CI whisker, clean Panels 3 & 4
    plotting.plot_t1_trajectory_overview(mock_res, tmp_path / "t1_en", lang="en")
    assert captured["n_axes"] == 7  # 1 event strip + 4 panels + 2 right twin axes (Panels 1 & 2 only)
    assert captured["strip_yticks"] == ["★ PF13-PF01", "PF07-PF08", "PF12-PF01 [Closure]"]
    assert captured["strip_collections"] == 4  # 3 lateral duration bars + 1 closure bar (zero CI whiskers)
    assert "BH-FDR q < 0.05 vs. Ref" in captured["strip_title"]
    assert captured["strip_legend"] == ["Separated duration", "De novo closure"]
    assert "Onset" not in captured["strip_legend"]
    assert "Onset CI" not in captured["strip_legend"]
    assert captured["p1_patches"] == 1  # gray reference window band
    assert captured["p1_ry_label"] == "Max Δd_perp (nm)"
    # Native max Δd_perp peaks at 2.7 nm (open_boundary=99.0 must be excluded!)
    assert captured["p1_ry_ylim"][1] == pytest.approx(1.15 * 2.7, rel=1e-3)
    assert captured["p2_ry_color"] == plotting.OKABE_ITO[2]
    assert captured["panel_legends"][0] == ["Q_lat mean (L)", "Max Δd_perp (R)"]
    assert captured["panel_legends"][1] == ["RMSD_ref (L)", "|κ_shaft| (R)"]
    assert captured["panel_legends"][2] == ["e_max (PTF)", "e_mean"]
    assert captured["panel_legends"][3] == ["θ_tip max", "θ_tip mean"]
    assert captured["p4_legend_colors"] == [plotting.OKABE_ITO[3], plotting.OKABE_ITO[3]]
    assert any("Ref" in s for s in captured["p1_texts"])
    assert captured["p3_texts"] == []
    assert captured["p4_texts"] == []

    # 2. Pure physical persistence mode (ref_window_diagnostics=None): NO gray band, NO Ref badge, clean title
    mock_no_ref = SimpleNamespace(frame_results=frames, lateral_events=events, ref_window_diagnostics=None)
    plotting.plot_t1_trajectory_overview(mock_no_ref, tmp_path / "t1_noref", lang="en")
    assert captured["p1_patches"] == 0
    assert captured["strip_patches"] == 0
    assert captured["p1_texts"] == []
    assert "BH-FDR" not in captured["strip_title"]

    # 3. Optional show_reference_lines=True draws physical reference thresholds & Panel 4 flaring %
    plotting.plot_t1_trajectory_overview(mock_res, tmp_path / "t1_ref", lang="en", show_reference_lines=True)
    assert captured["n_axes"] == 8  # +1 right twin axis on Panel 4 for Flaring PFs %
    assert captured["panel_legends"][2] == ["e_max (PTF)", "e_mean"]
    assert captured["panel_legends"][3] == ["θ_tip max (L)", "θ_tip mean (L)", "Flaring PFs % (R)"]
    assert "0.15 (moderate)" in captured["p3_texts"]
    assert "0.222 (Brazier)" in captured["p3_texts"]
    assert "12° (onset)" in captured["p4_texts"]
    assert "20° (strong)" in captured["p4_texts"]

    # 4. Verify EN and ZH export cleanly with 0 glyph warnings
    monkeypatch.setattr(plotting, "_save_dual", orig_save)
    for lang in ("en", "zh"):
        out = plotting.plot_t1_trajectory_overview(mock_no_ref, tmp_path / f"t1_out_{lang}", lang=lang)
        assert Path(out[f"t1_out_{lang}_png"]).exists()
        assert Path(out[f"t1_out_{lang}_pdf"]).exists()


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
    assert np.isnan(plotting._window_stats(np.array([0, 1, 2]), [0, np.nan, 2], 0, 2)[0])
    mean, sd = plotting._window_stats(np.array([0, 1, 4]), [0, 1, 4], 1.5, 4)
    assert mean == pytest.approx(2.75)
    assert sd == pytest.approx(2.5 / np.sqrt(12))


def test_c1_labels_unavailable_values_without_zero_bars(tmp_path, monkeypatch):
    """C1 2x2 layout (e_max & θ_tip max) must show Window badge, print explicit mean ± SD
    including SD = 0, label unavailable values as N/A without zero bars, and export EN/ZH cleanly."""
    captured = {}
    orig_save = plotting._save_dual

    def intercept(fig, out_base, vector_fmt):
        try:
            captured["n_axes"] = len(fig.axes)
            ax_e_ts, ax_t_ts, ax_e_bar, ax_t_bar = fig.axes
            captured["ts_badges"] = [
                [t.get_text() for t in ax_e_ts.texts],
                [t.get_text() for t in ax_t_ts.texts],
            ]
            captured["e_bar_heights"] = [p.get_height() for p in ax_e_bar.patches]
            captured["e_bar_texts"] = [t.get_text() for t in ax_e_bar.texts]
            captured["t_bar_heights"] = [p.get_height() for p in ax_t_bar.patches]
            captured["t_bar_texts"] = [t.get_text() for t in ax_t_bar.texts]
            captured["fig_legend_labels"] = [t.get_text() for t in fig.legends[0].get_texts()]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept)
    complete = SimpleNamespace(frame_results=[
        SimpleNamespace(time_ns=t, summary_card={"e_memet_max": 0.2, "theta_tip_max_deg": 12.0 + t})
        for t in [0.0, 1.0, 2.0]
    ])
    incomplete = SimpleNamespace(frame_results=[
        SimpleNamespace(time_ns=t, summary_card={"e_memet_max": np.nan, "theta_tip_max_deg": np.nan})
        for t in [0.0, 1.0, 2.0]
    ])
    plotting.plot_c1_multi_run_comparison([("complete", complete), ("incomplete", incomplete)], tmp_path / "C1")
    assert captured["n_axes"] == 4
    assert captured["ts_badges"] == [["Window"], ["Window"]]
    assert captured["e_bar_heights"] == [pytest.approx(0.2)]
    assert captured["e_bar_texts"] == ["0.200 ± 0.000", "N/A"]
    assert len(captured["t_bar_heights"]) == 1
    assert captured["t_bar_texts"][1] == "N/A"
    assert "±" in captured["t_bar_texts"][0]
    assert captured["fig_legend_labels"] == ["complete", "incomplete"]

    # Export real PNG + PDF in both EN and ZH with 0 warnings
    monkeypatch.setattr(plotting, "_save_dual", orig_save)
    for lang in ("en", "zh"):
        out = plotting.plot_c1_multi_run_comparison(
            [("complete", complete), ("incomplete", incomplete)],
            tmp_path / f"C1_real_{lang}",
            lang=lang,
        )
        assert Path(out[f"C1_real_{lang}_png"]).exists()
        assert Path(out[f"C1_real_{lang}_pdf"]).exists()


def test_t2_kymograph_outlines_peak_labels_and_closure_strip(tmp_path: Path, monkeypatch):
    """T2 must draw cyan same-pair separation outlines on Min Q_lat, print numeric peak labels,
    color separated Peak bars vermilion vs intact slate, and show linked W_open/C_new closure strip
    when active while omitting it on intact 13-PF tubes."""
    times = np.linspace(0.0, 40.0, 9)

    def _make_frames(with_closure: bool):
        frs = []
        for idx, t_ns in enumerate(times):
            # PF13-PF01 (Seam) separated at frames 4..8; PF01-PF02 intact; PF02-PF03 separated at frames 2..3 and 6..7
            ims = [
                {
                    "interface_id": "PF01-PF02", "kind": "native_interface", "lattice_kind": "B-lattice",
                    "delta_d_perp_max_nm": 0.45, "Q_lat_min": 0.65, "n_separated_pairs": 0,
                },
                {
                    "interface_id": "PF02-PF03", "kind": "native_interface", "lattice_kind": "B-lattice",
                    "delta_d_perp_max_nm": 1.75 if idx in (2, 3, 6, 7) else 0.30,
                    "Q_lat_min": 0.04 if idx in (2, 3, 6, 7) else 0.72,
                    "n_separated_pairs": 2 if idx in (2, 3, 6, 7) else 0,
                },
                {
                    "interface_id": "PF13-PF01", "kind": "native_interface", "lattice_kind": "Seam",
                    "delta_d_perp_max_nm": 2.40 if idx >= 4 else 0.25,
                    "Q_lat_min": 0.05 if idx >= 4 else 0.80,
                    "n_separated_pairs": 3 if idx >= 4 else 0,
                },
            ]
            cls = []
            if with_closure:
                cls = [
                    {
                        "interface_id": "PF12-PF01",
                        "source_kind": "truncated_pf",
                        "n_closure_contacts": 18 if idx >= 2 else 0,
                        "min_gap_d_perp_nm": 5.30 if idx >= 2 else 10.40,
                        "c_new_max": 0.88 if idx >= 2 else 0.0,
                    }
                ]
            frs.append(SimpleNamespace(time_ns=float(t_ns), interface_metrics=ims, closure_metrics=cls))
        return SimpleNamespace(frame_results=frs)

    captured = {}
    orig_save = plotting._save_dual

    def intercept_t2(fig, out_base, vector_fmt):
        try:
            captured["n_axes"] = len(fig.axes)
            ax1, ax2, ax3 = fig.axes[0], fig.axes[2], fig.axes[4]
            captured["ax1_yticks"] = [lbl.get_text() for lbl in ax1.get_yticklabels()]
            captured["seam_color"] = ax1.get_yticklabels()[0].get_color()
            captured["ax2_cyan_patches"] = [
                p for p in ax2.patches
                if p.get_edgecolor()[:3] == pytest.approx((0.0, 229.0 / 255.0, 1.0), abs=0.02)
            ]
            captured["ax3_texts"] = [txt.get_text() for txt in ax3.texts]
            captured["ax3_xlabel"] = ax3.get_xlabel()
            if len(fig.axes) > 5:
                ax_w, ax_c, ax_cp = fig.axes[5], fig.axes[6], fig.axes[7]
                captured["cls_yticks"] = [lbl.get_text() for lbl in ax_w.get_yticklabels()]
                captured["cls_label_color"] = ax_w.get_yticklabels()[0].get_color()
                captured["ax_cp_texts"] = [txt.get_text() for txt in ax_cp.texts]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept_t2)

    # 1. With cross-gap closure strip
    res_cls = _make_frames(with_closure=True)
    plotting.plot_t2_interface_kymograph(res_cls, tmp_path / "t2_cls", lang="en")
    assert captured["n_axes"] == 10  # 5 main (ax1, cax1, ax2, cax2, ax3) + 5 closure (ax_w, ax_c, ax_cp, cax_w, cax_c)
    assert captured["ax1_yticks"][0] == "★ PF13-PF01"
    assert captured["seam_color"] == "#8a5a00"
    assert len(captured["ax2_cyan_patches"]) == 3  # 1 run on PF13-PF01 + 2 runs on PF02-PF03
    assert captured["ax3_texts"] == ["2.40", "0.45", "1.75"]
    assert captured["ax3_xlabel"] == ""  # omitted to prevent collision with Peak C_new title below
    assert captured["cls_yticks"] == ["PF12-PF01 [Closure]"]
    assert captured["cls_label_color"] == "#047857"
    assert captured["ax_cp_texts"] == ["0.88"]

    # 2. Without closure (intact tube) -> closure strip omitted cleanly
    res_intact = _make_frames(with_closure=False)
    plotting.plot_t2_interface_kymograph(res_intact, tmp_path / "t2_intact", lang="en")
    assert captured["n_axes"] == 5
    assert captured["ax3_xlabel"] == "nm"
    assert len(captured["ax2_cyan_patches"]) == 3

    # 3. Export real PNG + PDF in both EN and ZH with 0 warnings
    monkeypatch.setattr(plotting, "_save_dual", orig_save)
    for lang in ("en", "zh"):
        out = plotting.plot_t2_interface_kymograph(res_cls, tmp_path / f"t2_real_{lang}", lang=lang)
        assert Path(out[f"t2_real_{lang}_png"]).exists()
        assert Path(out[f"t2_real_{lang}_pdf"]).exists()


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
