"""Unit & regression tests for Stage 0 canonical topology detection and 3-panel Figure S1."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pytest

from mtgeom import plotting
from mtgeom.io_readers import _AA3_TO_1, load_structure
from mtgeom.pipeline import analyze_static
from mtgeom.synthetic import generate_synthetic_13pf_centroids, write_synthetic_pdb
from mtgeom.topology import analyze_stage0_topology, compute_monomer_polarity_vectors


def _generate_lefthanded_13_3(
    *,
    n_monomers_per_pf: int = 12,
    missing_slots: tuple[int, ...] = (),
    truncated_slots: dict[int, tuple[int, int]] | None = None,  # slot -> (start_ax, stop_ax)
    azimuth_offset_deg: float = 0.0,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Build a canonical left-handed 13_3 microtubule (clockwise viewed from +end, dz > 0)."""
    n_pf = 13
    r0 = 11.13
    rise = 4.07
    stagger = 0.938
    z_mid = 0.5 * (n_monomers_per_pf - 1) * rise
    off_rad = np.deg2rad(azimuth_offset_deg)
    trunc = truncated_slots or {}

    coords: list[np.ndarray] = []
    subtypes: list[str] = []
    labels: list[str] = []

    for slot in range(n_pf):
        if slot in missing_slots:
            continue
        # Left-handed 13_3: increasing slot goes clockwise viewed from +end (decreasing azimuth)
        phi = off_rad - 2.0 * np.pi * slot / float(n_pf)
        ax_lo, ax_hi = trunc.get(slot, (0, n_monomers_per_pf))
        for ax in range(ax_lo, ax_hi):
            z = ax * rise + slot * stagger - z_mid
            coords.append(np.array([r0 * np.cos(phi), r0 * np.sin(phi), z], dtype=np.float64))
            sub = "alpha" if (ax % 2 == 0) else "beta"
            subtypes.append(sub)
            dimer_idx = (ax // 2) + 1
            labels.append(f"{slot + 1:02d}{dimer_idx}{'A' if sub == 'alpha' else 'B'}")

    return np.asarray(coords, dtype=np.float64), subtypes, labels


def test_stage0_canonical_clockwise_and_seam_locked_numbering():
    """Left-handed 13_3 MT rotated by an arbitrary angle must lock Seam=PF13-PF01 and CW PF01..PF13."""
    pts, subtypes, labels = _generate_lefthanded_13_3(n_monomers_per_pf=8, azimuth_offset_deg=123.4)
    topo = analyze_stage0_topology(pts, subtypes, monomer_labels=labels)
    rep = topo.integrity_report

    assert rep.branch_mode == "complete_13pf"
    assert rep.topology_class == "closed_cylinder(13)"
    assert rep.ring_direction == "cw_from_plus"
    assert topo.ring_direction == "cw_from_plus"
    assert topo.stagger_sign == pytest.approx(1.0)
    assert rep.seam_interface_id == "PF13-PF01"
    assert rep.missing_pf_slots == []
    assert rep.missing_pf_ids == []
    assert rep.truncated_protofilaments == []

    # Source mapping must map canonical PF01..PF13 1-to-1 with 011A..134B regardless of rotation
    assert rep.pf_source_mapping["PF01"] == "011A..014B"
    assert rep.pf_source_mapping["PF07"] == "071A..074B"
    assert rep.pf_source_mapping["PF13"] == "131A..134B"
    assert set(topo.ref_slot_azimuth_rad.keys()) == set(range(13))
    assert topo.ref_seam_azimuth_rad is not None


def test_stage0_preserves_missing_slot_pf_ids_and_seam(tmp_path: Path):
    """Deleting PF06 (slot 5) must preserve PF01..PF05, PF07..PF13 and keep Seam=PF13-PF01."""
    pts, subtypes, labels = _generate_lefthanded_13_3(
        n_monomers_per_pf=6,
        missing_slots=(5,),
        azimuth_offset_deg=47.0,
    )
    topo = analyze_stage0_topology(pts, subtypes, monomer_labels=labels)
    rep = topo.integrity_report

    assert rep.branch_mode == "incomplete_or_defective"
    assert rep.topology_class == "open_cylinder(12/13)"
    assert rep.n_protofilaments == 12
    assert rep.estimated_lattice_pf_count == 13
    assert rep.missing_pf_slots == [5]
    assert rep.missing_pf_ids == [6]
    assert rep.seam_interface_id == "PF13-PF01"
    assert [pf.pf_id for pf in topo.protofilaments] == [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
    assert rep.pf_source_mapping["PF05"] == "051A..053B"
    assert "PF06" not in rep.pf_source_mapping
    assert rep.pf_source_mapping["PF07"] == "071A..073B"
    assert rep.pf_source_mapping["PF13"] == "131A..133B"

    open_ifcs = [ifc for ifc in topo.interfaces if ifc.kind == "open_boundary"]
    assert len(open_ifcs) == 1
    assert open_ifcs[0].interface_id == "PF05-PF07"
    assert open_ifcs[0].missing_slots == 1

    # Missing slot 5 must be interpolated cleanly in ref_slot_azimuth_rad
    assert 5 in topo.ref_slot_azimuth_rad
    assert set(topo.ref_slot_azimuth_rad.keys()) == set(range(13))

    # Full static pipeline + S1/S2 + ChimeraX must handle non-contiguous pf_ids without error
    pdb = write_synthetic_pdb(tmp_path / "pf6_del.pdb", pts, subtypes, atoms_per_monomer=110, atom_name="BB")
    res = analyze_static(pdb, out_dir=tmp_path / "out_pf6", make_plots=True, export_chimerax=True)
    assert res.topology.integrity_report.missing_pf_ids == [6]
    assert Path(res.output_files["fig_S1_ring_map_png"]).exists()
    assert Path(res.output_files["chimerax_cxc"]).exists()


def test_stage0_detects_truncated_protofilaments_plus_and_minus():
    """Severe plus-end truncation (like G24 PF13) and minor minus-end truncation must be reported."""
    # Case 1: G24-like severe plus-end truncation on PF13 (2 of 12 monomers retained at minus end)
    pts_p, sub_p, lbl_p = _generate_lefthanded_13_3(
        n_monomers_per_pf=12,
        truncated_slots={12: (0, 2)},
        azimuth_offset_deg=-20.0,
    )
    topo_p = analyze_stage0_topology(pts_p, sub_p, monomer_labels=lbl_p)
    rep_p = topo_p.integrity_report
    assert rep_p.branch_mode == "incomplete_or_defective"
    assert rep_p.topology_class == "partially_open_cylinder(13, 1 truncated)"
    assert rep_p.seam_interface_id == "PF13-PF01"
    assert len(rep_p.truncated_protofilaments) == 1
    tr = rep_p.truncated_protofilaments[0]
    assert tr["pf_id"] == 13
    assert tr["slot_idx"] == 12
    assert tr["n_monomers"] == 2
    assert tr["expected_monomers"] == 12
    assert tr["missing_monomers"] == 10
    assert tr["missing_end"] == "plus"
    assert tr["missing_z_range_nm"][1] > tr["present_z_range_nm"][1]
    assert rep_p.pf_source_mapping["PF13"] == "131A..131B"

    # Case 2: Minor minus-end truncation (2 monomers removed from PF04 minus end)
    pts_m, sub_m, lbl_m = _generate_lefthanded_13_3(
        n_monomers_per_pf=10,
        truncated_slots={3: (2, 10)},
    )
    topo_m = analyze_stage0_topology(pts_m, sub_m, monomer_labels=lbl_m)
    rep_m = topo_m.integrity_report
    assert rep_m.branch_mode == "incomplete_or_defective"
    assert rep_m.topology_class == "closed_cylinder_tapered(13)"
    assert len(rep_m.truncated_protofilaments) == 1
    tr_m = rep_m.truncated_protofilaments[0]
    assert tr_m["pf_id"] == 4
    assert tr_m["missing_monomers"] == 2
    assert tr_m["missing_end"] == "minus"


def test_local_slice_interface_state_and_s1_three_panel_layout(tmp_path: Path, monkeypatch):
    """Link colors must reflect local slice state, and S1 must render 3 panels + placeholders + ZH/EN."""
    ifc = {
        "kind": "native_interface",
        "pairs": [
            {"axial_position_nm": -16.0, "state": "intact"},
            {"axial_position_nm": 0.0, "state": "warning"},
            {"axial_position_nm": 16.0, "state": "separated"},
        ],
    }
    assert plotting._interface_local_display_state(ifc, z_slice=-15.5, monomer_rise_nm=4.07) == "intact"
    assert plotting._interface_local_display_state(ifc, z_slice=0.5, monomer_rise_nm=4.07) == "warning"
    assert plotting._interface_local_display_state(ifc, z_slice=15.8, monomer_rise_nm=4.07) == "separated"
    assert plotting._interface_local_display_state(ifc, z_slice=40.0, monomer_rise_nm=4.07) == "open"

    # Build a G24-like truncated tube and inspect the generated 3-panel S1 figure
    pts, sub, _ = _generate_lefthanded_13_3(n_monomers_per_pf=10, truncated_slots={12: (0, 2)})
    pdb = write_synthetic_pdb(tmp_path / "trunc.pdb", pts, sub, atoms_per_monomer=110, atom_name="BB")
    res = analyze_static(pdb, out_dir=tmp_path / "out_trunc", make_plots=False)

    captured = {}

    def intercept(fig, out_base, vector_fmt):
        try:
            captured["n_axes"] = len(fig.axes)
            captured["n_cb_axes"] = len(fig.axes[3].child_axes)
            captured["ring_height"] = fig.axes[0].get_position().height
            captured["footer_height"] = fig.axes[3].get_position().height
            captured["panel_texts"] = [
                [t.get_text() for t in ax.texts] for ax in fig.axes[:3]
            ]
            captured["footer_text"] = " ".join(t.get_text() for t in fig.axes[3].texts)
            captured["all_text"] = " ".join(
                t.get_text() for ax in fig.axes for t in ax.texts
            )
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept)
    plotting.plot_s1_ring_map(res, tmp_path / "s1_en", lang="en")
    assert captured["n_axes"] == 4  # 3 ring panels + 1 slim compact footer bar
    assert captured["n_cb_axes"] == 2  # local ILR and radial tilt
    assert captured["footer_height"] <= 0.16
    assert captured["ring_height"] >= 4.0 * captured["footer_height"]
    assert "Parameter Key" not in captured["all_text"]
    # Minus panel has PF13 present (no asterisk) or absent; Mid and Plus MUST show PF13* placeholder
    assert "PF13*" in captured["panel_texts"][1]
    assert "PF13*" in captured["panel_texts"][2]
    assert all("★ Seam" in texts for texts in captured["panel_texts"])
    assert "e_{\\max}" in captured["footer_text"]
    assert "ILR" in captured["footer_text"]
    assert "PF13" in captured["footer_text"]

    # Also verify Chinese labels render cleanly without errors
    monkeypatch.undo()
    files_zh = plotting.plot_s1_ring_map(res, tmp_path / "s1_zh", lang="zh")
    assert Path(files_zh["s1_zh_png"]).exists()
    assert Path(files_zh["s1_zh_pdf"]).exists()


def test_monomer_structural_vote_overrides_blunt_cut_pf_ends():
    pts, subtypes, labels = _generate_lefthanded_13_3(n_monomers_per_pf=18)
    # Cut the helical lattice with two shared axial planes, then shorten PF13 at its plus end.
    keep = (pts[:, 2] >= -15.5) & (pts[:, 2] < 8.3)
    pf13_indices = np.flatnonzero(keep[-18:]) + len(pts) - 18
    keep[pf13_indices[2:]] = False
    subtypes = np.array(subtypes)
    kept_types = [types[mask] for types, mask in zip(subtypes.reshape(13, 18), keep.reshape(13, 18))]
    votes = Counter(types[0] for types in kept_types if len(types) % 2 == 0)
    assert votes == {"alpha": 4, "beta": 7}

    pts, subtypes, labels = pts[keep], subtypes[keep], np.array(labels)[keep]
    inverted = analyze_stage0_topology(pts, subtypes, monomer_labels=labels)
    assert inverted.axis_unit[2] < 0
    assert inverted.integrity_report.polarity_source == "sequence_dimer_ends"

    vectors = np.tile([0.0, 0.0, 2.65], (len(pts), 1))
    vectors[0] = np.nan
    vectors[1] *= -1
    correct = analyze_stage0_topology(
        pts, subtypes, monomer_labels=labels, monomer_polarity_vectors=vectors
    )
    report = correct.integrity_report
    assert correct.axis_unit[2] > 0
    assert report.polarity_source == "monomer_t7_t4_structure"
    assert report.seam_interface_id == "PF13-PF01"
    truncation, = report.truncated_protofilaments
    assert truncation["pf_id"] == 13
    assert truncation["n_monomers"] == 2
    assert truncation["missing_end"] == "plus"

    mixed_signs = vectors.copy()
    mixed_signs[::2] *= -1
    for insufficient in (np.full_like(vectors, np.nan), vectors * 0.1, mixed_signs):
        fallback = analyze_stage0_topology(pts, subtypes, monomer_polarity_vectors=insufficient)
        assert fallback.integrity_report.polarity_source == "sequence_dimer_ends"


@pytest.mark.parametrize(
    ("atom_name", "subtype", "resid_offset", "motif_start", "motif_length", "motif_edit"),
    [
        ("CA", "alpha", 0, 141, 7, None),
        ("BB", "beta", 500, 139, 7, None),
        ("BB", "beta", 500, 139, 6, slice(139, 140)),
        ("CA", "alpha", 0, 141, 7, slice(141, 148)),
    ],
)
def test_monomer_polarity_uses_tubulin_sequence_and_skips_dummy_backbones(
    tmp_path, atom_name, subtype, resid_offset, motif_start, motif_length, motif_edit
):
    # Alpha and beta N-terminal sequences from chains A001/B001 of the 1771 CG topology.
    sequences = {
        "alpha": (
            "MRECISIHVGQAGVQIGNACWELYCLEHGIQPDGQMPSDKTIGGGDDSFNTFFSETGAGKHVPRAVFVDLEPTV"
            "IDEVRTGTYRQLFHPEQLITGKEDAANNYARGHYTIGKEIIDLVLDRIRKLADQCTGLQGFLVFHSFGGGTGS"
            "GFTSLLMERLSVDYGKKSKLEFSIYPAPQVSTAVVEPYNSILTTHTTLEHSDCAFMVDNEAIYDICRRNLDIE"
            "RPTYTNLNRLIGQIVSSITASLRFDGALNVDLTEFQTNLVPYPRIHFPLATYAPVISAEKAYHEQLSVAEITN"
            "ACFEPANQMVKCDPRHGKYMACCLLYRGDVVPKDVNAAIATIKTKRTIQFVDW"
        ),
        "beta": (
            "MREIVHLQAGQCGNQIGAKFWEVISDEHGIDPTGTYHGDSDLQLERINVYYNEATGGKYVPRAVLVDLEPGTM"
            "DSVRSGPFGQIFRPDNFVFGQSGAGNNWAKGHYTEGAELVDSVLDVVRKEAESCDCLQGFQLTHSLGGGTGSG"
            "MGTLLISKIREEYPDRIMNTFSVVPSPKVSDTVVEPYNATLSVHQLVENTDETYCIDNEALYDICFRTLKLTT"
            "PTYGDLNHLVSATMSGVTTCLRFPGQLNADLRKLAVNMVPFPRLHFFMPGFAPLTSRGSQQYRALTVPELTQQ"
            "MFDAKNMMAACDPRHGRYLTVAAVFRGRMSMKEVDEQMLNVQNKNSSYFVEW"
        ),
    }
    seq = list(sequences[subtype])
    if motif_length == 6:
        del seq[motif_edit]
    elif motif_edit is not None:
        seq[motif_edit] = "AAAAAAA"

    pdb = write_synthetic_pdb(
        tmp_path / "monomers.pdb", np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]]),
        [subtype, subtype], atoms_per_monomer=len(seq), atom_name=atom_name,
    )
    struct = load_structure(pdb, length_unit="A")
    real, dummy = struct.monomers
    aa1_to_3 = {one: three for three, one in _AA3_TO_1.items()}
    real = replace(real, resids=real.resids + resid_offset, resnames=[aa1_to_3[aa] for aa in seq])
    struct = replace(struct, monomers=[real, dummy])
    coords = struct.coords_nm.copy()
    coords[real.atom_indices] = 0.0
    coords[real.atom_indices[motif_start:motif_start + motif_length]] = [1.0, -2.5, 3.0]
    coords[real.atom_indices[motif_start + 103:motif_start + 118]] = [2.0, 1.0, 4.0]
    vectors = compute_monomer_polarity_vectors(struct, coords_nm=coords)
    np.testing.assert_allclose(vectors[0], [-1.0, -3.5, -1.0])
    assert np.isnan(vectors[1]).all()

    # Partial chains cannot vote when the T7/H8 landmark is incomplete.
    partial_length = motif_start + 117
    partial = replace(
        real, atom_indices=real.atom_indices[:partial_length],
        resids=real.resids[:partial_length], resnames=real.resnames[:partial_length],
    )
    assert np.isnan(compute_monomer_polarity_vectors(replace(struct, monomers=[partial]))).all()
