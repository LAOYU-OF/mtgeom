"""Regression cases for the trajectory and reference checks in mtgeom 0.6.1."""

import struct

import numpy as np
import pytest

from mtgeom.io_readers import DCDTrajectoryReader, load_structure, load_timeline_ns
from mtgeom.pipeline import analyze_static, analyze_trajectory
from mtgeom.synthetic import generate_synthetic_13pf_centroids, write_synthetic_dcd, write_synthetic_pdb


@pytest.fixture
def sample(tmp_path):
    points, types, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=6)
    pdb = write_synthetic_pdb(tmp_path / "tube.pdb", points, types, atom_name="BB", atoms_per_monomer=110)
    xyz_a = load_structure(pdb).coords_nm * 10
    return pdb, xyz_a


def test_reference_matches_monomers_by_id(sample, tmp_path):
    pdb, _ = sample
    blocks = pdb.read_text(encoding="utf-8").split("TER\n")
    ref = tmp_path / "reordered.pdb"
    ref.write_text("TER\n".join([*reversed(blocks[:-1]), blocks[-1]]), encoding="utf-8")
    baseline = analyze_static(pdb, ref_path=pdb).frame_results[0].summary_card
    reordered = analyze_static(pdb, ref_path=ref).frame_results[0].summary_card
    assert reordered["Q_lat_mean"] == pytest.approx(baseline["Q_lat_mean"])


def test_anchored_axis_and_labels_follow_rigid_rotation(sample, tmp_path):
    pdb, xyz = sample
    angle = np.deg2rad(35)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    shift = np.array([150, -25, 12])
    moved = xyz @ rotation.T + shift
    dcd = write_synthetic_dcd(tmp_path / "moved.dcd", [xyz, moved])
    result = analyze_trajectory(pdb, dcd, traj_length_unit="A", out_dir=tmp_path / "out", export_chimerax=True)
    first, last = result.frame_results
    assert max(abs(row["theta_rad_deg"]) for row in last.pf_metrics) < 1e-4
    assert max(abs(row["delta_d_perp_max_nm"]) for row in last.interface_metrics) < 1e-5
    np.testing.assert_allclose(last.axis_unit, rotation @ first.axis_unit, atol=1e-6)
    np.testing.assert_allclose(last.axis_origin_nm, rotation @ first.axis_origin_nm + shift / 10, atol=1e-6)
    snap = DCDTrajectoryReader(result.output_files["chimerax_frame_dcd"], length_unit="A")
    assert snap.n_frames == 1
    np.testing.assert_allclose(snap.read_frame_nm(0), moved / 10, atol=2e-6)


def test_timeline_requires_all_frames_in_order(sample, tmp_path):
    pdb, xyz = sample
    dcd = write_synthetic_dcd(tmp_path / "three.dcd", [xyz] * 3)
    timeline = tmp_path / "timeline.tsv"
    timeline.write_text("frame\ttime_ps\n1\t1000\n2\t1010\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2 rows for 3 trajectory frames"):
        analyze_trajectory(pdb, dcd, traj_length_unit="A", timeline_path=timeline)
    timeline.write_text("frame\ttime_ps\n1\t1000\n2\t1010\n3\t200\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_timeline_ns(timeline, 3)
    timeline.write_text("frame\ttime_ps\n1\t0\n2\t10\n3\t110\n", encoding="utf-8")
    res = analyze_trajectory(pdb, dcd, traj_length_unit="A", timeline_path=timeline)
    assert [fr.time_ns for fr in res.frame_results] == pytest.approx([0, 0.010, 0.110])


def test_no_frames_and_corrupt_records_are_explicit(sample, tmp_path):
    pdb, xyz = sample
    dcd = write_synthetic_dcd(tmp_path / "three.dcd", [xyz] * 3)
    with pytest.raises(ValueError, match="No trajectory frames selected from 3"):
        analyze_trajectory(pdb, dcd, traj_length_unit="A", start=9)
    reader = DCDTrajectoryReader(dcd, length_unit="A")
    data = bytearray(dcd.read_bytes())
    struct.pack_into("<i", data, reader.data_offset + reader.frame_bytes, 4)
    dcd.write_bytes(data)
    with pytest.raises(ValueError, match="Frame 1 axis 0 byte count mismatch"):
        analyze_trajectory(pdb, dcd, traj_length_unit="A")


def test_no_native_lateral_interfaces(tmp_path):
    points, types, _ = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=6, missing_slots=tuple(i for i in range(13) if i not in (0, 5))
    )
    pdb = write_synthetic_pdb(tmp_path / "fragments.pdb", points, types, atom_name="BB", atoms_per_monomer=110)
    xyz = load_structure(pdb).coords_nm * 10
    dcd = write_synthetic_dcd(tmp_path / "fragments.dcd", [xyz] * 8)
    result = analyze_trajectory(pdb, dcd, traj_length_unit="A", ref_window=(0, 0.5))
    assert len(result.frame_results) == 8
    assert result.lateral_events == []
    assert result.event_provenance["lateral"]["n_tests"] == 0
