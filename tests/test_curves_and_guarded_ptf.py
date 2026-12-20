import numpy as np
import pytest

from mtgeom.curves import ProtofilamentCurve, calibrate_lattice_zigzag, dezigzag_segment
from mtgeom.geometry import evaluate_frame_geometry
from mtgeom.synthetic import generate_synthetic_13pf_centroids
from mtgeom.topology import analyze_stage0_topology
from test_v61_acceptance import _mock_baseline


def test_odd_zigzag_calibration_and_removal():
    points, subtypes, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=5)
    topology = analyze_stage0_topology(points, subtypes)
    np.testing.assert_allclose(calibrate_lattice_zigzag(topology, points), 0, atol=1e-10)
    for pf in topology.protofilaments:
        seg = pf.contiguous_segments[0]
        radial = points[seg].mean(axis=0) - topology.axis_origin_nm
        radial -= (radial @ topology.axis_unit) * topology.axis_unit
        radial /= np.linalg.norm(radial)
        points[seg] += ((-1.0) ** np.arange(len(seg)))[:, None] * 0.1 * radial
    d0 = calibrate_lattice_zigzag(topology, points)
    np.testing.assert_allclose(d0, [0.1, 0], atol=0.002)
    seg = topology.protofilaments[0].contiguous_segments[0]
    radial = points[seg].mean(axis=0) - topology.axis_origin_nm
    radial -= (radial @ topology.axis_unit) * topology.axis_unit
    cleaned = dezigzag_segment(points[seg], radial, d0)
    assert np.ptp(np.linalg.norm(cleaned[:, :2], axis=1)) < 0.002


@pytest.mark.parametrize('n', [2, 3, 4, 5, 8])
def test_curve_guardrails_and_cutoff(n):
    z = np.arange(n) * 4.0
    points = np.column_stack((0.01 * z ** 2, np.zeros(n), z))
    curve = ProtofilamentCurve(points, monomer_rise_nm=4.0)
    assert curve.cutoff_nm == 18.0
    assert curve.sample().shape == ((n - 1) * 8 + 1, 3)
    assert curve.edf == 2 if n == 2 else curve.edf >= 3 - 1e-6
    assert np.isnan(curve.curvature(0)).all() if n == 2 else np.isfinite(curve.curvature(0)).all()
    assert ProtofilamentCurve(points, curve_cutoff_nm=7).cutoff_nm == 7


def test_curve_overhang_and_terminal_kick():
    angle = np.deg2rad(120)
    direction = np.array([np.sin(angle), 0, np.cos(angle)])
    points = np.arange(8)[:, None] * 4 * direction
    curve = ProtofilamentCurve(points, monomer_rise_nm=4)
    assert np.degrees(np.arccos(curve.tangent(curve.length)[2])) == pytest.approx(120)
    points[-1, 1] += 10
    kicked = ProtofilamentCurve(points, monomer_rise_nm=4)
    assert kicked.rmse_fit_nm > curve.rmse_fit_nm + 0.1
    assert kicked.kink_warning == (kicked.rmse_fit_nm > 0.25)


def test_banana_ptf_remains_circular():
    points, subtypes, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=10, bend_curvature_nm_inv=1/50)
    topology = analyze_stage0_topology(points, subtypes)
    frame = evaluate_frame_geometry(0, 0., points, None, topology, user_baseline=_mock_baseline(topology, 11.13), slice_mode='local_ptf')
    assert frame.summary_card['e_memet_max'] < 0.03
    assert frame.centerline_fallback_reason is None



