from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mtgeom import plotting
from mtgeom.geometry import _evaluate_single_slice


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


def test_axial_tiles_leave_unobserved_positions_empty():
    fig, ax = plt.subplots()
    try:
        mesh = plotting._axial_tiles(ax, [[(-8, 3, False), (8, -3, False)]], 3, "RdBu_r", None)
        edges = [(path.vertices[:, 0].min(), path.vertices[:, 0].max()) for path in mesh.get_paths()]
        assert edges == [(-9.5, -6.5), (6.5, 9.5)]
    finally:
        plt.close(fig)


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
    def intercept(fig, out_base, vector_fmt):
        try:
            ax = fig.axes[4]
            assert len(ax.patches) == 1
            assert ax.patches[0].get_height() == pytest.approx(0.2)
            assert [text.get_text() for text in ax.texts] == ["N/A"]
        finally:
            plt.close(fig)
        return {}

    monkeypatch.setattr(plotting, "_save_dual", intercept)
    complete = SimpleNamespace(frame_results=[
        SimpleNamespace(time_ns=t, summary_card={"e_memet_max": 0.2}) for t in [0, 1, 2]
    ])
    incomplete = SimpleNamespace(frame_results=[
        SimpleNamespace(time_ns=t, summary_card={"e_memet_max": np.nan}) for t in [0, 1, 2]
    ])
    plotting.plot_c1_multi_run_comparison([("complete", complete), ("incomplete", incomplete)], tmp_path / "C1")
