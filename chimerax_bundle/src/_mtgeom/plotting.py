"""Publication-grade plotting module for mtgeom (S1, S2, T1, T2, T3, C1).

Standards:
- Dual export: 300 DPI PNG + editable vector PDF (or SVG) with TrueType font embedding.
- White background, no top/right spines, colorblind-safe colormaps (RdBu_r zero-centered,
  YlOrRd, reversed Q highlight, Okabe-Ito qualitative).
- Seam at 12 o'clock when visible (S1) and row 1 (S2/T2); unavailable measurements are gray.
- English default labels with optional `--lang zh` Chinese labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.ticker import MaxNLocator

# Okabe-Ito colorblind-safe qualitative palette
OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442",
]


def _configure_style(lang: Literal["en", "zh"] = "en") -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]


def _save_dual(fig, out_base: Path, vector_fmt: Literal["pdf", "svg"] = "pdf") -> dict[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    vec_path = out_base.with_suffix(f".{vector_fmt}")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(vec_path, bbox_inches="tight")
    plt.close(fig)
    return {f"{out_base.name}_png": str(png_path), f"{out_base.name}_{vector_fmt}": str(vec_path)}


def _ordered_interfaces_seam_top(interface_metrics: list[dict]) -> list[dict]:
    """Order interfaces so Seam sits at row 0, B-lattice follow in ring order, open_boundary at bottom."""
    native = [im for im in interface_metrics if im["kind"] == "native_interface"]
    opens = [im for im in interface_metrics if im["kind"] == "open_boundary"]
    seam_idx = next((i for i, im in enumerate(native) if im["lattice_kind"] == "Seam"), None)
    if seam_idx is not None:
        native = native[seam_idx:] + native[:seam_idx]
    return native + opens


def _moving_average(y: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    result = np.where(np.isfinite(arr), arr, np.nan)
    if window <= 1:
        return result
    boundaries = np.flatnonzero(np.diff(np.r_[False, np.isfinite(arr), False]))
    for start, stop in boundaries.reshape(-1, 2):
        segment = arr[start:stop]
        if len(segment) < window:
            continue
        kernel = np.ones(window)
        result[start:stop] = np.convolve(segment, kernel, "same") / np.convolve(
            np.ones(len(segment)), kernel, "same"
        )
    return result


def _smoothing_window(times, divisor):
    steps = np.diff(times)
    if len(steps) == 0 or not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9):
        return 1
    return max(1, len(times) // divisor)


def _time_cell_edges(times):
    if len(times) == 1:
        return np.asarray([times[0] - 0.5, times[0] + 0.5])
    # Interior edges are equidistant from their adjacent measured times.
    return np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]]


def _time_heatmap(ax, times, values, cmap, norm):
    rows = len(values)
    if not rows:
        values = np.full((1, len(times)), np.nan)
    edges = _time_cell_edges(times)
    mesh = ax.pcolormesh(edges, np.arange(len(values) + 1) - 0.5, values,
                         shading="flat", cmap=cmap, norm=norm, rasterized=True)
    ax.set(xlim=(edges[0], edges[-1]), ylim=(len(values) - 0.5, -0.5))
    ax.set_facecolor("#e9e9e9")
    if not rows:
        ax.text(0.5, 0.5, "No measurements", transform=ax.transAxes, ha="center", va="center")
    return mesh


def _ring_label_angles(xy):
    ordered = sorted((np.arctan2(point[1], point[0]), pf) for pf, point in xy.items())
    if not ordered:
        return []
    angles = np.asarray([angle for angle, _ in ordered])
    cut = int(np.argmax(np.diff(np.r_[angles, angles[0] + 2 * np.pi]))) + 1
    ordered = ordered[cut:] + ordered[:cut]
    original = np.unwrap([angle for angle, _ in ordered], period=2 * np.pi)
    original = original[0] + np.mod(original - original[0], 2 * np.pi)
    spread = original.copy()
    spacing = min(0.22, np.pi / len(ordered))
    for i in range(1, len(ordered)):
        spread[i] = max(spread[i], spread[i - 1] + spacing)
    spread -= np.mean(spread - original)
    return [(pf, angle) for (_, pf), angle in zip(ordered, spread)]


def plot_s1_ring_map(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Show the measured PF intersections and ellipse from the same section."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    topo = result.topology
    r0 = result.user_baseline.radius_nm
    pf_metrics = {row["pf_id"]: row for row in fr.pf_metrics}
    sections = [section for section in fr.slice_metrics if section.get("pf_xy_nm")]
    valid = [section for section in sections if section["valid_ellipse"]]
    candidates = valid or sections
    section = candidates[len(candidates) // 2] if candidates else None
    if section is not None:
        raw_xy = section["pf_xy_nm"]
        section_title = f"s = {section['s_nm']:.2f} nm"
    else:
        basis = np.asarray((fr.basis_e1, fr.basis_e2))
        origin = np.asarray(fr.axis_origin_nm)
        raw_xy = {pf: (row["centroid_nm"] - origin) @ basis.T for pf, row in pf_metrics.items()}
        section_title = "PF centroid projection" if lang == "en" else "原丝质心投影"

    seam = next((row for row in fr.interface_metrics if row["lattice_kind"] == "Seam"), None)
    angle = 0.0
    if seam and seam["pf_i"] in raw_xy and seam["pf_j"] in raw_xy:
        midpoint = np.asarray(raw_xy[seam["pf_i"]]) + raw_xy[seam["pf_j"]]
        if np.any(midpoint):
            angle = np.pi / 2 - np.arctan2(midpoint[1], midpoint[0])
    c, s = np.cos(angle), np.sin(angle)
    rotate = np.array([[c, -s], [s, c]])
    xy = {pf: rotate @ point for pf, point in raw_xy.items()}

    fig, (ax, details) = plt.subplots(1, 2, figsize=(7.09, 4.55),
                                     gridspec_kw={"width_ratios": [3, 1.25]}, constrained_layout=True)
    ax.set_aspect("equal", adjustable="box")
    details.set_axis_off()
    theta = np.linspace(0, 2 * np.pi, 240)
    ax.plot(r0 * np.cos(theta), r0 * np.sin(theta), "--", lw=0.8, color="#999999")
    extent = max([r0, *(np.linalg.norm(point) for point in xy.values())])
    handles = [Line2D([0], [0], color="#999999", ls="--", label="Reference radius" if lang == "en" else "参考半径")]
    if section and section["valid_ellipse"]:
        center = rotate @ section["ellipse_center_xy_nm"]
        ax.add_patch(Ellipse(center, 2 * section["a_nm"], 2 * section["b_nm"],
                             angle=section["ellipse_angle_deg"] + np.rad2deg(angle), fill=False,
                             ec="#202020", lw=1.25))
        extent = max(extent, np.linalg.norm(center) + section["a_nm"])
        handles.append(Line2D([0], [0], color="#202020", label="Fitted ellipse" if lang == "en" else "拟合椭圆"))

    colors = {"intact": "#55836b", "warning": "#d48500", "separated": "#b13a33", "open": "#808080"}
    names = ("Intact", "Warning", "Separated", "Open boundary") if lang == "en" else ("完整", "预警", "分离", "开放边界")
    used = set()
    for interface in fr.interface_metrics:
        p, q = interface["pf_i"], interface["pf_j"]
        if p not in xy or q not in xy:
            continue
        status = _interface_display_state(interface)
        used.add(status)
        points = np.array([xy[p], xy[q]])
        ax.plot(*points.T, lw=2 if status in ("warning", "separated") else 1.0,
                ls=":" if status == "open" else "-", color=colors[status], zorder=2)
    handles.extend(Line2D([0], [0], color=color, ls=":" if key == "open" else "-", label=name)
                   for (key, color), name in zip(colors.items(), names) if key in used)

    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)
    for pf, point in xy.items():
        tilt = pf_metrics[pf]["theta_rad_deg"]
        color = cmap(norm(np.clip(tilt, -20, 20))) if np.isfinite(tilt) else "#bbbbbb"
        ax.scatter(*point, s=36, color=color, edgecolors="#222222", linewidths=0.6, zorder=4)
        direction = point / max(float(np.linalg.norm(point)), 1e-9)
        if np.isfinite(tilt) and abs(tilt) > 2:
            tip = point + np.clip(tilt, -25, 25) * 0.16 * direction
            ax.annotate("", tip, xytext=point, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2})
            extent = max(extent, np.linalg.norm(tip))
    label_radius = max(1.0, float(extent)) * 1.2
    for pf, theta in _ring_label_angles(xy):
        direction = np.array([np.cos(theta), np.sin(theta)])
        x, y = label_radius * direction
        start = xy[pf]
        end = label_radius * 0.90 * direction
        ax.annotate("", end, xytext=start, zorder=3,
                    arrowprops={"arrowstyle": "-", "color": "#8d9297", "lw": 0.65,
                                "shrinkA": 0, "shrinkB": 4})
        ax.text(x, y, f"PF{pf:02d}", fontsize=7, ha="center", va="center", zorder=6)

    bend = fr.curvature_decomposition
    if bend.get("available") and bend["kappa_shaft_mag_nm_inv"] > 0.002:
        frame_basis = np.asarray((fr.basis_e1, fr.basis_e2))
        view_basis = np.asarray(section["slice_basis"]) if section else frame_basis
        vector = rotate @ view_basis @ frame_basis.T @ bend["kappa_shaft_vec_nm_inv"]
        if np.linalg.norm(vector) > 0:
            tip = vector * min(250, 6.0 / np.linalg.norm(vector))
            ax.annotate("", tip, xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": "#9a6500", "lw": 1.4})
            handles.append(Line2D([0], [0], color="#9a6500", label="Shaft bend" if lang == "en" else "管身弯曲"))

    summary = fr.summary_card
    gr = result.graph_results[frame_position]
    q = summary["Q_lat_mean"]
    q_label = f"{q:.3f}" if np.isfinite(q) else "N/A"
    seam_label = seam["interface_id"] if seam else "N/A"
    seam_term = "Seam" if lang == "en" else "接缝"
    omitted = sorted(set(pf_metrics) - set(xy))
    radius_term = "Mean R" if lang == "en" else "平均半径"
    summary_lines = [f"{seam_term}  {seam_label}", f"{radius_term}  {summary['radius_mean_nm']:.2f} nm",
                     f"Q_lat  {q_label}", f"N_det  {gr.N_detached}"]
    if omitted:
        header = "Outside slice" if lang == "en" else "截面外原丝"
        summary_lines.append(f"{header}\n" + ", ".join(f"PF{pf:02d}" for pf in omitted))
    details.text(0.05, 0.97, "\n".join(summary_lines), va="top", fontsize=8)
    details.legend(handles=handles, loc="center left", bbox_to_anchor=(0.0, 0.43),
                   frameon=False, handlelength=1.4)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=details.inset_axes([0.1, 0.14, 0.78, 0.036]),
                      orientation="horizontal", ticks=[-20, 0, 20], extend="both")
    cb.set_label("PF radial tilt (°)" if lang == "en" else "原丝径向倾角 (°)")

    limit = label_radius * 1.13
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x (nm)", ylabel="y (nm)")
    title = "S1  Cross-section and PF tilt" if lang == "en" else "S1  实测截面与原丝倾角"
    fig.suptitle(f"{title}  ·  t = {fr.time_ns:.3g} ns  ·  {section_title}", fontsize=10)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def _interface_display_state(interface):
    if interface["kind"] == "open_boundary":
        return "open"
    states = {pair["state"] for pair in interface["pairs"]}
    for state in ("separated", "warning", "intact"):
        if state in states:
            return state
    return "open"


def _axial_tiles(ax, rows, width, cmap, norm):
    patches, values, separated = [], [], []
    for row, cells in enumerate(rows):
        for position, value, is_separated in cells:
            if not np.isfinite(position):
                continue
            box = (position - width / 2, row - 0.42)
            if np.isfinite(value):
                patches.append(Rectangle(box, width, 0.84))
                values.append(value)
            if is_separated:
                separated.append(Rectangle(box, width, 0.84))
    tiles = PatchCollection(patches, cmap=cmap, norm=norm, linewidth=0)
    tiles.set_array(np.asarray(values))
    ax.add_collection(tiles)
    if separated:
        ax.add_collection(PatchCollection(separated, facecolors="none", edgecolors="#222222", linewidth=0.65))
    ax.set_ylim(max(len(rows), 1) - 0.5, -0.5)
    ax.set_facecolor("#dce0e3")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    return tiles


def plot_s2_axial_dual_heatmap(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Place discrete pair measurements on a common physical axial coordinate."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    pfs = fr.pf_metrics
    interfaces = _ordered_interfaces_seam_top(fr.interface_metrics)
    use_q = any(np.isfinite(p["Q_lat"]) for im in interfaces if im["kind"] == "native_interface"
                for p in im["pairs"])
    bending = [[(z, value, False) for z, value in zip(pm["dimer_bend_z_nm"], pm["dimer_rad_bends_deg"])]
               for pm in pfs]
    native = [[(pair["axial_position_nm"], pair["Q_lat"] if use_q else pair["d_perp_nm"],
                pair["state"] == "separated") for pair in im["pairs"]]
              if im["kind"] == "native_interface" else [] for im in interfaces]
    fig, (ax1, ax2) = plt.subplots(1, 2, sharex=True, figsize=(7.09, 3.8), constrained_layout=True)
    rise = result.user_baseline.monomer_rise_nm
    width = 0.78 * rise if np.isfinite(rise) and rise > 0 else 1.0
    tiles1 = _axial_tiles(ax1, bending, width, "RdBu_r", TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25))
    norm2 = Normalize(0, 1) if use_q else Normalize(4.8, 6.8)
    tiles2 = _axial_tiles(ax2, native, width, "magma" if use_q else "YlOrRd", norm2)

    z = [x for rows in (bending, native) for row in rows for x, _, _ in row if np.isfinite(x)]
    ax1.set_xlim((min(z) - width, max(z) + width) if z else (-1, 1))
    ax1.set_yticks(range(len(pfs)), [f"PF{row['pf_id']:02d}" for row in pfs])
    ax2.set_yticks(range(len(interfaces)), [
        ("★ " if im["lattice_kind"] == "Seam" else "") + im["interface_id"]
        + (" [Open]" if im["kind"] == "open_boundary" else "") for im in interfaces
    ], fontsize=7)
    ax1.set_title("Radial bending (°/dimer)" if lang == "en" else "径向弯曲 (°/二聚体)")
    if use_q:
        ax2.set_title("Lateral contact retention Q_lat" if lang == "en" else "横向接触保留率 Q_lat")
    else:
        ax2.set_title("Lateral distance (nm)" if lang == "en" else "横向距离 (nm)")
    fig.colorbar(tiles1, ax=ax1, fraction=0.045, pad=0.025, extend="both")
    fig.colorbar(tiles2, ax=ax2, fraction=0.045, pad=0.025, extend="neither" if use_q else "both")
    xlabel = "Axial position in nm (− → +)" if lang == "en" else "轴向位置 (nm，− → +)"
    for ax in (ax1, ax2):
        ax.set_xlabel(xlabel)
    fig.supxlabel("Gray = unavailable   ·   Black outline = separated"
                  if lang == "en" else "灰色表示无可用数据    ·    黑框表示分离", fontsize=7)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)



def plot_t1_trajectory_overview(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T1: 4-Panel Whole-MT Trajectory Overview (raw envelope + moving average)."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    win = _smoothing_window(t, 40)

    def _series(key: str) -> np.ndarray:
        return np.array(
            [float(fr.summary_card[key]) if fr.summary_card.get(key) is not None else np.nan for fr in result.frame_results],
            dtype=np.float64,
        )

    events = sorted(result.lateral_events, key=lambda event: (event.t_onset_ns, event.entity_id))
    if events:
        strip_height = 0.55 + 0.23 * len(events)
        fig, all_axes = plt.subplots(5, 1, figsize=(7.09, 6.8 + strip_height),
                                     sharex=True, constrained_layout=True,
                                     gridspec_kw={"height_ratios": [strip_height, 1.35, 1.35, 1.35, 1.35]})
        event_ax, *axes = all_axes
        event_ax.set_yticks(range(len(events)), [event.entity_id for event in events])
        event_ax.set_ylim(len(events) - 0.5, -0.5)
        event_ax.spines[["left", "bottom"]].set_visible(False)
        event_ax.tick_params(left=False, bottom=False)
        event_ax.set_title("Lateral opening onset and interval" if lang == "en" else "横向开裂起点及区间",
                           loc="left", fontsize=8.5)
        for i, event in enumerate(events):
            event_ax.hlines(i, event.t_onset_ci_low_ns, event.t_onset_ci_high_ns, color="#b13a33", lw=1.25)
            event_ax.plot(event.t_onset_ns, i, "o", color="#b13a33", ms=3)
    else:
        fig, axes = plt.subplots(4, 1, figsize=(7.09, 6.8), sharex=True, constrained_layout=True)

    diag = result.ref_window_diagnostics
    for ax in axes:
        if diag is not None:
            ax.axvspan(diag.ref_start_ns, diag.ref_end_ns, color="#EAEAEA", alpha=0.6, zorder=0)
        for event in events:
            ax.axvline(event.t_onset_ns, ls="--", lw=0.65, color="#b13a33", alpha=0.38, zorder=1)

    # Panel 1: Global Q_lat & F_lat_sep
    q_lat = _series("Q_lat_mean")
    f_sep = _series("F_lat_sep") * 100.0
    axes[0].plot(t, q_lat, color=OKABE_ITO[0], alpha=0.25, lw=0.7)
    axes[0].plot(t, _moving_average(q_lat, win), color=OKABE_ITO[0], lw=1.6, label="Q_lat mean")
    axes[0].set_ylabel("Q_lat", color=OKABE_ITO[0])
    axes[0].set_ylim(-0.05, 1.05)
    ax0r = axes[0].twinx()
    ax0r.spines["top"].set_visible(False)
    ax0r.plot(t, f_sep, color=OKABE_ITO[1], alpha=0.25, lw=0.7)
    ax0r.plot(t, _moving_average(f_sep, win), color=OKABE_ITO[1], lw=1.4, ls="-.", label="F_lat_sep (%)")
    ax0r.set_ylabel("Separated (%)", color=OKABE_ITO[1])
    title = "T1  Whole-microtubule dynamics" if lang == "en" else "T1  微管整体动态"
    fig.suptitle(title, fontsize=10)

    # Panel 2: RMSD_ref & Shaft Curvature / Symmetric Flaring Curvature
    rmsd = _series("rmsd_ref_nm")
    ks = _series("kappa_shaft_mag_nm_inv")
    ksym = _series("kappa_sym_nm_inv")
    axes[1].plot(t, rmsd, color=OKABE_ITO[0], alpha=0.25, lw=0.7)
    axes[1].plot(t, _moving_average(rmsd, win), color=OKABE_ITO[0], lw=1.6, label="RMSD_ref (nm)")
    axes[1].set_ylabel("RMSD (nm)", color=OKABE_ITO[0])
    ax1r = axes[1].twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(t, _moving_average(ks, win), color=OKABE_ITO[2], lw=1.4, label="|κ_shaft|")
    ax1r.plot(t, _moving_average(ksym, win), color=OKABE_ITO[3], lw=1.4, ls="--", label="κ_sym")
    ax1r.set_ylabel("Curvature (nm⁻¹)", color=OKABE_ITO[2])
    ax1r.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0, frameon=False, ncol=2)

    # Panel 3: Cross-section Flattening e_Memet (PTF) & eta_max
    emax = _series("e_memet_max")
    emean = _series("e_memet_mean")
    etamax = _series("eta_max")
    axes[2].plot(t, emax, color=OKABE_ITO[1], alpha=0.25, lw=0.7)
    mode = result.frame_results[0].summary_card.get("slice_coordinate_mode", "")
    axes[2].plot(t, _moving_average(emax, win), color=OKABE_ITO[1], lw=1.6,
                 label="e_max (PTF)" if mode == "local_ptf" else "e_max")
    axes[2].plot(t, _moving_average(emean, win), color=OKABE_ITO[4], lw=1.2, ls="--", label="e_mean")
    axes[2].axhline(0.15, ls=":", lw=0.9, color="#666666")
    axes[2].axhline(2.0 / 9.0, ls="--", lw=0.9, color="#B2182B")
    axes[2].set_ylabel("e_Memet")
    axes[2].legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0, frameon=False, ncol=2)
    ax2r = axes[2].twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(t, _moving_average(etamax, win), color=OKABE_ITO[5], lw=1.2, alpha=0.85)
    ax2r.set_ylabel("η_max (a/b)", color=OKABE_ITO[5])

    # Panel 4: Tip Flaring & Flaring Fraction
    tip_max = _series("theta_tip_max_deg")
    tip_mean = _series("theta_tip_mean_deg")
    fflare = _series("f_flare") * 100.0
    axes[3].plot(t, tip_max, color=OKABE_ITO[3], alpha=0.25, lw=0.7)
    axes[3].plot(t, _moving_average(tip_max, win), color=OKABE_ITO[3], lw=1.6, label="θ_tip max")
    axes[3].plot(t, _moving_average(tip_mean, win), color=OKABE_ITO[0], lw=1.2, ls="--", label="θ_tip mean")
    axes[3].axhline(12.0, ls=":", lw=0.9, color="#666666")
    axes[3].axhline(20.0, ls="--", lw=0.9, color="#B2182B")
    axes[3].set_ylabel("Tip Angle (deg)")
    axes[3].set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    axes[3].legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0, frameon=False, ncol=2)
    ax3r = axes[3].twinx()
    ax3r.spines["top"].set_visible(False)
    ax3r.plot(t, _moving_average(fflare, win), color=OKABE_ITO[2], lw=1.2)
    ax3r.set_ylabel("Flaring PFs (%)", color=OKABE_ITO[2])
    for axis, values in ((ax0r, f_sep), (ax3r, fflare)):
        observed = values[np.isfinite(values)]
        axis.set_ylim(0, min(100.0, max(1.0, 1.1 * observed.max())) if observed.size else 1.0)
    if diag is not None:
        fig.supxlabel("Gray shading marks the reference window" if lang == "en" else "灰色阴影表示参考时间窗", fontsize=7)

    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_t2_interface_kymograph(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T2: Interface x Time Dual Kymograph (Delta d_perp max & Q_lat min, Seam row 0)."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    ordered = _ordered_interfaces_seam_top(result.frame_results[0].interface_metrics)
    ids = [im["interface_id"] for im in ordered]
    n_if, n_f = len(ids), len(t)

    mat_dd = np.full((n_if, n_f), np.nan, dtype=np.float64)
    mat_q = np.full((n_if, n_f), np.nan, dtype=np.float64)
    labels = []
    for r, im0 in enumerate(ordered):
        lbl = im0["interface_id"]
        if im0["lattice_kind"] == "Seam":
            lbl = f"★ {lbl}"
        elif im0["kind"] == "open_boundary":
            lbl = f"{lbl} [Open]"
        labels.append(lbl)
    id_to_r = {iid: r for r, iid in enumerate(ids)}

    for c, fr in enumerate(result.frame_results):
        for im in fr.interface_metrics:
            r = id_to_r[im["interface_id"]]
            if im["kind"] == "open_boundary":
                mat_dd[r, c] = im["open_chord_delta_nm"]
            else:
                mat_dd[r, c] = im["delta_d_perp_max_nm"]
                mat_q[r, c] = im["Q_lat_min"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.09, 3.8),
        gridspec_kw={"width_ratios": [1.0, 1.0, 0.28]},
        constrained_layout=True,
    )
    cmap1 = plt.get_cmap("YlOrRd").copy()
    cmap1.set_bad(color="#E8E8E8")
    im1 = _time_heatmap(ax1, t, mat_dd, cmap1, Normalize(0, 2))
    ax1.set_yticks(range(n_if))
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    has_open = any(im["kind"] == "open_boundary" for im in ordered)
    ax1.set_title(("Max Δd_perp / open Δchord (nm)" if has_open else "Max Δd_perp (nm)")
                  if lang == "en" else ("最大横向伸长 / 开放边界弦长变化 (nm)" if has_open else "最大横向伸长 (nm)"))
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, extend="both")

    cmap2 = plt.get_cmap("magma").copy()
    cmap2.set_bad(color="#E8E8E8")
    im2 = _time_heatmap(ax2, t, mat_q, cmap2, Normalize(0, 1))
    ax2.set_yticks(range(n_if))
    ax2.set_yticklabels([])
    ax2.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    ax2.set_title("Min Q_lat" if lang == "en" else "最小接触保留率 Q_lat")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    peaks = [(i, np.max(row[np.isfinite(row)])) for i, row in enumerate(mat_dd) if np.any(np.isfinite(row))]
    if peaks:
        rows, heights = zip(*peaks)
        ax3.barh(rows, heights, color=OKABE_ITO[1], height=0.7)
    ax3.set_ylim(max(n_if, 1) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.set_xlabel("nm")
    ax3.set_title("Peak" if lang == "en" else "峰值")
    fig.supxlabel("Time uses source timestamps. Gap and Q extrema are independent within each interface."
                  if lang == "en" else "横轴使用源时间。各界面的最大间距变化与最低接触率分别计算。", fontsize=7)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_t3_pf_kymograph(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T3: Protofilament x Time Radial Tilt Kymograph (RdBu_r zero-centered)."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    pf_ids = [pm["pf_id"] for pm in result.frame_results[0].pf_metrics]
    n_pf, n_f = len(pf_ids), len(t)
    mat = np.full((n_pf, n_f), np.nan, dtype=np.float64)
    id_to_r = {pid: r for r, pid in enumerate(pf_ids)}
    for c, fr in enumerate(result.frame_results):
        for pm in fr.pf_metrics:
            mat[id_to_r[pm["pf_id"]], c] = pm["theta_rad_deg"]

    fig, ax = plt.subplots(figsize=(7.09, 3.4), constrained_layout=True)
    vmax = max(15.0, float(np.nanpercentile(np.abs(mat), 98)) if np.any(np.isfinite(mat)) else 20.0)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = _time_heatmap(ax, t, mat, "RdBu_r", norm)
    ax.set_yticks(range(n_pf))
    ax.set_yticklabels([f"PF{pid:02d}" for pid in pf_ids], fontsize=7.5)
    ax.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    ax.set_title("T3: Protofilament Radial Tilt θ_rad(t) (deg)" if lang == "en" else "T3：各原丝径向倾角时间演化（°）")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, extend="both")
    cb.set_label("θ_rad (deg)")
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def _window_stats(times, values, start, end):
    if start > end:
        return np.nan, np.nan
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if start == end:
        exact = np.flatnonzero((times == start) & finite)
        if len(exact):
            return float(values[exact[0]]), 0.0
        return np.nan, np.nan
    left, right = np.maximum(times[:-1], start), np.minimum(times[1:], end)
    valid = (right > left) & finite[:-1] & finite[1:]
    width = right[valid] - left[valid]
    if not len(width) or not np.isclose(width.sum(), end - start, rtol=1e-9, atol=1e-12):
        return np.nan, np.nan
    t0, t1 = times[:-1][valid], times[1:][valid]
    y0 = values[:-1][valid]
    slope = (values[1:][valid] - y0) / (t1 - t0)
    a = y0 + slope * (left[valid] - t0)
    b = y0 + slope * (right[valid] - t0)
    mean = float(np.dot(width, (a + b) / 2) / width.sum())
    second = float(np.dot(width, (a * a + a * b + b * b) / 3) / width.sum())
    return mean, np.sqrt(max(0.0, second - mean * mean))


def plot_c1_multi_run_comparison(
    runs: Sequence[tuple[str, object]],
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
    time_window_ns: Optional[tuple[float, float]] = None,
) -> dict[str, str]:
    """Compare physical time windows and report time-weighted within-run variation."""
    if not runs:
        raise ValueError("C1 requires at least one run.")
    _configure_style(lang)
    fig = plt.figure(figsize=(7.09, 5.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1.0],
                          left=0.10, right=0.98, bottom=0.18, top=0.87, wspace=0.56, hspace=0.56)
    ax_q = fig.add_subplot(gs[0, :2])
    ax_r = fig.add_subplot(gs[0, 2:])
    bar_axes = [fig.add_subplot(gs[1, i]) for i in range(4)]

    labels = [lbl for lbl, _ in runs]
    times = [np.array([fr.time_ns for fr in result.frame_results]) for _, result in runs]
    profiles = [getattr(result, "contact_profile", None) for _, result in runs]
    contact_specs = {(p.contact_definition, p.native_contact_cutoff, p.beta_Q, p.lambda_Q)
                     for p in profiles if p is not None}
    mixed_contacts = len(contact_specs) > 1
    q_key = "Z_Q_lat_mean" if mixed_contacts else "Q_lat_mean"

    if time_window_ns is None:
        timed = [t for t in times if len(t) > 1] or times
        lower, end = max(t[0] for t in timed), min(t[-1] for t in timed)
        start = end - 0.2 * (end - lower) if lower <= end else lower
    else:
        start, end = time_window_ns
        if not np.isfinite([start, end]).all() or start > end:
            raise ValueError("C1 comparison window must contain finite times in increasing order.")

    end_metrics = {"F_lat_sep": [], "rmsd_ref_nm": [], "e_memet_max": [], "theta_tip_max_deg": []}
    for idx, ((label, res), t) in enumerate(zip(runs, times)):
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        ls = "-" if idx < len(OKABE_ITO) else "--"
        w = _smoothing_window(t, 30)
        for axis, key in ((ax_q, q_key), (ax_r, "rmsd_ref_nm")):
            y = np.asarray([fr.summary_card.get(key) for fr in res.frame_results], dtype=float)
            axis.plot(t, _moving_average(y, w), color=col, ls=ls, lw=1.5, label=label,
                      marker="o" if len(t) == 1 else None, ms=3, zorder=2)
        for key, metrics in end_metrics.items():
            vals = [fr.summary_card.get(key) for fr in res.frame_results]
            metrics.append(_window_stats(t, vals, start, end))

    for axis in (ax_q, ax_r):
        if start < end:
            axis.axvspan(start, end, color="#eeeeee", zorder=0)
        axis.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    ax_q.set_ylabel("Z_Q_lat" if mixed_contacts else "Q_lat")
    if not mixed_contacts:
        ax_q.set_ylim(-0.05, 1.05)
    q_titles = ("Lateral contact retention", "Standardized lateral contacts") if lang == "en" else (
        "横向接触保留率", "标准化横向接触率"
    )
    ax_q.set_title(q_titles[int(mixed_contacts)])
    ax_q.legend(loc="lower left", bbox_to_anchor=(0, 1.13), frameon=False, ncol=min(3, len(runs)), fontsize=7)
    ax_r.set_ylabel("RMSD_ref (nm)")
    ax_r.set_title("Reference deviation" if lang == "en" else "相对参考构型偏差")

    specs = [
        ("F_lat_sep", "Sep. pairs (%)", 100.0),
        ("rmsd_ref_nm", "RMSD_ref (nm)", 1.0),
        ("e_memet_max", "e_max", 1.0),
        ("theta_tip_max_deg", "θ_tip max (°)", 1.0),
    ]
    for ax, (key, title, scale) in zip(bar_axes, specs):
        for i, (mean, sd) in enumerate(end_metrics[key]):
            if (mixed_contacts and key == "F_lat_sep") or not np.isfinite(mean):
                ax.text(i, 0.04, "N/A", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
                continue
            ax.bar(i, mean * scale, yerr=sd * scale if sd > 0 else None,
                   color=OKABE_ITO[i % len(OKABE_ITO)], capsize=2.5, width=0.65)
        ax.set_xlim(-0.5, len(runs) - 0.5)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xticks(np.arange(len(runs)), labels, rotation=28, ha="right", fontsize=6.5)
        ax.set_title(title, fontsize=8.5)

    if lang == "en":
        note = (f"Common window {start:.3g}–{end:.3g} ns   ·   Time-weighted mean ± within-run SD"
                if start <= end else "No common time window")
    else:
        note = (f"共同时间窗 {start:.3g}–{end:.3g} ns    ·    时间加权均值 ± 轨迹内标准差"
                if start <= end else "无共同时间窗")
    fig.supxlabel(note, fontsize=7)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)



def generate_all_plots(
    result,
    out_dir: str | Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Generate the appropriate set of publication plots (S1/S2 for static; S1/S2 + T1/T2/T3 for trajectory)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    files.update(plot_s1_ring_map(result, out / "fig_S1_ring_map", frame_position=-1, lang=lang, vector_fmt=vector_fmt))
    files.update(plot_s2_axial_dual_heatmap(result, out / "fig_S2_axial_heatmap", frame_position=-1, lang=lang, vector_fmt=vector_fmt))
    if result.mode == "trajectory" and len(result.frame_results) >= 2:
        files.update(plot_t1_trajectory_overview(result, out / "fig_T1_overview", lang=lang, vector_fmt=vector_fmt))
        files.update(plot_t2_interface_kymograph(result, out / "fig_T2_interface_kymograph", lang=lang, vector_fmt=vector_fmt))
        files.update(plot_t3_pf_kymograph(result, out / "fig_T3_pf_kymograph", lang=lang, vector_fmt=vector_fmt))
    return files
