"""Publication-grade plotting module for mtgeom (S1, S2, T1, T2, T3, C1).

Standards:
- Dual export: 300 DPI PNG + editable vector PDF (or SVG) with TrueType font embedding.
- White background, no top/right spines, colorblind-safe colormaps (RdBu_r zero-centered,
  YlOrRd, reversed Q highlight, Okabe-Ito qualitative).
- Seam fixed at 12 o'clock (S1) and row 1 (S2/T2); missing slots / vacancies hatched light gray.
- English default labels with optional `--lang zh` Chinese labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch, Rectangle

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
    if window <= 1 or len(arr) < window:
        return arr.copy()
    valid = np.isfinite(arr)
    filled = np.where(valid, arr, 0.0)
    kernel = np.ones(window, dtype=np.float64)
    num = np.convolve(filled, kernel, mode="same")
    den = np.convolve(valid.astype(np.float64), kernel, mode="same")
    return np.where(den > 0, num / np.maximum(den, 1.0), np.nan)


def plot_s1_ring_map(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure S1: Top-down Microtubule Ring & Flaring Map (Seam rotated to 12 o'clock)."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    topo = result.topology
    r0 = float(result.user_baseline.radius_nm)

    # Rotate azimuths so Seam midpoint sits at 90 deg (12 o'clock)
    pf_az = {pf.pf_id: pf.azimuth_deg for pf in topo.protofilaments}
    seam_ifc = next((i for i in topo.interfaces if i.lattice_kind == "Seam"), None)
    rot_offset = 0.0
    if seam_ifc is not None:
        a1 = np.deg2rad(pf_az[seam_ifc.pf_i])
        a2 = np.deg2rad(pf_az[seam_ifc.pf_j])
        mid_ang = np.rad2deg(np.arctan2(np.sin(a1) + np.sin(a2), np.cos(a1) + np.cos(a2)))
        rot_offset = 90.0 - mid_ang

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.set_aspect("equal")

    # Reference user-baseline circle
    th = np.linspace(0, 2 * np.pi, 240)
    ax.plot(r0 * np.cos(th), r0 * np.sin(th), ls="--", lw=1.0, color="#999999",
            label="User Ref Circle" if lang == "en" else "参考圆")

    # Best valid ellipse overlay (from middle slice)
    valid_slices = [s for s in fr.slice_metrics if s.get("valid_ellipse") and np.isfinite(s["a_nm"])]
    if valid_slices:
        mid_s = valid_slices[len(valid_slices) // 2]
        a_e, b_e = mid_s["a_nm"], mid_s["b_nm"]
        ell = Ellipse((0.0, 0.0), width=2 * a_e, height=2 * b_e,
                      angle=rot_offset, fill=False, ec="#111111", lw=1.3,
                      label="Fitted Ellipse" if lang == "en" else "拟合椭圆")
        ax.add_patch(ell)

    # Map PF positions on ring
    pm_map = {pm["pf_id"]: pm for pm in fr.pf_metrics}
    pos_xy: dict[int, tuple[float, float]] = {}
    for pf in topo.protofilaments:
        pm = pm_map[pf.pf_id]
        ang = np.deg2rad(pf_az[pf.pf_id] + rot_offset)
        r = pm["radius_mean_nm"]
        pos_xy[pf.pf_id] = (r * np.cos(ang), r * np.sin(ang))

    # Draw interfaces (color-coded by separation)
    for im in fr.interface_metrics:
        x1, y1 = pos_xy[im["pf_i"]]
        x2, y2 = pos_xy[im["pf_j"]]
        if im["kind"] == "open_boundary":
            ax.plot([x1, x2], [y1, y2], ls=":", lw=1.2, color="#888888")
        else:
            n_sep = im["n_separated_pairs"]
            dd_max = im["delta_d_perp_max_nm"]
            if n_sep > 0:
                col, lw = "#D62728", 2.6
            elif np.isfinite(dd_max) and dd_max >= result.contact_profile.lateral_warning_delta_nm:
                col, lw = "#E69F00", 2.0
            else:
                col, lw = "#66A61E", 1.2
            ax.plot([x1, x2], [y1, y2], color=col, lw=lw, zorder=2)
            if im["lattice_kind"] == "Seam":
                xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                ax.text(xm * 1.15, ym * 1.15, "★ Seam", ha="center", va="center",
                        fontsize=8, fontweight="bold", color="#B2182B")

    # Draw PF nodes & radial tilt arrows
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)
    for pf in topo.protofilaments:
        pm = pm_map[pf.pf_id]
        x, y = pos_xy[pf.pf_id]
        tilt = pm["theta_rad_deg"]
        col = cmap(norm(np.clip(tilt, -20.0, 20.0)))
        ax.scatter([x], [y], s=55, color=col, edgecolors="#222222", linewidths=0.7, zorder=4)
        # Radial arrow proportional to theta_rad
        ang = np.deg2rad(pf_az[pf.pf_id] + rot_offset)
        arr_len = float(np.clip(tilt, -25.0, 25.0)) * 0.16
        if abs(arr_len) > 0.25:
            ax.annotate(
                "",
                xy=(x + arr_len * np.cos(ang), y + arr_len * np.sin(ang)),
                xytext=(x, y),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.6),
                zorder=5,
            )
        ax.text(x * 0.78, y * 0.78, f"PF{pf.pf_id}", ha="center", va="center", fontsize=7.0, color="#222222")

    # Shaft bend vector arrow at origin if available & noticeable
    cd = fr.curvature_decomposition
    if cd.get("available") and np.isfinite(cd["kappa_shaft_mag_nm_inv"]) and cd["kappa_shaft_mag_nm_inv"] > 0.002:
        b_ang = np.deg2rad(cd["bend_plane_deg"] + rot_offset)
        blen = min(6.0, cd["kappa_shaft_mag_nm_inv"] * 250.0)
        ax.annotate(
            "",
            xy=(blen * np.cos(b_ang), blen * np.sin(b_ang)),
            xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>", color="#E69F00", lw=2.2),
            zorder=6,
        )

    # Colorbar & summary card box
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.042, pad=0.04)
    cb.set_label("Radial Tilt θ_rad (deg)" if lang == "en" else "径向倾角 θ_rad (°)")

    sc = fr.summary_card
    gr = result.graph_results[frame_position]
    info_lines = [
        f"Topo: {topo.integrity_report.topology_class}",
        f"R = {sc['radius_mean_nm']:.2f} nm (Ref {r0:.2f})",
        f"e_max = {sc['e_memet_max']:.3f}, η = {sc['eta_max']:.2f}" if np.isfinite(sc["e_memet_max"]) else "Ellipse: N/A",
        f"RMSD_ref = {sc['rmsd_ref_nm']:.2f} nm",
        f"Q_lat = {sc['Q_lat_mean']:.2f}" if np.isfinite(sc["Q_lat_mean"]) else "Q_lat: N/A",
        f"N_det = {gr.N_detached} (comp {gr.N_detached_components})",
    ]
    ax.text(
        0.02, 0.98, "\n".join(info_lines),
        transform=ax.transAxes, fontsize=6.8, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.92),
    )

    lim = max(17.5, r0 * 1.62)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim * 1.08)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")
    title = (
        f"S1: Ring & Flaring Map (t = {fr.time_ns:.2f} ns)"
        if lang == "en"
        else f"S1：微管端面环向形态图（t = {fr.time_ns:.2f} ns）"
    )
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_s2_axial_dual_heatmap(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure S2: Dual Heatmap — (Left) PF x Axial Bending, (Right) Interface x Axial d_perp / Q."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.09, 3.6), constrained_layout=True)

    # Left: PF x dimer-chord bending steps
    n_pf = len(fr.pf_metrics)
    max_steps = max((len(pm["dimer_rad_bends_deg"]) for pm in fr.pf_metrics), default=1)
    max_steps = max(1, max_steps)
    mat_b = np.full((n_pf, max_steps), np.nan, dtype=np.float64)
    pf_labels = []
    for r, pm in enumerate(fr.pf_metrics):
        pf_labels.append(f"PF{pm['pf_id']:02d}")
        for c, val in enumerate(pm["dimer_rad_bends_deg"]):
            mat_b[r, c] = val

    cmap_b = plt.get_cmap("RdBu_r").copy()
    cmap_b.set_bad(color="#E8E8E8")
    norm_b = TwoSlopeNorm(vmin=-25.0, vcenter=0.0, vmax=25.0)
    im1 = ax1.imshow(mat_b, aspect="auto", cmap=cmap_b, norm=norm_b, interpolation="nearest")
    ax1.set_yticks(range(n_pf))
    ax1.set_yticklabels(pf_labels)
    ax1.set_xticks(range(max_steps))
    ax1.set_xticklabels([f"S{k + 1}" for k in range(max_steps)])
    ax1.set_xlabel("Axial Dimer Step (- → +)" if lang == "en" else "轴向二聚体层（- → +）")
    ax1.set_title("PF Radial Bending (deg/dimer)" if lang == "en" else "原丝径向弯曲角（°/二聚体）")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    # Hatch missing cells
    for r in range(n_pf):
        for c in range(max_steps):
            if not np.isfinite(mat_b[r, c]):
                ax1.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///", ec="#999999", lw=0.4))

    # Right: Ordered Interfaces (Seam top) x Axial pairs
    ordered_ifcs = _ordered_interfaces_seam_top(fr.interface_metrics)
    n_if = len(ordered_ifcs)
    max_pairs = max((len(im["pairs"]) for im in ordered_ifcs), default=1)
    max_pairs = max(1, max_pairs)
    use_q = any(np.isfinite(p["Q_lat"]) for im in ordered_ifcs for p in im["pairs"])
    mat_i = np.full((n_if, max_pairs), np.nan, dtype=np.float64)
    if_labels = []
    sep_boxes = []
    for r, im in enumerate(ordered_ifcs):
        lbl = im["interface_id"]
        if im["lattice_kind"] == "Seam":
            lbl = f"★ {lbl} (Seam)"
        elif im["kind"] == "open_boundary":
            lbl = f"{lbl} [Open]"
        if_labels.append(lbl)
        if im["kind"] == "open_boundary":
            continue
        for p in im["pairs"]:
            c = p["axial_rank"]
            if c < max_pairs:
                mat_i[r, c] = p["Q_lat"] if use_q else p["d_perp_nm"]
                if p["state"] == "separated":
                    sep_boxes.append((c, r))

    if use_q:
        cmap_i = plt.get_cmap("magma").copy()
        cmap_i.set_bad(color="#E8E8E8")
        im2 = ax2.imshow(mat_i, aspect="auto", cmap=cmap_i, vmin=0.0, vmax=1.0, interpolation="nearest")
        ax2.set_title("Lateral Contact Q_lat" if lang == "en" else "横向接触保留率 Q_lat")
    else:
        cmap_i = plt.get_cmap("YlOrRd").copy()
        cmap_i.set_bad(color="#E8E8E8")
        im2 = ax2.imshow(mat_i, aspect="auto", cmap=cmap_i, vmin=4.8, vmax=6.8, interpolation="nearest")
        ax2.set_title("Lateral Distance d_perp (nm)" if lang == "en" else "横向截面距 d_perp (nm)")

    for r in range(n_if):
        for c in range(max_pairs):
            if not np.isfinite(mat_i[r, c]):
                ax2.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="///", ec="#999999", lw=0.4))
    for (c, r) in sep_boxes:
        ax2.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#000000", lw=1.6))

    ax2.set_yticks(range(n_if))
    ax2.set_yticklabels(if_labels, fontsize=7.0)
    ax2.set_xticks(range(max_pairs))
    ax2.set_xticklabels([f"P{k + 1}" for k in range(max_pairs)])
    ax2.set_xlabel("Axial Pair Rank (- → +)" if lang == "en" else "轴向配对层（- → +）")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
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
    win = max(1, len(t) // 40)

    def _series(key: str) -> np.ndarray:
        return np.array(
            [float(fr.summary_card[key]) if fr.summary_card.get(key) is not None else np.nan for fr in result.frame_results],
            dtype=np.float64,
        )

    fig, axes = plt.subplots(4, 1, figsize=(7.09, 6.6), sharex=True, constrained_layout=True)

    # Shade reference window and onset lines across all panels
    diag = result.ref_window_diagnostics
    onsets = [ev.t_onset_ns for ev in result.lateral_events]
    for ax in axes:
        if diag is not None:
            ax.axvspan(diag.ref_start_ns, diag.ref_end_ns, color="#EAEAEA", alpha=0.6, zorder=0)
        for t_on in onsets:
            ax.axvline(t_on, ls="--", lw=0.9, color="#D62728", alpha=0.75)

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
    axes[0].set_title("T1: Whole-MT Trajectory Overview" if lang == "en" else "T1：微管轨迹动态全景")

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
    ax1r.legend(loc="upper left", frameon=False)

    # Panel 3: Cross-section Flattening e_Memet (PTF) & eta_max
    emax = _series("e_memet_max")
    emean = _series("e_memet_mean")
    etamax = _series("eta_max")
    axes[2].plot(t, emax, color=OKABE_ITO[1], alpha=0.25, lw=0.7)
    axes[2].plot(t, _moving_average(emax, win), color=OKABE_ITO[1], lw=1.6, label="e_max (PTF)")
    axes[2].plot(t, _moving_average(emean, win), color=OKABE_ITO[4], lw=1.2, ls="--", label="e_mean")
    axes[2].axhline(0.15, ls=":", lw=0.9, color="#666666")
    axes[2].axhline(2.0 / 9.0, ls="--", lw=0.9, color="#B2182B")
    axes[2].set_ylabel("e_Memet")
    axes[2].legend(loc="upper left", frameon=False)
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
    axes[3].legend(loc="upper left", frameon=False)
    ax3r = axes[3].twinx()
    ax3r.spines["top"].set_visible(False)
    ax3r.plot(t, _moving_average(fflare, win), color=OKABE_ITO[2], lw=1.2)
    ax3r.set_ylabel("Flaring PFs (%)", color=OKABE_ITO[2])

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
    extent = [float(t[0]), float(t[-1]) if len(t) > 1 else 1.0, n_if - 0.5, -0.5]

    cmap1 = plt.get_cmap("YlOrRd").copy()
    cmap1.set_bad(color="#E8E8E8")
    im1 = ax1.imshow(mat_dd, aspect="auto", cmap=cmap1, vmin=0.0, vmax=2.0, extent=extent, interpolation="nearest")
    ax1.set_yticks(range(n_if))
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlabel("Time (ns)")
    ax1.set_title("Max Δd_perp (nm)" if lang == "en" else "最大横向伸长 Δd_perp (nm)")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)

    cmap2 = plt.get_cmap("magma").copy()
    cmap2.set_bad(color="#E8E8E8")
    im2 = ax2.imshow(mat_q, aspect="auto", cmap=cmap2, vmin=0.0, vmax=1.0, extent=extent, interpolation="nearest")
    ax2.set_yticks(range(n_if))
    ax2.set_yticklabels([])
    ax2.set_xlabel("Time (ns)")
    ax2.set_title("Min Q_lat" if lang == "en" else "最小接触保留率 Q_lat")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    # Peak sidebar
    peaks = np.nanmax(np.where(np.isfinite(mat_dd), mat_dd, 0.0), axis=1)
    ax3.barh(range(n_if), peaks, color=OKABE_ITO[1], height=0.7)
    ax3.set_ylim(n_if - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.set_xlabel("Peak Δd")
    ax3.set_title("Peak")
    ax3.axvline(1.0, ls="--", lw=0.8, color="#333333")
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
    extent = [float(t[0]), float(t[-1]) if len(t) > 1 else 1.0, n_pf - 0.5, -0.5]
    vmax = max(15.0, float(np.nanpercentile(np.abs(mat), 98)) if np.any(np.isfinite(mat)) else 20.0)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm, extent=extent, interpolation="nearest")
    ax.set_yticks(range(n_pf))
    ax.set_yticklabels([f"PF{pid:02d}" for pid in pf_ids], fontsize=7.5)
    ax.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)")
    ax.set_title("T3: Protofilament Radial Tilt θ_rad(t) (deg)" if lang == "en" else "T3：各原丝径向倾角时间演化（°）")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("θ_rad (deg)")
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_c1_multi_run_comparison(
    runs: Sequence[tuple[str, object]],
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure C1: Multi-Run Comparison (Overlay curves + 4 endpoint summary bar panels)."""
    _configure_style(lang)
    fig = plt.figure(figsize=(7.09, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.2, 1.0])
    ax_q = fig.add_subplot(gs[0, :2])
    ax_r = fig.add_subplot(gs[0, 2:])
    bar_axes = [fig.add_subplot(gs[1, i]) for i in range(4)]

    labels = [lbl for lbl, _ in runs]
    end_metrics = {"F_lat_sep": [], "rmsd_ref_nm": [], "e_memet_max": [], "theta_tip_max_deg": []}

    for idx, (lbl, res) in enumerate(runs):
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        ls = "-" if idx < len(OKABE_ITO) else "--"
        t = np.array([fr.time_ns for fr in res.frame_results], dtype=np.float64)
        q = np.array([fr.summary_card["Q_lat_mean"] for fr in res.frame_results], dtype=np.float64)
        rm = np.array([fr.summary_card["rmsd_ref_nm"] for fr in res.frame_results], dtype=np.float64)
        w = max(1, len(t) // 30)
        ax_q.plot(t, _moving_average(q, w), color=col, ls=ls, lw=1.6, label=lbl)
        ax_r.plot(t, _moving_average(rm, w), color=col, ls=ls, lw=1.6, label=lbl)

        tail = res.frame_results[max(0, int(0.8 * len(res.frame_results))):]
        for k in end_metrics:
            vals = [fr.summary_card[k] for fr in tail if np.isfinite(fr.summary_card.get(k, np.nan))]
            end_metrics[k].append((float(np.mean(vals)) if vals else 0.0, float(np.std(vals)) if vals else 0.0))

    ax_q.set_ylabel("Global Q_lat")
    ax_q.set_xlabel("Time (ns)")
    ax_q.set_ylim(-0.05, 1.05)
    ax_q.set_title("Global Lateral Contact Retention" if lang == "en" else "全局横向接触保留率")
    ax_q.legend(frameon=False, fontsize=7.0)

    ax_r.set_ylabel("RMSD_ref (nm)")
    ax_r.set_xlabel("Time (ns)")
    ax_r.set_title("Reference Deviation RMSD" if lang == "en" else "相对参考构型 RMSD")

    specs = [
        ("F_lat_sep", "Sep. Pairs", 100.0, "%"),
        ("rmsd_ref_nm", "RMSD_ref", 1.0, "nm"),
        ("e_memet_max", "e_max (PTF)", 1.0, ""),
        ("theta_tip_max_deg", "θ_tip max", 1.0, "deg"),
    ]
    x = np.arange(len(runs))
    for ax, (key, ttl, scale, unit) in zip(bar_axes, specs):
        means = [m * scale for m, _ in end_metrics[key]]
        stds = [s * scale for _, s in end_metrics[key]]
        cols = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(len(runs))]
        ax.bar(x, means, yerr=stds, color=cols, capsize=2.5, width=0.65, alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=6.5)
        ax.set_title(f"{ttl} ({unit})" if unit else ttl, fontsize=8.5)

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
