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
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator

# Okabe-Ito colorblind-safe qualitative palette
OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#000000", "#F0E442",
]

# White -> mint -> emerald colormap for de novo cross-gap closure C_new(z)
CLOSURE_CMAP = LinearSegmentedColormap.from_list(
    "mtgeom_closure",
    [(0.0, "#ffffff"), (0.12, "#d1fae5"), (0.45, "#34d399"), (0.80, "#059669"), (1.0, "#064e3b")],
)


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


def _interface_local_display_state(
    interface: dict,
    z_slice: Optional[float],
    monomer_rise_nm: float = 4.07,
) -> str:
    """Determine interface state strictly from monomer pair(s) nearest to z_slice."""
    if interface["kind"] == "open_boundary":
        return "open"
    pairs = interface.get("pairs") or []
    if not pairs:
        return "open"
    if z_slice is None or not np.isfinite(z_slice):
        return _interface_display_state(interface)

    dz_states: list[tuple[float, str]] = []
    for pair in pairs:
        z_p = pair.get("axial_position_nm")
        if z_p is not None and np.isfinite(z_p):
            dz_states.append((abs(float(z_p) - float(z_slice)), str(pair["state"])))
    if not dz_states:
        return _interface_display_state(interface)

    rise = float(monomer_rise_nm) if (np.isfinite(monomer_rise_nm) and monomer_rise_nm > 0) else 4.07
    local_states = [st for dz, st in dz_states if dz <= 0.75 * rise]
    if not local_states:
        min_dz, min_st = min(dz_states, key=lambda item: item[0])
        if min_dz <= 1.5 * rise:
            local_states = [min_st]
        else:
            return "open"

    state_set = set(local_states)
    for state in ("separated", "warning", "intact"):
        if state in state_set:
            return state
    return "open"


def _is_slice_closed(
    closure_rec: Optional[dict],
    z_slice: Optional[float],
    monomer_rise_nm: float = 4.07,
) -> bool:
    """Return True if a cross-gap flanking pair has de novo closure contact near `z_slice`."""
    if not closure_rec or int(closure_rec.get("n_closure_contacts", 0)) <= 0:
        return False
    rise = float(monomer_rise_nm) if (np.isfinite(monomer_rise_nm) and monomer_rise_nm > 0) else 4.07
    if z_slice is None or not np.isfinite(z_slice):
        return float(closure_rec.get("c_new_max", 0.0)) >= 0.08
    z_val = float(z_slice)
    prof = closure_rec.get("closure_profile") or {}
    z_arr = prof.get("z_nm") or []
    c_arr = prof.get("c_new") or []
    if len(z_arr) >= 2 and float(z_arr[0]) - 0.25 * rise <= z_val <= float(z_arr[-1]) + 0.25 * rise:
        c_interp = float(np.interp(z_val, np.asarray(z_arr, dtype=np.float64), np.asarray(c_arr, dtype=np.float64)))
        if c_interp >= 0.08:
            return True
    for cp in (closure_rec.get("closure_pairs") or []):
        zp = cp.get("axial_position_nm")
        if zp is not None and np.isfinite(zp) and abs(float(zp) - z_val) <= 0.55 * rise:
            return True
    return False


def _select_s1_sections(fr, lang: Literal["en", "zh"]) -> list[tuple[str, Optional[dict]]]:
    """Select up to 3 representative slices (Minus end, Middle, Plus end) ordered - -> +."""
    sections = [section for section in fr.slice_metrics if section.get("pf_xy_nm")]
    sections.sort(key=lambda s: float(s.get("z_nm", s["s_nm"])))
    if not sections:
        return [("PF centroid projection" if lang == "en" else "原丝质心投影", None)]

    valid = [s for s in sections if s["valid_ellipse"]]
    pool = valid if len(valid) >= 3 else sections

    if len(pool) >= 3:
        max_n = max(int(s["n_points"]) for s in pool)
        well = [s for s in pool if int(s["n_points"]) >= max(4, max_n - 1)]
        use = well if len(well) >= 3 else pool
        roles = (
            ("Minus end (− end)", "Middle (Mid)", "Plus end (+ end)")
            if lang == "en"
            else ("负端 (− end)", "中段 (Mid)", "正端 (+ end)")
        )
        return [(roles[0], use[0]), (roles[1], use[len(use) // 2]), (roles[2], use[-1])]

    if len(pool) == 2:
        roles = ("Minus end (− end)", "Plus end (+ end)") if lang == "en" else ("负端 (− end)", "正端 (+ end)")
        return [(roles[0], pool[0]), (roles[1], pool[1])]

    role = "Cross-section" if lang == "en" else "实测截面"
    return [(role, pool[0])]


def plot_s1_ring_map(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure S1: 3-panel (Minus / Mid / Plus) cross-sections with Seam at 12 o'clock,
    local slice interface states, absent/missing PF placeholders, and parameter key."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    topo = result.topology
    rep = topo.integrity_report
    r0 = float(result.user_baseline.radius_nm)
    mon_rise = float(result.user_baseline.monomer_rise_nm)
    est_n = max(1, int(rep.estimated_lattice_pf_count))

    pf_metrics = {row["pf_id"]: row for row in fr.pf_metrics}
    iface_by_pair = {frozenset((row["pf_i"], row["pf_j"])): row for row in fr.interface_metrics}
    closure_by_pair = {
        frozenset((cm["pf_i"], cm["pf_j"])): cm
        for cm in (getattr(fr, "closure_metrics", None) or [])
    }
    seam = next((row for row in fr.interface_metrics if row["lattice_kind"] == "Seam"), None)
    missing_whole = set(getattr(rep, "missing_pf_ids", []) or [])
    truncated_list = list(getattr(rep, "truncated_protofilaments", []) or [])

    frame_basis = np.asarray((fr.basis_e1, fr.basis_e2), dtype=np.float64)
    origin_fr = np.asarray(fr.axis_origin_nm, dtype=np.float64)
    ref_seam_az = getattr(topo, "ref_seam_azimuth_rad", None)
    ref_slot_az = getattr(topo, "ref_slot_azimuth_rad", None) or {}

    selected = _select_s1_sections(fr, lang)
    n_panels = len(selected)

    colors = {
        "intact": "#4a8c6f",
        "warning": "#d48500",
        "separated": "#c0392b",
        "open": "#8a9199",
        "closure": "#059669",
    }
    cmap = plt.get_cmap("RdBu_r")
    norm = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)

    # Pre-compute rotated coordinates for all panels so axis limits match 1:1 across slices
    panel_data: list[dict] = []
    global_extent = r0
    any_bend_arrow = False
    any_absent_pf = False
    bend = fr.curvature_decomposition
    has_bend = bool(bend.get("available") and np.isfinite(bend.get("kappa_shaft_mag_nm_inv", np.nan))
                    and bend["kappa_shaft_mag_nm_inv"] >= 0.003)

    for role, section in selected:
        if section is not None:
            raw_xy = {int(pf): np.asarray(pt, dtype=np.float64) for pf, pt in section["pf_xy_nm"].items()}
            view_basis = np.asarray(section["slice_basis"], dtype=np.float64)
            z_slice: Optional[float] = float(section.get("z_nm", section["s_nm"]))
        else:
            raw_xy = {
                int(pf): (np.asarray(row["centroid_nm"], dtype=np.float64) - origin_fr) @ frame_basis.T
                for pf, row in pf_metrics.items()
            }
            view_basis = frame_basis
            z_slice = None

        # Lock Seam at 12 o'clock (+pi/2) using Stage 0 reference Seam azimuth projected into slice basis
        angle = 0.0
        if ref_seam_az is not None:
            u_seam_3d = np.cos(ref_seam_az) * frame_basis[0] + np.sin(ref_seam_az) * frame_basis[1]
            s_2d = view_basis @ u_seam_3d
            if np.linalg.norm(s_2d) > 1e-9:
                angle = float(np.pi / 2.0 - np.arctan2(s_2d[1], s_2d[0]))
        elif seam and seam["pf_i"] in raw_xy and seam["pf_j"] in raw_xy:
            midpoint = raw_xy[seam["pf_i"]] + raw_xy[seam["pf_j"]]
            if np.linalg.norm(midpoint) > 1e-9:
                angle = float(np.pi / 2.0 - np.arctan2(midpoint[1], midpoint[0]))
        else:
            u0_2d = view_basis @ frame_basis[0]
            if np.linalg.norm(u0_2d) > 1e-9:
                angle = float(-np.arctan2(u0_2d[1], u0_2d[0]))

        c_rot, s_rot = np.cos(angle), np.sin(angle)
        rotate = np.array([[c_rot, -s_rot], [s_rot, c_rot]], dtype=np.float64)
        xy = {pf: rotate @ pt for pf, pt in raw_xy.items()}

        # Compute reference placeholders for absent/missing slots on this slice
        absent_xy: dict[int, np.ndarray] = {}
        for slot in range(est_n):
            pf_id = slot + 1
            if pf_id in xy:
                continue
            if slot in ref_slot_az:
                phi_s = float(ref_slot_az[slot])
                u_s = np.cos(phi_s) * frame_basis[0] + np.sin(phi_s) * frame_basis[1]
                p_2d = view_basis @ u_s
                nrm = float(np.linalg.norm(p_2d))
                if nrm > 1e-9:
                    absent_xy[pf_id] = rotate @ (r0 * p_2d / nrm)
        if absent_xy:
            any_absent_pf = True

        panel_ext = max([r0, *(float(np.linalg.norm(pt)) for pt in xy.values())])
        if section and section["valid_ellipse"]:
            ell_c = rotate @ np.asarray(section["ellipse_center_xy_nm"], dtype=np.float64)
            panel_ext = max(panel_ext, float(np.linalg.norm(ell_c)) + float(section["a_nm"]))
        for pf, pt in xy.items():
            tilt = pf_metrics[pf]["theta_rad_deg"]
            if np.isfinite(tilt) and abs(tilt) > 2.0:
                direction = pt / max(float(np.linalg.norm(pt)), 1e-9)
                tip = pt + np.clip(tilt, -25.0, 25.0) * 0.16 * direction
                panel_ext = max(panel_ext, float(np.linalg.norm(tip)))
        global_extent = max(global_extent, panel_ext)

        panel_data.append(
            {
                "role": role,
                "section": section,
                "z_slice": z_slice,
                "view_basis": view_basis,
                "angle": angle,
                "rotate": rotate,
                "xy": xy,
                "absent_xy": absent_xy,
            }
        )

    label_radius = max(1.0, float(global_extent)) * 1.15
    axis_limit = label_radius * 1.11

    fig_w = max(13.2, 4.55 * n_panels) if n_panels >= 2 else 11.2
    fig = plt.figure(figsize=(fig_w, 6.2), facecolor="white")
    outer = fig.add_gridspec(
        2, 1,
        height_ratios=[5.65, 0.90],
        left=0.042, right=0.992, top=0.885, bottom=0.015,
        hspace=0.14,
    )
    top_gs = outer[0].subgridspec(1, n_panels, wspace=0.09)

    theta_ring = np.linspace(0.0, 2.0 * np.pi, 240)
    used_states: set[str] = set()
    any_ellipse = False

    for p_idx, pdata in enumerate(panel_data):
        ax = fig.add_subplot(top_gs[0, p_idx])
        ax.set_aspect("equal", adjustable="box")
        section = pdata["section"]
        xy = pdata["xy"]
        absent_xy = pdata["absent_xy"]
        rotate = pdata["rotate"]
        angle = pdata["angle"]
        z_slice = pdata["z_slice"]

        # Reference circle
        ax.plot(r0 * np.cos(theta_ring), r0 * np.sin(theta_ring), "--", lw=1.0, color="#9aa0a6", zorder=1)

        # Fitted ellipse
        if section and section["valid_ellipse"]:
            any_ellipse = True
            center = rotate @ np.asarray(section["ellipse_center_xy_nm"], dtype=np.float64)
            ax.add_patch(
                Ellipse(
                    center,
                    2.0 * section["a_nm"],
                    2.0 * section["b_nm"],
                    angle=section["ellipse_angle_deg"] + np.rad2deg(angle),
                    fill=False,
                    ec="#202020",
                    lw=1.45,
                    zorder=2,
                )
            )

        # Draw ring links reflecting LOCAL interface state near z_slice + open_boundary across absent gaps
        present_ordered = [slot + 1 for slot in range(est_n) if (slot + 1) in xy]
        if len(present_ordered) >= 2:
            n_pres = len(present_ordered)
            for idx_p in range(n_pres):
                if n_pres == 2 and idx_p == 1:
                    continue
                p_id = present_ordered[idx_p]
                q_id = present_ordered[(idx_p + 1) % n_pres]
                slot_diff = ((q_id - 1) - (p_id - 1)) % est_n
                if slot_diff == 0:
                    slot_diff = est_n
                if slot_diff == 1:
                    im = iface_by_pair.get(frozenset((p_id, q_id)))
                    status = (
                        _interface_local_display_state(im, z_slice, mon_rise)
                        if im is not None
                        else "open"
                    )
                else:
                    cm = closure_by_pair.get(frozenset((p_id, q_id)))
                    status = "closure" if _is_slice_closed(cm, z_slice, mon_rise) else "open"
                used_states.add(status)
                pts_link = np.array([xy[p_id], xy[q_id]])
                link_ls = ":" if status == "open" else ("-." if status == "closure" else "-")
                link_lw = 2.45 if status in ("warning", "separated", "closure") else 1.5
                ax.plot(
                    pts_link[:, 0],
                    pts_link[:, 1],
                    lw=link_lw,
                    ls=link_ls,
                    color=colors[status],
                    zorder=3,
                )

        # Subtle Seam indicator at 12 o'clock inside the ring
        if ref_seam_az is not None or seam is not None:
            ax.scatter([0.0], [r0], marker="*", s=60, color="#d49b00", edgecolors="#6e4e00", linewidths=0.45, zorder=6)
            seam_txt = "★ Seam" if lang == "en" else "★ 接缝"
            ax.text(
                0.0,
                0.76 * r0,
                seam_txt,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color="#8a6100",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80, "pad": 0.9},
                zorder=6,
            )

        # Absent / missing PF placeholders (gray dashed hollow circles)
        for pf_id, pos in absent_xy.items():
            ax.scatter(
                [pos[0]],
                [pos[1]],
                s=62,
                facecolors="#f4f6f8",
                edgecolors="#7c858e",
                linewidths=1.25,
                linestyle="--",
                zorder=4,
            )

        # Present PF nodes + radial tilt arrows
        for pf_id, point in xy.items():
            tilt = pf_metrics[pf_id]["theta_rad_deg"]
            col = cmap(norm(np.clip(tilt, -20.0, 20.0))) if np.isfinite(tilt) else "#bbbbbb"
            ax.scatter([point[0]], [point[1]], s=64, color=col, edgecolors="#222222", linewidths=0.75, zorder=5)
            direction = point / max(float(np.linalg.norm(point)), 1e-9)
            if np.isfinite(tilt) and abs(tilt) > 2.0:
                tip = point + np.clip(tilt, -25.0, 25.0) * 0.16 * direction
                ax.annotate("", tip, xytext=point, arrowprops={"arrowstyle": "->", "color": col, "lw": 1.4}, zorder=4)

        # Non-overlapping ring labels for ALL slots (present + absent)
        all_ring_xy = {**xy, **absent_xy}
        for pf_id, lbl_theta in _ring_label_angles(all_ring_xy):
            direction = np.array([np.cos(lbl_theta), np.sin(lbl_theta)])
            lx, ly = label_radius * direction
            is_abs = pf_id in absent_xy
            start = all_ring_xy[pf_id]
            end = label_radius * 0.89 * direction
            ax.annotate(
                "",
                end,
                xytext=start,
                zorder=3,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#b4bbc2" if is_abs else "#8d9297",
                    "lw": 0.65,
                    "ls": "--" if is_abs else "-",
                    "shrinkA": 2,
                    "shrinkB": 3,
                },
            )
            if is_abs:
                tag = "×" if pf_id in missing_whole else "*"
                ax.text(
                    lx, ly, f"PF{pf_id:02d}{tag}",
                    fontsize=7.6, style="italic", color="#6e7681",
                    ha="center", va="center", zorder=6,
                )
            else:
                ax.text(
                    lx, ly, f"PF{pf_id:02d}",
                    fontsize=7.8, color="#1f2328",
                    ha="center", va="center", zorder=6,
                )

        # Optional shaft bend arrow (scaled for crisp visibility when kappa_shaft >= 0.003 nm^-1)
        if has_bend:
            vec = rotate @ pdata["view_basis"] @ frame_basis.T @ np.asarray(bend["kappa_shaft_vec_nm_inv"], dtype=np.float64)
            vnorm = float(np.linalg.norm(vec))
            if vnorm > 1e-9:
                any_bend_arrow = True
                arrow_len = float(np.clip(vnorm * 350.0, 2.6, 5.5))
                tip = (vec / vnorm) * arrow_len
                ax.annotate("", tip, xytext=(0.0, 0.0), arrowprops={"arrowstyle": "-|>", "color": "#9a6500", "lw": 1.6}, zorder=5)

        ax.set(xlim=(-axis_limit, axis_limit), ylim=(-axis_limit, axis_limit), xlabel="x (nm)")
        ax.tick_params(labelsize=8.2)
        if p_idx == 0:
            ax.set_ylabel("y (nm)", fontsize=9.0)
        else:
            ax.tick_params(labelleft=False)

        # 2-line per-panel header: slice location + local metrics
        if z_slice is not None:
            head_l1 = f"{pdata['role']}   (z = {z_slice:+.1f} nm)"
        else:
            head_l1 = pdata["role"]

        r_slice = float(section.get("r_mean_nm", np.nan)) if section else float(fr.summary_card["radius_mean_nm"])
        r_str = f"{r_slice:.2f}" if np.isfinite(r_slice) else "N/A"
        if section and section["valid_ellipse"] and np.isfinite(section["e_memet"]) and np.isfinite(section["eta"]):
            e_str = f"{section['e_memet']:.3f}"
            eta_str = f"{section['eta']:.2f}"
        else:
            e_str = "N/A"
            eta_str = "N/A"
        head_l2 = f"R = {r_str} nm  |  e_Memet = {e_str}  |  η = {eta_str}  |  {len(xy)}/{est_n} PFs"
        ax.set_title(f"{head_l1}\n{head_l2}", fontsize=8.8, pad=5.0, linespacing=1.28)

    # --- Single slim compact footer bar (Summary + Inline Legend | Compact Horizontal Colorbar) ---
    ax_foot = fig.add_subplot(outer[1, 0])
    ax_foot.set_xlim(0.0, 1.0)
    ax_foot.set_ylim(0.0, 1.0)
    ax_foot.set_axis_off()
    ax_foot.add_patch(
        FancyBboxPatch(
            (0.002, 0.02), 0.996, 0.96,
            boxstyle="round,pad=0.006,rounding_size=0.025",
            facecolor="#f8f9fb", edgecolor="#d6dce2", linewidth=0.75,
            transform=ax_foot.transAxes, zorder=0,
        )
    )
    ax_foot.plot([0.752, 0.752], [0.12, 0.88], color="#d6dce2", lw=0.8, transform=ax_foot.transAxes, zorder=1)

    summary = fr.summary_card
    gr = result.graph_results[frame_position]
    q_val = summary["Q_lat_mean"]
    q_str = f"{q_val:.3f}" if (q_val is not None and np.isfinite(q_val)) else "N/A"
    emax_v = summary.get("e_memet_max", np.nan)
    emax_str = f"{emax_v:.3f}" if (emax_v is not None and np.isfinite(emax_v)) else "N/A"
    etamax_v = summary.get("eta_max", np.nan)
    etamax_str = f"{etamax_v:.2f}" if (etamax_v is not None and np.isfinite(etamax_v)) else "N/A"
    seam_label = rep.seam_interface_id or (seam["interface_id"] if seam else "N/A")

    miss_str = ", ".join(f"PF{pid:02d}" for pid in sorted(missing_whole)) if missing_whole else ("None" if lang == "en" else "无")
    if truncated_list:
        trunc_parts = [
            f"PF{t['pf_id']:02d} ({t['n_monomers']}/{t['expected_monomers']}, "
            f"{'+' if t['missing_end'] == 'plus' else ('−' if t['missing_end'] == 'minus' else '±')}end)"
            for t in truncated_list
        ]
        trunc_str = "; ".join(trunc_parts)
    else:
        trunc_str = "None" if lang == "en" else "无"

    if lang == "en":
        foot_l1 = (
            f"Topology: {rep.topology_class}   |   Seam: {seam_label}   |   "
            f"Mean R: {summary['radius_mean_nm']:.2f} nm (R₀ = {r0:.2f})   |   "
            f"e_max: {emax_str}   |   η_max: {etamax_str}   |   Q_lat: {q_str}   |   N_det: {gr.N_detached}"
        )
        foot_l2 = f"Missing PFs (×): {miss_str}     |     Truncated PFs (*): {trunc_str}"
    else:
        foot_l1 = (
            f"拓扑: {rep.topology_class}   |   接缝: {seam_label}   |   "
            f"平均 R: {summary['radius_mean_nm']:.2f} nm ($R_0$ = {r0:.2f})   |   "
            f"e_max: {emax_str}   |   η_max: {etamax_str}   |   Q_lat: {q_str}   |   N_det: {gr.N_detached}"
        )
        foot_l2 = f"整丝缺失 (×): {miss_str}     |     截断原丝 (*): {trunc_str}"

    ax_foot.text(
        0.012, 0.87, f"{foot_l1}\n{foot_l2}",
        fontsize=7.35, color="#1f2328", va="top", ha="left", linespacing=1.35,
        transform=ax_foot.transAxes,
    )

    has_s1_closure = "closure" in used_states
    absent_lbl = (
        ("* absent / × deleted" if has_s1_closure else "* absent PF (t=0 slot) / × deleted")
        if lang == "en"
        else ("* 截面缺失 / × 整丝删除" if has_s1_closure else "* 截面缺失 (t=0 槽位) / × 整丝删除")
    )
    handles = [
        Line2D([0], [0], color="#9aa0a6", ls="--", lw=1.0, label="Ref. R₀" if lang == "en" else "参考 $R_0$"),
        Line2D([0], [0], color="#202020", ls="-", lw=1.35, label="Ellipse" if lang == "en" else "拟合椭圆"),
        Line2D([0], [0], color=colors["intact"], ls="-", lw=1.6, label="Intact" if lang == "en" else "完整"),
        Line2D([0], [0], color=colors["warning"], ls="-", lw=1.9, label="Warning" if lang == "en" else "预警"),
        Line2D([0], [0], color=colors["separated"], ls="-", lw=1.9, label="Separated" if lang == "en" else "分离"),
        Line2D([0], [0], color=colors["open"], ls=":", lw=1.5, label="Open" if lang == "en" else "开放"),
    ]
    if has_s1_closure:
        handles.append(
            Line2D([0], [0], color=colors["closure"], ls="-.", lw=2.0,
                   label="Closure (de novo)" if lang == "en" else "新建闭合")
        )
    handles.append(
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#f4f6f8",
            markeredgecolor="#7c858e", markeredgewidth=1.1, markersize=5.2,
            label=absent_lbl,
        )
    )
    if any_bend_arrow:
        handles.append(
            Line2D([0], [0], color="#9a6500", lw=1.5, label="Shaft κ" if lang == "en" else "管身弯曲 κ")
        )
    ax_foot.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.008, 0.04),
        ncol=len(handles),
        frameon=False,
        fontsize=6.75 if has_s1_closure else 6.9,
        handlelength=1.20 if has_s1_closure else 1.25,
        columnspacing=0.65 if has_s1_closure else 0.80,
        handletextpad=0.32,
    )

    ax_foot.text(
        0.875, 0.87,
        "PF radial tilt θ_rad (°)  [− inward / + outward]" if lang == "en" else "原丝径向倾角 θ_rad (°)  [− 向内 / + 向外]",
        fontsize=7.1, fontweight="bold", color="#2c333a", ha="center", va="top",
        transform=ax_foot.transAxes,
    )
    cax_cb = ax_foot.inset_axes([0.770, 0.36, 0.210, 0.23])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax_cb,
        orientation="horizontal",
        ticks=[-20, -10, 0, 10, 20],
        extend="both",
    )
    cb.ax.tick_params(labelsize=6.8, length=2.5, pad=1.5)

    # Main figure title
    title = (
        "S1  Cross-sections (− end / Mid / + end) and PF radial tilt"
        if lang == "en"
        else "S1  微管截面形态（负端 / 中段 / 正端）与原丝径向倾角"
    )
    slice_mode_str = fr.summary_card.get("slice_coordinate_mode", "local_ptf")
    fig.suptitle(
        f"{title}   ·   t = {fr.time_ns:.3g} ns   ·   {slice_mode_str}",
        fontsize=11.0,
        fontweight="bold",
        y=0.968,
    )
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def _interface_display_state(interface):
    if interface["kind"] == "open_boundary":
        return "open"
    states = {pair["state"] for pair in interface["pairs"]}
    for state in ("separated", "warning", "intact"):
        if state in states:
            return state
    return "open"


def _spread_1d_positions(
    xs: Sequence[float],
    min_gap: float,
    lo: float,
    hi: float,
) -> list[float]:
    """Spread 1D label positions so adjacent items are separated by at least `min_gap`."""
    n = len(xs)
    if n == 0:
        return []
    order = np.argsort(xs)
    vals = np.array([float(xs[i]) for i in order], dtype=np.float64)
    if n > 1:
        max_feasible = (hi - lo) / max(1, n - 1)
        gap = min(float(min_gap), max_feasible * 0.96)
        # Forward + backward relaxation to stay close to original anchors
        for _ in range(6):
            for i in range(1, n):
                if vals[i] < vals[i - 1] + gap:
                    mid = 0.5 * (vals[i] + vals[i - 1])
                    vals[i - 1] = mid - 0.5 * gap
                    vals[i] = mid + 0.5 * gap
            vals = np.clip(vals, lo, hi)
            for i in range(1, n):
                if vals[i] < vals[i - 1] + gap:
                    vals[i] = vals[i - 1] + gap
            if vals[-1] > hi:
                shift = vals[-1] - hi
                vals -= shift
                for i in range(n - 2, -1, -1):
                    if vals[i] > vals[i + 1] - gap:
                        vals[i] = vals[i + 1] - gap
            vals = np.clip(vals, lo, hi)
    out = [0.0] * n
    for pos, orig_idx in enumerate(order):
        out[int(orig_idx)] = float(vals[pos])
    return out


def _smooth_pf_curve_2d(
    x_pts: np.ndarray,
    z_pts: np.ndarray,
    dr_pts: np.ndarray,
    depth_pts: Optional[np.ndarray] = None,
    n_sub: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a shape-preserving C1 smooth curve (PCHIP) through contiguous monomer centroids."""
    x_arr = np.asarray(x_pts, dtype=np.float64)
    z_arr = np.asarray(z_pts, dtype=np.float64)
    dr_arr = np.asarray(dr_pts, dtype=np.float64)
    d_arr = np.zeros_like(x_arr) if depth_pts is None else np.asarray(depth_pts, dtype=np.float64)
    n = len(x_arr)
    if n <= 1:
        return x_arr, z_arr, dr_arr, d_arr
    if n == 2:
        t = np.linspace(0.0, 1.0, max(12, n_sub))
        return (
            x_arr[0] + t * (x_arr[1] - x_arr[0]),
            z_arr[0] + t * (z_arr[1] - z_arr[0]),
            dr_arr[0] + t * (dr_arr[1] - dr_arr[0]),
            d_arr[0] + t * (d_arr[1] - d_arr[0]),
        )
    ds = np.hypot(np.diff(x_arr), np.diff(z_arr))
    ds = np.maximum(ds, 1e-4)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s_dense = np.linspace(0.0, s[-1], (n - 1) * n_sub + 1)
    from scipy.interpolate import PchipInterpolator
    fx = PchipInterpolator(s, x_arr)
    fz = PchipInterpolator(s, z_arr)
    fdr = PchipInterpolator(s, dr_arr)
    fd = PchipInterpolator(s, d_arr)
    return fx(s_dense), fz(s_dense), fdr(s_dense), fd(s_dense)


def _draw_depth_aware_pf_spine(
    ax,
    sx: np.ndarray,
    sz: np.ndarray,
    sdr: np.ndarray,
    sdepth: np.ndarray,
    *,
    cmap,
    norm,
    front_lw: float,
    front_alpha: float,
    back_lw: float,
    back_alpha: float,
    zorder_base: float,
    dash_on_nm: float = 2.2,
    dash_off_nm: float = 1.8,
) -> None:
    """Draw a smooth PF spine following solid-geometry hidden-line rules:
    front hemisphere (depth >= 0) = solid line; back occluded hemisphere (depth < 0) = dashed line.
    Back dashes are arc-length sampled in nm so every colored dash is uniform and crisp.
    """
    if len(sx) < 2:
        return
    seg_front = 0.5 * (sdepth[:-1] + sdepth[1:]) >= 0.0
    # Split into maximal contiguous runs of front (True) vs back (False) segments
    n_seg = len(seg_front)
    run_start = 0
    while run_start < n_seg:
        is_front = bool(seg_front[run_start])
        run_end = run_start + 1
        while run_end < n_seg and bool(seg_front[run_end]) == is_front:
            run_end += 1
        rx = sx[run_start:run_end + 1]
        rz = sz[run_start:run_end + 1]
        rdr = sdr[run_start:run_end + 1]

        if is_front:
            ax.plot(
                rx, rz,
                color="#1e293b",
                lw=front_lw + 1.05,
                alpha=front_alpha * 0.72,
                solid_capstyle="round",
                zorder=zorder_base + 0.06,
            )
            pts_lc = np.column_stack([rx, rz]).reshape(-1, 1, 2)
            segs_lc = np.concatenate([pts_lc[:-1], pts_lc[1:]], axis=1)
            lc = LineCollection(
                segs_lc,
                cmap=cmap,
                norm=norm,
                linewidths=front_lw,
                alpha=front_alpha,
                capstyle="round",
                zorder=zorder_base + 0.09,
            )
            lc.set_array(0.5 * (rdr[:-1] + rdr[1:]))
            ax.add_collection(lc)
        else:
            # Arc-length dash sampling for back-wall occluded spine (wide, crisp solid-geometry dashes)
            ds = np.hypot(np.diff(rx), np.diff(rz))
            s_arc = np.concatenate([[0.0], np.cumsum(ds)])
            total_len = float(s_arc[-1])
            period = dash_on_nm + dash_off_nm
            dash_segs_back: list[np.ndarray] = []
            dash_segs_col: list[np.ndarray] = []
            dash_vals: list[float] = []
            pos = 0.0
            while pos < total_len - 0.15:
                end_pos = min(pos + dash_on_nm, total_len)
                if end_pos - pos >= 0.30:
                    s_sub = np.linspace(pos, end_pos, 5)
                    dx = np.interp(s_sub, s_arc, rx)
                    dz = np.interp(s_sub, s_arc, rz)
                    ddr = np.interp(s_sub, s_arc, rdr)
                    poly = np.column_stack([dx, dz])
                    dash_segs_back.append(poly)
                    dash_segs_col.append(poly)
                    dash_vals.append(float(np.mean(ddr)))
                pos += period
            if dash_segs_back:
                lc_bg = LineCollection(
                    dash_segs_back,
                    colors="#334155",
                    linewidths=back_lw + 0.65,
                    alpha=min(0.68, back_alpha * 0.85),
                    capstyle="butt",
                    zorder=zorder_base + 0.06,
                )
                ax.add_collection(lc_bg)
                lc_fg = LineCollection(
                    dash_segs_col,
                    cmap=cmap,
                    norm=norm,
                    linewidths=back_lw,
                    alpha=back_alpha,
                    capstyle="butt",
                    zorder=zorder_base + 0.09,
                )
                lc_fg.set_array(np.asarray(dash_vals, dtype=np.float64))
                ax.add_collection(lc_fg)

        run_start = run_end


def _fallback_continuous_segments_from_pairs(
    pairs: list[dict],
    value_key: str,
    rise_nm: float,
) -> list[dict]:
    """Synthesize smooth contiguous-run profile segments from pair dicts when precomputed profile is absent."""
    valid = [
        p for p in pairs
        if np.isfinite(p.get("axial_position_nm", np.nan)) and np.isfinite(p.get(value_key, np.nan))
    ]
    if not valid:
        return []
    rise = float(rise_nm) if (np.isfinite(rise_nm) and rise_nm > 0) else 4.07
    valid.sort(key=lambda p: float(p["axial_position_nm"]))
    runs: list[list[dict]] = [[valid[0]]]
    for prev, curr in zip(valid[:-1], valid[1:]):
        if abs(float(curr["axial_position_nm"]) - float(prev["axial_position_nm"])) > 1.6 * rise:
            runs.append([curr])
        else:
            runs[-1].append(curr)

    segs: list[dict] = []
    for run in runs:
        zs = np.array([float(p["axial_position_nm"]) for p in run], dtype=np.float64)
        vs = np.array([float(p[value_key]) for p in run], dtype=np.float64)
        z_lo = float(zs.min() - 0.5 * rise)
        z_hi = float(zs.max() + 0.5 * rise)
        n_grid = max(8, int(round((z_hi - z_lo) / 0.35)) + 1)
        z_grid = np.linspace(z_lo, z_hi, n_grid)
        if len(zs) == 1:
            v_grid = np.full_like(z_grid, vs[0])
        else:
            sigma = 0.55 * rise
            diff = (z_grid[:, None] - zs[None, :]) / sigma
            w = np.exp(-0.5 * diff * diff)
            v_grid = (w @ vs) / np.maximum(w.sum(axis=1), 1e-12)
        out_key = "q" if value_key == "Q_lat" else "d_perp_nm"
        segs.append(
            {
                "z_nm": z_grid.tolist(),
                out_key: v_grid.tolist(),
                "z_lo_nm": z_lo,
                "z_hi_nm": z_hi,
                "n_pairs": len(run),
            }
        )
    return segs


def _render_continuous_axial_ribbons(
    ax,
    interfaces: list[dict],
    *,
    use_q: bool,
    z_tube_lo: float,
    z_tube_hi: float,
    rise_nm: float,
    cmap,
    norm,
    truncated_by_pf: Optional[dict[int, list[dict]]] = None,
    lang: Literal["en", "zh"] = "en",
) -> tuple[list, float]:
    """Render seamless continuous ribbons per interface row on a clean white background.

    Returns (drawn_meshes, representative_sigma_z_nm).
    Genuine missing/truncated axial spans (internal vacancies, truncated PF ends, or open
    boundaries) are marked with faint hatched outlines while natural helical stagger outside
    intact interfaces remains pure white. Separated spans receive high-contrast double-stroke
    cyan-on-dark borders.
    """
    ax.set_facecolor("#ffffff")
    meshes = []
    sigmas: list[float] = []
    row_half_h = 0.385
    rise = float(rise_nm) if (np.isfinite(rise_nm) and rise_nm > 0) else 4.07
    val_key = "q" if use_q else "d_perp_nm"
    pair_key = "Q_lat" if use_q else "d_perp_nm"
    prof_key = "axial_q_profile" if use_q else "axial_d_perp_profile"
    trunc_map = truncated_by_pf or {}

    for row_idx, im in enumerate(interfaces):
        if im["kind"] == "open_boundary":
            if np.isfinite(z_tube_lo) and np.isfinite(z_tube_hi) and z_tube_hi > z_tube_lo:
                ax.add_patch(
                    Rectangle(
                        (z_tube_lo, row_idx - row_half_h),
                        z_tube_hi - z_tube_lo,
                        2.0 * row_half_h,
                        facecolor="#f8fafc",
                        edgecolor="#cbd5e1",
                        linewidth=0.75,
                        linestyle="--",
                        hatch="////",
                        zorder=1,
                    )
                )
                ax.text(
                    0.5 * (z_tube_lo + z_tube_hi),
                    row_idx,
                    "Open boundary (missing PF)" if lang == "en" else "开放边界（原丝缺失）",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    style="italic",
                    color="#64748b",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
                    zorder=3,
                )
            continue

        segs = list(im.get(prof_key) or [])
        if not segs and im.get("pairs"):
            segs = _fallback_continuous_segments_from_pairs(im["pairs"], pair_key, rise)

        covered: list[tuple[float, float]] = []
        for seg in segs:
            z_arr = np.asarray(seg["z_nm"], dtype=np.float64)
            if len(z_arr) >= 2:
                covered.append((float(z_arr[0]), float(z_arr[-1])))
            if seg.get("sigma_z_nm"):
                sigmas.append(float(seg["sigma_z_nm"]))
        covered.sort()

        # Mark ONLY genuinely absent/truncated axial spans (never natural helical 3-start stagger):
        # (a) internal vacancy gaps between two present segments on the same interface row;
        # (b) truncated terminal spans when pf_i or pf_j is reported in Stage-0 truncated_protofilaments.
        absent_gaps: list[tuple[float, float]] = []
        for prev_cov, next_cov in zip(covered[:-1], covered[1:]):
            if next_cov[0] - prev_cov[1] > 0.4 * rise:
                absent_gaps.append((prev_cov[1], next_cov[0]))

        for pid_end in (im.get("pf_i"), im.get("pf_j")):
            for tr in trunc_map.get(pid_end, ()):
                m_lo, m_hi = float(tr["missing_z_range_nm"][0]), float(tr["missing_z_range_nm"][1])
                if m_hi - m_lo < 0.5 * rise:
                    continue
                g_lo = m_lo - 0.5 * rise
                g_hi = m_hi + 0.5 * rise
                # Trim overlap against any covered segment on this row so hatching abuts the ribbon cleanly
                rem = [(g_lo, g_hi)]
                for c_lo, c_hi in covered:
                    nxt: list[tuple[float, float]] = []
                    for a0, a1 in rem:
                        if c_hi <= a0 or c_lo >= a1:
                            nxt.append((a0, a1))
                        else:
                            if c_lo > a0:
                                nxt.append((a0, c_lo))
                            if c_hi < a1:
                                nxt.append((c_hi, a1))
                    rem = nxt
                for a0, a1 in rem:
                    if a1 - a0 > 0.5 * rise:
                        absent_gaps.append((a0, a1))

        # Merge overlapping absent intervals if both pf_i & pf_j are truncated
        if absent_gaps:
            absent_gaps.sort()
            merged_gaps: list[list[float]] = [[absent_gaps[0][0], absent_gaps[0][1]]]
            for a0, a1 in absent_gaps[1:]:
                if a0 <= merged_gaps[-1][1] + 0.1:
                    merged_gaps[-1][1] = max(merged_gaps[-1][1], a1)
                else:
                    merged_gaps.append([a0, a1])
            for g_lo, g_hi in merged_gaps:
                ax.add_patch(
                    Rectangle(
                        (g_lo, row_idx - row_half_h),
                        g_hi - g_lo,
                        2.0 * row_half_h,
                        facecolor="#fafbfd",
                        edgecolor="#d0d7de",
                        linewidth=0.7,
                        linestyle="--",
                        hatch="////",
                        zorder=1,
                    )
                )

        # Smooth Gouraud-shaded continuous ribbons for each physically contiguous segment
        for seg in segs:
            z_arr = np.asarray(seg["z_nm"], dtype=np.float64)
            v_arr = np.asarray(seg[val_key], dtype=np.float64)
            if len(z_arr) < 2 or not np.any(np.isfinite(v_arr)):
                continue
            Z_m = np.vstack([z_arr, z_arr])
            Y_m = np.vstack([np.full_like(z_arr, row_idx - row_half_h), np.full_like(z_arr, row_idx + row_half_h)])
            V_m = np.vstack([v_arr, v_arr])
            mesh = ax.pcolormesh(
                Z_m, Y_m, V_m,
                shading="gouraud",
                cmap=cmap,
                norm=norm,
                rasterized=True,
                zorder=2,
            )
            meshes.append(mesh)
            ax.add_patch(
                Rectangle(
                    (float(z_arr[0]), row_idx - row_half_h),
                    float(z_arr[-1] - z_arr[0]),
                    2.0 * row_half_h,
                    facecolor="none",
                    edgecolor="#00000028",
                    linewidth=0.45,
                    zorder=3,
                )
            )

        # High-contrast double-stroke highlight around separated axial spans
        sep_zs = sorted(
            float(p["axial_position_nm"])
            for p in (im.get("pairs") or [])
            if p.get("state") == "separated" and np.isfinite(p.get("axial_position_nm", np.nan))
        )
        if sep_zs:
            sep_spans: list[list[float]] = [[sep_zs[0] - 0.48 * rise, sep_zs[0] + 0.48 * rise]]
            for zp in sep_zs[1:]:
                lo_p, hi_p = zp - 0.48 * rise, zp + 0.48 * rise
                if lo_p <= sep_spans[-1][1] + 0.25 * rise:
                    sep_spans[-1][1] = max(sep_spans[-1][1], hi_p)
                else:
                    sep_spans.append([lo_p, hi_p])
            for s_lo, s_hi in sep_spans:
                # Clamp neatly to the containing contiguous ribbon if possible
                for c_lo, c_hi in covered:
                    if s_lo < c_hi and s_hi > c_lo:
                        s_lo = max(s_lo, c_lo)
                        s_hi = min(s_hi, c_hi)
                        break
                if s_hi <= s_lo:
                    continue
                ax.add_patch(
                    Rectangle(
                        (s_lo, row_idx - row_half_h),
                        s_hi - s_lo,
                        2.0 * row_half_h,
                        facecolor="none",
                        edgecolor="#111111",
                        linewidth=2.15,
                        zorder=4,
                    )
                )
                ax.add_patch(
                    Rectangle(
                        (s_lo, row_idx - row_half_h),
                        s_hi - s_lo,
                        2.0 * row_half_h,
                        facecolor="none",
                        edgecolor="#00e5ff",
                        linewidth=1.15,
                        zorder=5,
                    )
                )

    ax.set_ylim(max(len(interfaces), 1) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    rep_sigma = float(np.median(sigmas)) if sigmas else round(0.45 * rise, 2)
    return meshes, rep_sigma


def plot_s2_axial_dual_heatmap(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure S2: Simplified 3D Dual Orthogonal MT Side Views (0 deg front facing Seam & 90 deg side)
    paired with seamless continuous bead-level Q_lat(z) (or d_perp(z) in static self-only mode)."""
    _configure_style(lang)
    fr = result.frame_results[frame_position]
    topo = result.topology
    rep = topo.integrity_report
    r0 = float(result.user_baseline.radius_nm)
    rise = float(result.user_baseline.monomer_rise_nm)
    if not np.isfinite(rise) or rise <= 0:
        rise = 4.07
    interfaces = _ordered_interfaces_seam_top(fr.interface_metrics)
    seam = next((im for im in interfaces if im["lattice_kind"] == "Seam"), None)

    use_q = any(
        bool(im.get("axial_q_profile"))
        or any(np.isfinite(p.get("Q_lat", np.nan)) for p in (im.get("pairs") or []))
        for im in interfaces
        if im["kind"] == "native_interface"
    )

    # Canonical Seam-oriented 3D basis:
    # a_hat = axial unit (- -> +), u_front = direction toward Seam, u_right = a_hat x u_front
    origin = np.asarray(fr.axis_origin_nm, dtype=np.float64)
    a_hat = np.asarray(fr.axis_unit, dtype=np.float64)
    a_hat /= np.linalg.norm(a_hat) + 1e-12
    e1 = np.asarray(fr.basis_e1, dtype=np.float64)
    e2 = np.asarray(fr.basis_e2, dtype=np.float64)
    ref_seam_az = getattr(topo, "ref_seam_azimuth_rad", None)
    ref_slot_az = getattr(topo, "ref_slot_azimuth_rad", None) or {}
    pf_metrics_map = {pm["pf_id"]: pm for pm in fr.pf_metrics}

    if ref_seam_az is not None:
        u_front = np.cos(float(ref_seam_az)) * e1 + np.sin(float(ref_seam_az)) * e2
    elif seam is not None and seam["pf_i"] in pf_metrics_map and seam["pf_j"] in pf_metrics_map:
        c_mid = 0.5 * (
            np.asarray(pf_metrics_map[seam["pf_i"]]["centroid_nm"], dtype=np.float64)
            + np.asarray(pf_metrics_map[seam["pf_j"]]["centroid_nm"], dtype=np.float64)
        ) - origin
        c_mid = c_mid - np.dot(c_mid, a_hat) * a_hat
        u_front = c_mid / (np.linalg.norm(c_mid) + 1e-12)
    else:
        u_front = e1.copy()
    u_front = u_front - np.dot(u_front, a_hat) * a_hat
    u_front /= np.linalg.norm(u_front) + 1e-12
    u_right = np.cross(a_hat, u_front)
    u_right /= np.linalg.norm(u_right) + 1e-12

    # Assemble 3D contiguous monomer segments per PF
    mon_xyz = getattr(fr, "monomer_centroids_nm", None)
    pf_geom_list: list[dict] = []
    all_z_vals: list[float] = []
    all_x_extents: list[float] = [r0 + 2.0]

    if mon_xyz is not None and len(mon_xyz) > 0:
        mon_arr = np.asarray(mon_xyz, dtype=np.float64)
        for pf in topo.protofilaments:
            segs_3d = [mon_arr[seg] for seg in pf.contiguous_segments if len(seg) >= 1]
            if not segs_3d:
                continue
            all_pts = np.vstack(segs_3d)
            rel = all_pts - origin
            zs = rel @ a_hat
            all_z_vals.extend(zs.tolist())
            r_perp = np.linalg.norm(rel - np.outer(zs, a_hat), axis=1)
            all_x_extents.append(float(np.max(r_perp)) + 2.0)
            pf_geom_list.append(
                {
                    "kind": "present",
                    "pf_id": pf.pf_id,
                    "slot_idx": pf.slot_idx,
                    "segs_3d": segs_3d,
                    "all_pts": all_pts,
                }
            )
    else:
        for pm in fr.pf_metrics:
            seg = np.vstack([np.asarray(pm["line_start_nm"], dtype=np.float64), np.asarray(pm["line_end_nm"], dtype=np.float64)])
            rel = seg - origin
            zs = rel @ a_hat
            all_z_vals.extend(zs.tolist())
            r_perp = np.linalg.norm(rel - np.outer(zs, a_hat), axis=1)
            all_x_extents.append(float(np.max(r_perp)) + 2.0)
            pf_geom_list.append(
                {
                    "kind": "present",
                    "pf_id": pm["pf_id"],
                    "slot_idx": pm["slot_idx"],
                    "segs_3d": [seg],
                    "all_pts": seg,
                }
            )

    z_mon_lo = float(min(all_z_vals)) if all_z_vals else -20.0
    z_mon_hi = float(max(all_z_vals)) if all_z_vals else 20.0
    z_tube_lo = z_mon_lo - 0.5 * rise
    z_tube_hi = z_mon_hi + 0.5 * rise

    # Missing whole PFs & truncated PF segments as 3D dashed reference guides
    missing_whole = list(getattr(rep, "missing_pf_ids", []) or [])
    truncated_list = list(getattr(rep, "truncated_protofilaments", []) or [])
    pf_geom_by_id = {g["pf_id"]: g for g in pf_geom_list}
    missing_guides: list[dict] = []

    for pid in sorted(missing_whole):
        slot = pid - 1
        if slot not in ref_slot_az:
            continue
        phi_s = float(ref_slot_az[slot])
        u_r = np.cos(phi_s) * e1 + np.sin(phi_s) * e2
        p_lo = origin + r0 * u_r + z_mon_lo * a_hat
        p_hi = origin + r0 * u_r + z_mon_hi * a_hat
        missing_guides.append(
            {
                "kind": "missing_whole",
                "pf_id": pid,
                "label": f"PF{pid:02d}×",
                "pts_3d": np.vstack([p_lo, p_hi]),
                "z_lo": z_mon_lo,
                "z_hi": z_mon_hi,
            }
        )

    for tr in truncated_list:
        pid = int(tr["pf_id"])
        slot = int(tr["slot_idx"])
        if slot not in ref_slot_az:
            continue
        z_m_lo, z_m_hi = float(tr["missing_z_range_nm"][0]), float(tr["missing_z_range_nm"][1])
        if z_m_hi - z_m_lo < 0.5 * rise:
            continue
        phi_s = float(ref_slot_az[slot])
        u_r = np.cos(phi_s) * e1 + np.sin(phi_s) * e2
        # Anchor start smoothly from the truncated PF's nearest end if present
        p_lo = origin + r0 * u_r + z_m_lo * a_hat
        p_hi = origin + r0 * u_r + z_m_hi * a_hat
        if pid in pf_geom_by_id:
            present_pts = pf_geom_by_id[pid]["all_pts"]
            if tr.get("missing_end") == "plus":
                p_lo = present_pts[-1]
            elif tr.get("missing_end") == "minus":
                p_hi = present_pts[0]
        missing_guides.append(
            {
                "kind": "truncated",
                "pf_id": pid,
                "label": f"PF{pid:02d}*",
                "pts_3d": np.vstack([p_lo, p_hi]),
                "z_lo": z_m_lo,
                "z_hi": z_m_hi,
            }
        )

    # Separated lateral pair 3D connectors & de novo cross-gap closure 3D connectors
    sep_connectors_3d: list[tuple[np.ndarray, np.ndarray]] = []
    for im in interfaces:
        if im["kind"] != "native_interface":
            continue
        for p in (im.get("pairs") or []):
            if p.get("state") == "separated" and "pos_i_nm" in p and "pos_j_nm" in p:
                sep_connectors_3d.append(
                    (np.asarray(p["pos_i_nm"], dtype=np.float64), np.asarray(p["pos_j_nm"], dtype=np.float64))
                )

    closure_list: list[dict] = list(getattr(fr, "closure_metrics", None) or [])
    closure_connectors_3d: list[tuple[np.ndarray, np.ndarray]] = []
    for cm in closure_list:
        for cp in (cm.get("closure_pairs") or []):
            if "pos_i_nm" in cp and "pos_j_nm" in cp:
                closure_connectors_3d.append(
                    (np.asarray(cp["pos_i_nm"], dtype=np.float64), np.asarray(cp["pos_j_nm"], dtype=np.float64))
                )

    # Build figure layout: Left (~50%): 0° & 90° dual side views | Right (~50%): Continuous Q_lat(z)
    fig = plt.figure(figsize=(13.4, 6.35), facecolor="white")
    outer = fig.add_gridspec(
        2, 2,
        height_ratios=[5.25, 0.85],
        width_ratios=[1.02, 1.04],
        left=0.052, right=0.935, top=0.855, bottom=0.025,
        wspace=0.22, hspace=0.16,
    )
    left_gs = outer[0, 0].subgridspec(1, 2, wspace=0.07)
    ax_v0 = fig.add_subplot(left_gs[0, 0])
    ax_v90 = fig.add_subplot(left_gs[0, 1], sharey=ax_v0)
    ax_q = fig.add_subplot(outer[0, 1])

    dr_norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0)
    cmap_dr = plt.get_cmap("RdBu_r")
    mon_radius_nm = min(1.85, 0.44 * rise)
    x_lim = max(15.5, float(max(all_x_extents)) + 1.4)
    z_pad_bot = 3.2
    z_pad_top = 6.2

    views = [
        (
            ax_v0,
            u_right,
            u_front,
            "0° Front (facing ★ Seam)" if lang == "en" else "0° 正视（面向 ★ 接缝）",
            "x_0° (nm)",
            True,
        ),
        (
            ax_v90,
            u_front,
            -u_right,
            "90° Side (★ Seam right)" if lang == "en" else "90° 侧视（★ 接缝在右）",
            "x_90° (nm)",
            False,
        ),
    ]

    for ax_v, x_vec, d_vec, v_title, x_lbl, is_front_view in views:
        ax_v.set_facecolor("#ffffff")
        ax_v.set_aspect("equal", adjustable="box")
        ax_v.axvline(0.0, color="#cbd5e1", ls=":", lw=0.85, zorder=0)

        # Gather all drawable PF items with mean depth for back-to-front painter's sorting
        draw_items: list[tuple[float, str, dict]] = []
        for g in pf_geom_list:
            rel = g["all_pts"] - origin
            mean_d = float(np.mean(rel @ d_vec))
            draw_items.append((mean_d, "present", g))
        for mg in missing_guides:
            rel = mg["pts_3d"] - origin
            mean_d = float(np.mean(rel @ d_vec))
            draw_items.append((mean_d, mg["kind"], mg))
        draw_items.sort(key=lambda item: item[0])

        top_labels: list[tuple[str, float, float, str, str]] = []  # (text, x_anchor, z_anchor, color, style)
        zorder_base = 2

        for idx_item, (mean_d, item_kind, item) in enumerate(draw_items):
            d_norm = float(np.clip((mean_d + r0) / max(2.0 * r0, 1.0), 0.0, 1.0))
            zo = zorder_base + idx_item * 0.25

            if item_kind in ("missing_whole", "truncated"):
                pts = item["pts_3d"]
                rel = pts - origin
                xs = rel @ x_vec
                zs = rel @ a_hat
                alpha_m = 0.65 + 0.25 * d_norm
                ax_v.plot(
                    xs, zs,
                    ls=(0, (1.2, 2.2)),
                    color="#6b7280",
                    lw=2.0,
                    alpha=alpha_m,
                    dash_capstyle="round",
                    zorder=zo,
                )
                # Subtle hollow dotted monomer extent rings along the missing span
                n_miss_slots = max(1, int(round(abs(zs[-1] - zs[0]) / rise)))
                if n_miss_slots >= 1:
                    t_slots = np.linspace(0.0, 1.0, n_miss_slots + 1)
                    if item_kind == "truncated":
                        t_slots = t_slots[1:]  # skip the anchor monomer that is actually present
                    for ts in t_slots:
                        xm = float(xs[0] + ts * (xs[-1] - xs[0]))
                        zm = float(zs[0] + ts * (zs[-1] - zs[0]))
                        ax_v.add_patch(
                            Circle(
                                (xm, zm), radius=mon_radius_nm,
                                facecolor="none", edgecolor="#94a3b8",
                                linewidth=0.75, linestyle=":", alpha=0.38 + 0.24 * d_norm,
                                zorder=zo - 0.05,
                            )
                        )
                # Always label missing/truncated PF (key structural defect) cleanly in both views
                top_labels.append((item["label"], float(xs[-1]), float(zs[-1]), "#475569", "italic"))
                continue

            # Present PF: high-contrast solid-geometry hidden-line convention
            # Front hemisphere (depth >= 0): crisp solid outline + light fill (so back wall stays visible!) + bold solid spine
            # Back hemisphere  (depth < 0):  nearly transparent fill + clear dashed outline + crisp dashed spine
            front_lw = 2.05 + 0.35 * max(0.0, 2.0 * d_norm - 1.0)
            front_alpha = 0.96 + 0.03 * max(0.0, 2.0 * d_norm - 1.0)
            back_lw = 1.35
            back_alpha = 0.72 + 0.08 * min(1.0, 2.0 * d_norm)

            top_anchor_x = 0.0
            top_anchor_z = -1e9
            for seg_3d in item["segs_3d"]:
                rel = seg_3d - origin
                xs = rel @ x_vec
                zs = rel @ a_hat
                ds_mon = rel @ d_vec
                r_perp = np.linalg.norm(rel - np.outer(zs, a_hat), axis=1)
                drs = r_perp - r0

                # 1. Monomer extent circles (crisp solid front with light fill; clear dashed back with ultra-light fill)
                for xm, zm, drm, dm in zip(xs, zs, drs, ds_mon):
                    is_front_m = float(dm) >= 0.0
                    dm_norm = float(np.clip((float(dm) + r0) / max(2.0 * r0, 1.0), 0.0, 1.0))
                    rgba = np.array(cmap_dr(dr_norm(np.clip(drm, -3.0, 3.0))), dtype=np.float64)
                    neutral_mix = 0.22 * np.exp(-0.5 * (drm / 0.8) ** 2)
                    fill_rgb = (1.0 - neutral_mix) * rgba[:3] + neutral_mix * np.array([0.78, 0.83, 0.88])
                    if is_front_m:
                        c_alpha = 0.13 + 0.06 * max(0.0, 2.0 * dm_norm - 1.0)
                        e_col = (0.20, 0.25, 0.33, 0.72 + 0.10 * max(0.0, 2.0 * dm_norm - 1.0))
                        c_ls = "-"
                        c_lw = 0.85
                    else:
                        c_alpha = 0.05 + 0.02 * min(1.0, 2.0 * dm_norm)
                        e_col = (0.42, 0.45, 0.50, 0.45 + 0.08 * min(1.0, 2.0 * dm_norm))
                        c_ls = (0, (4.0, 2.8))
                        c_lw = 0.75
                    ax_v.add_patch(
                        Circle(
                            (float(xm), float(zm)),
                            radius=mon_radius_nm,
                            facecolor=(*fill_rgb, c_alpha),
                            edgecolor=e_col,
                            linewidth=c_lw,
                            linestyle=c_ls,
                            zorder=zo,
                        )
                    )

                # 2. Smooth fitted centerline curve: bold solid front vs crisp dashed back
                if len(xs) >= 2:
                    sx, sz, sdr, sdepth = _smooth_pf_curve_2d(xs, zs, drs, depth_pts=ds_mon, n_sub=10)
                    _draw_depth_aware_pf_spine(
                        ax_v, sx, sz, sdr, sdepth,
                        cmap=cmap_dr, norm=dr_norm,
                        front_lw=front_lw, front_alpha=front_alpha,
                        back_lw=back_lw, back_alpha=back_alpha,
                        zorder_base=zo,
                    )

                # 3. Monomer centroid dots (crisp on front, subtle small on occluded back)
                front_mask = ds_mon >= 0.0
                back_mask = ~front_mask
                if np.any(back_mask):
                    back_cols = [cmap_dr(dr_norm(np.clip(v, -3.0, 3.0))) for v in drs[back_mask]]
                    ax_v.scatter(
                        xs[back_mask], zs[back_mask],
                        s=6.5,
                        c=back_cols,
                        edgecolors="#475569",
                        linewidths=0.45,
                        alpha=0.58,
                        zorder=zo + 0.12,
                    )
                if np.any(front_mask):
                    front_cols = [cmap_dr(dr_norm(np.clip(v, -3.0, 3.0))) for v in drs[front_mask]]
                    ax_v.scatter(
                        xs[front_mask], zs[front_mask],
                        s=13.5,
                        c=front_cols,
                        edgecolors="#1e293b",
                        linewidths=0.55,
                        alpha=0.98,
                        zorder=zo + 0.15,
                    )

                if float(zs[-1]) > top_anchor_z:
                    top_anchor_z = float(zs[-1])
                    top_anchor_x = float(xs[-1])

            # Decide whether to label this PF at top (keep clean & uncluttered: frontmost / Seam / edge PFs)
            is_seam_pf = seam is not None and item["pf_id"] in (seam["pf_i"], seam["pf_j"])
            has_trunc_guide = any(mg["pf_id"] == item["pf_id"] and mg["kind"] == "truncated" for mg in missing_guides)
            if not has_trunc_guide:
                if is_front_view and (d_norm >= 0.66 or is_seam_pf):
                    top_labels.append((f"PF{item['pf_id']:02d}", top_anchor_x, top_anchor_z, "#1f2328", "normal"))
                elif (not is_front_view) and (d_norm >= 0.80 or is_seam_pf):
                    top_labels.append((f"PF{item['pf_id']:02d}", top_anchor_x, top_anchor_z, "#1f2328", "normal"))

        # Draw separated lateral pair crack connectors: bold solid in front (depth >= 0), crisp dashed in back (depth < 0)
        for pi_3d, pj_3d in sep_connectors_3d:
            rel_i = pi_3d - origin
            rel_j = pj_3d - origin
            d_pair = 0.5 * (float(rel_i @ d_vec) + float(rel_j @ d_vec))
            xi, zi = float(rel_i @ x_vec), float(rel_i @ a_hat)
            xj, zj = float(rel_j @ x_vec), float(rel_j @ a_hat)
            if d_pair >= 0.0:
                ax_v.plot(
                    [xi, xj], [zi, zj],
                    color="#e11d48",
                    ls="-",
                    lw=2.3,
                    alpha=0.98,
                    solid_capstyle="round",
                    zorder=zorder_base + len(draw_items) * 0.25 + 1.2,
                )
            else:
                ax_v.plot(
                    [xi, xj], [zi, zj],
                    color="#e11d48",
                    ls=(0, (4.2, 2.6)),
                    lw=1.8,
                    alpha=0.82,
                    dash_capstyle="butt",
                    zorder=zorder_base + len(draw_items) * 0.25 + 0.6,
                )

        # Draw de novo cross-gap closure connectors in emerald green (solid front / dashed back)
        for pi_3d, pj_3d in closure_connectors_3d:
            rel_i = pi_3d - origin
            rel_j = pj_3d - origin
            d_pair = 0.5 * (float(rel_i @ d_vec) + float(rel_j @ d_vec))
            xi, zi = float(rel_i @ x_vec), float(rel_i @ a_hat)
            xj, zj = float(rel_j @ x_vec), float(rel_j @ a_hat)
            if d_pair >= 0.0:
                ax_v.plot(
                    [xi, xj], [zi, zj],
                    color="#059669",
                    ls="-",
                    lw=2.4,
                    alpha=0.98,
                    solid_capstyle="round",
                    zorder=zorder_base + len(draw_items) * 0.25 + 1.4,
                )
            else:
                ax_v.plot(
                    [xi, xj], [zi, zj],
                    color="#059669",
                    ls=(0, (4.2, 2.6)),
                    lw=1.85,
                    alpha=0.84,
                    dash_capstyle="butt",
                    zorder=zorder_base + len(draw_items) * 0.25 + 0.8,
                )

        # Non-overlapping PF labels at the plus end
        if top_labels:
            # Cap at 6 cleanest labels (keep Seam + missing/truncated + spread across x)
            if len(top_labels) > 6:
                top_labels.sort(key=lambda t: (0 if ("*" in t[0] or "×" in t[0]) else 1, abs(t[1])))
                top_labels = top_labels[:6]
            lbl_z = z_mon_hi + 3.8
            spread_xs = _spread_1d_positions(
                [t[1] for t in top_labels],
                min_gap=4.9,
                lo=-x_lim + 2.4,
                hi=x_lim - 2.4,
            )
            for (txt, x_anc, z_anc, col, st), x_lbl_pos in zip(top_labels, spread_xs):
                ax_v.plot(
                    [x_anc, x_lbl_pos],
                    [min(z_anc + 0.9, lbl_z - 1.1), lbl_z - 1.0],
                    color="#94a3b8",
                    lw=0.6,
                    ls="--" if st == "italic" else "-",
                    zorder=20,
                )
                ax_v.text(
                    x_lbl_pos,
                    lbl_z,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    style=st,
                    fontweight="bold" if (seam and txt in (f"PF{seam['pf_i']:02d}", f"PF{seam['pf_j']:02d}")) else "normal",
                    color=col,
                    zorder=21,
                )

        # Subtle Seam indicator marker at minus end / top corner
        if ref_seam_az is not None or seam is not None:
            seam_x = 0.0 if is_front_view else r0
            ax_v.scatter(
                [seam_x], [z_mon_lo - 1.9],
                marker="*", s=54, color="#d49b00", edgecolors="#6e4e00", linewidths=0.45, zorder=22,
            )

        ax_v.set_xlim(-x_lim, x_lim)
        ax_v.set_ylim(z_mon_lo - z_pad_bot, z_mon_hi + z_pad_top)
        ax_v.set_xlabel(x_lbl, fontsize=8.4)
        ax_v.set_title(v_title, fontsize=9.0, fontweight="bold", pad=6.0)
        ax_v.tick_params(labelsize=8.0)
        ax_v.xaxis.set_major_locator(MaxNLocator(5))
        if is_front_view:
            ax_v.set_ylabel("Axial position z (nm)  (− → +)" if lang == "en" else "轴向位置 z (nm)  (− → +)", fontsize=8.8)
        else:
            ax_v.tick_params(labelleft=False)

    # --- Right Area: Seamless Smooth Continuous Q_lat(z) or d_perp(z) ---
    cmap_q = plt.get_cmap("magma" if use_q else "YlOrRd")
    norm_q = Normalize(0.0, 1.0) if use_q else Normalize(4.8, 6.8)

    # Determine full axial range across all interfaces & closure profiles for consistent x-axis
    ifc_zs: list[float] = [z_tube_lo, z_tube_hi]
    for im in interfaces:
        for seg in (im.get("axial_q_profile" if use_q else "axial_d_perp_profile") or []):
            if seg.get("z_nm"):
                ifc_zs.append(float(seg["z_nm"][0]))
                ifc_zs.append(float(seg["z_nm"][-1]))
        for p in (im.get("pairs") or []):
            zp = p.get("axial_position_nm")
            if zp is not None and np.isfinite(zp):
                ifc_zs.extend([float(zp) - 0.5 * rise, float(zp) + 0.5 * rise])
    for cm in closure_list:
        gr = cm.get("gap_z_range_nm") or []
        if len(gr) == 2:
            ifc_zs.extend([float(gr[0]), float(gr[1])])
    z_q_lo = min(ifc_zs) if ifc_zs else -20.0
    z_q_hi = max(ifc_zs) if ifc_zs else 20.0

    truncated_by_pf: dict[int, list[dict]] = {}
    for tr in truncated_list:
        truncated_by_pf.setdefault(int(tr["pf_id"]), []).append(tr)

    _, rep_sigma = _render_continuous_axial_ribbons(
        ax_q,
        interfaces,
        use_q=use_q,
        z_tube_lo=z_q_lo,
        z_tube_hi=z_q_hi,
        rise_nm=rise,
        cmap=cmap_q,
        norm=norm_q,
        truncated_by_pf=truncated_by_pf,
        lang=lang,
    )

    # Integrate de novo cross-gap closure C_new(z) ribbons (never duplicating existing open_boundary rows)
    open_ids = {im["interface_id"]: idx for idx, im in enumerate(interfaces) if im["kind"] == "open_boundary"}
    extra_closure_rows: list[dict] = []
    closure_norm = Normalize(0.0, 1.0)
    any_closure_ribbon = False
    row_half_h = 0.385

    def _draw_closure_ribbon(row_y: int, cm_rec: dict) -> None:
        nonlocal any_closure_ribbon
        prof = cm_rec.get("closure_profile") or {}
        z_arr = np.asarray(prof.get("z_nm") or [], dtype=np.float64)
        c_arr = np.asarray(prof.get("c_new") or [], dtype=np.float64)
        if len(z_arr) < 2:
            return
        Z_m = np.vstack([z_arr, z_arr])
        Y_m = np.vstack([np.full_like(z_arr, row_y - row_half_h), np.full_like(z_arr, row_y + row_half_h)])
        C_m = np.vstack([c_arr, c_arr])
        ax_q.pcolormesh(
            Z_m, Y_m, C_m,
            shading="gouraud",
            cmap=CLOSURE_CMAP,
            norm=closure_norm,
            rasterized=True,
            zorder=2,
        )
        ax_q.add_patch(
            Rectangle(
                (float(z_arr[0]), row_y - row_half_h),
                float(z_arr[-1] - z_arr[0]),
                2.0 * row_half_h,
                facecolor="none",
                edgecolor="#05966999",
                linewidth=0.85,
                zorder=3,
            )
        )
        any_closure_ribbon = True

    closed_open_rows: set[int] = set()
    for cm in closure_list:
        iid = cm["interface_id"]
        if iid in open_ids:
            if int(cm.get("n_closure_contacts", 0)) > 0:
                row_y = open_ids[iid]
                _draw_closure_ribbon(row_y, cm)
                closed_open_rows.add(row_y)
        else:
            extra_closure_rows.append(cm)

    if extra_closure_rows:
        ax_q.axhline(len(interfaces) - 0.5, color="#94a3b8", lw=0.95, ls="--", zorder=4)
        for k_c, cm in enumerate(extra_closure_rows):
            _draw_closure_ribbon(len(interfaces) + k_c, cm)

    total_rows = len(interfaces) + len(extra_closure_rows)
    ax_q.set_ylim(max(total_rows, 1) - 0.5, -0.5)
    z_margin = max(1.0, 0.35 * rise)
    ax_q.set_xlim(z_q_lo - z_margin, z_q_hi + z_margin)

    y_labels = []
    for idx_i, im in enumerate(interfaces):
        lbl = ("★ " if im["lattice_kind"] == "Seam" else "") + im["interface_id"]
        if im["kind"] == "open_boundary":
            if idx_i in closed_open_rows:
                lbl += " [Open/Closure]" if lang == "en" else " [开放/闭合]"
            else:
                lbl += " [Open]" if lang == "en" else " [开放]"
        y_labels.append(lbl)
    for cm in extra_closure_rows:
        y_labels.append(f"{cm['interface_id']} [Closure]" if lang == "en" else f"{cm['interface_id']} [闭合]")

    ax_q.set_yticks(range(total_rows))
    ax_q.set_yticklabels(y_labels, fontsize=7.8 if extra_closure_rows else 8.0)
    for r_idx, tick_lbl in enumerate(ax_q.get_yticklabels()):
        if r_idx < len(interfaces):
            if interfaces[r_idx]["lattice_kind"] == "Seam":
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#8a6100")
            elif r_idx in closed_open_rows:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#047857")
        else:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#047857")

    ax_q.set_xlabel("Axial position z (nm)  (− → +)" if lang == "en" else "轴向位置 z (nm)  (− → +)", fontsize=8.8)
    if use_q:
        q_title = (
            f"Continuous lateral contact retention Q_lat(z)\nBead-level Gaussian kernel (σ_z = {rep_sigma:.2f} nm)"
            if lang == "en"
            else f"连续横向接触保留率 Q_lat(z)\n珠粒级高斯核平滑 (σ_z = {rep_sigma:.2f} nm)"
        )
    else:
        q_title = (
            "Continuous lateral spacing d_perp(z)\nContiguous-run smooth profile (no external ref)"
            if lang == "en"
            else "连续横向间距 d_perp(z)\n连续段平滑剖面（无外部参考）"
        )
    ax_q.set_title(q_title, fontsize=9.0, fontweight="bold", pad=6.0, linespacing=1.25)

    # Vertical colorbar cleanly docked to the right of ax_q
    cax_q = fig.add_axes([0.946, 0.205, 0.013, 0.635])
    cb_q = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm_q, cmap=cmap_q),
        cax=cax_q,
        orientation="vertical",
        extend="neither" if use_q else "both",
    )
    cb_q.ax.tick_params(labelsize=8.0)
    cb_q.set_label("Q_lat(z)" if use_q else "d_perp(z) (nm)", fontsize=8.6, labelpad=4.0)

    # --- Compact Bottom Footer Strip: Left (3D view colorbar & legend) | Right (Q_lat + C_new legend) ---
    ax_fl = fig.add_subplot(outer[1, 0])
    ax_fl.set_xlim(0.0, 1.0)
    ax_fl.set_ylim(0.0, 1.0)
    ax_fl.set_axis_off()
    ax_fl.add_patch(
        FancyBboxPatch(
            (0.0, 0.04), 1.0, 0.92,
            boxstyle="round,pad=0.008,rounding_size=0.03",
            facecolor="#f8f9fb", edgecolor="#d6dce2", linewidth=0.75,
            transform=ax_fl.transAxes, zorder=0,
        )
    )
    ax_fl.text(
        0.19, 0.88,
        "ΔR = R − R₀ (nm)  [− in / + out]" if lang == "en" else "径向偏移 ΔR = R − $R_0$ (nm)  [− 内 / + 外]",
        fontsize=6.9, fontweight="bold", color="#2c333a", ha="center", va="top",
        transform=ax_fl.transAxes,
    )
    cax_dr = ax_fl.inset_axes([0.03, 0.36, 0.32, 0.24])
    cb_dr = fig.colorbar(
        plt.cm.ScalarMappable(norm=dr_norm, cmap=cmap_dr),
        cax=cax_dr,
        orientation="horizontal",
        ticks=[-3, -1.5, 0, 1.5, 3],
        extend="both",
    )
    cb_dr.ax.tick_params(labelsize=6.5, length=2.2, pad=1.2)

    handles_l = [
        Line2D([0], [0], color="#334155", ls="-", lw=2.0,
               label="Front PF (visible)" if lang == "en" else "前侧可见原丝"),
        Line2D([0], [0], color="#334155", ls="--", lw=1.5, alpha=0.65,
               label="Back PF (occluded)" if lang == "en" else "背面遮挡原丝"),
        Line2D([0], [0], color="#64748b", ls=":", lw=1.8,
               label="Missing/trunc. (* / ×)" if lang == "en" else "缺失/截断 (* / ×)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#cbd5e1", markeredgecolor="#475569",
               markersize=6.6, label="Monomer (r≈1.9 nm)" if lang == "en" else "单体范围"),
        Line2D([0], [0], color="#e11d48", ls="-", lw=1.8,
               label="Crack (— / --)" if (lang == "en" and closure_connectors_3d) else ("Crack (— front / -- back)" if lang == "en" else "分离裂口（前实/后虚）")),
    ]
    if closure_connectors_3d:
        handles_l.append(
            Line2D([0], [0], color="#059669", ls="-", lw=2.0,
                   label="Closure (— / --)" if lang == "en" else "新建闭合（前实/后虚）")
        )
    ax_fl.legend(
        handles=handles_l,
        loc="center left",
        bbox_to_anchor=(0.375, 0.50),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handlelength=1.40,
        columnspacing=0.72,
        labelspacing=0.22,
    )

    ax_fr = fig.add_subplot(outer[1, 1])
    ax_fr.set_xlim(0.0, 1.0)
    ax_fr.set_ylim(0.0, 1.0)
    ax_fr.set_axis_off()
    ax_fr.add_patch(
        FancyBboxPatch(
            (0.0, 0.04), 1.0, 0.92,
            boxstyle="round,pad=0.008,rounding_size=0.03",
            facecolor="#f8f9fb", edgecolor="#d6dce2", linewidth=0.75,
            transform=ax_fr.transAxes, zorder=0,
        )
    )
    handles_r = [
        Rectangle((0, 0), 1, 1, facecolor="#fafbfd", edgecolor="#cbd5e1", linestyle="--", hatch="////",
                  label="Absent / truncated span" if lang == "en" else "缺失 / 截断单体区域"),
        Rectangle((0, 0), 1, 1, facecolor="#1a1040", edgecolor="#00e5ff", linewidth=1.6,
                  label="Separated span" if lang == "en" else "横向分离区段"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#d49b00", markeredgecolor="#6e4e00",
               markersize=7.0, label="Seam (row 1)" if lang == "en" else "接缝界面（第 1 行）"),
    ]
    if any_closure_ribbon:
        ax_fr.text(
            0.225, 0.88,
            "C_new(z) = ρ_new / ρ_ref" if lang == "en" else "新建接触率 C_new(z) = ρ_new / ρ_ref",
            fontsize=6.8, fontweight="bold", color="#065f46", ha="center", va="top",
            transform=ax_fr.transAxes,
        )
        cax_cnew = ax_fr.inset_axes([0.04, 0.36, 0.37, 0.24])
        cb_cn = fig.colorbar(
            plt.cm.ScalarMappable(norm=closure_norm, cmap=CLOSURE_CMAP),
            cax=cax_cnew,
            orientation="horizontal",
            ticks=[0.0, 0.5, 1.0],
            extend="max",
        )
        cb_cn.ax.tick_params(labelsize=6.5, length=2.2, pad=1.2)
        ax_fr.plot([0.455, 0.455], [0.14, 0.86], color="#d6dce2", lw=0.8, transform=ax_fr.transAxes, zorder=1)
        ax_fr.legend(
            handles=handles_r,
            loc="center left",
            bbox_to_anchor=(0.48, 0.50),
            ncol=1,
            frameon=False,
            fontsize=6.6,
            handlelength=1.45,
            labelspacing=0.26,
        )
    else:
        ax_fr.legend(
            handles=handles_r,
            loc="center",
            bbox_to_anchor=(0.50, 0.50),
            ncol=2,
            frameon=False,
            fontsize=7.0,
            handlelength=1.5,
            columnspacing=1.2,
            labelspacing=0.40,
        )

    sup_title = (
        "S2  Simplified 3D Microtubule Geometry & Continuous Lateral Contact Retention"
        if (lang == "en" and use_q)
        else (
            "S2  Simplified 3D Microtubule Geometry & Continuous Lateral Spacing"
            if lang == "en"
            else (
                "S2  简化三维微管几何形态与连续横向接触保留率"
                if use_q
                else "S2  简化三维微管几何形态与连续横向间距"
            )
        )
    )
    r0_tok = "R₀" if lang == "en" else "$R_0$"
    fig.suptitle(
        f"{sup_title}   ·   t = {fr.time_ns:.3g} ns   ·   {r0_tok} = {r0:.2f} nm",
        fontsize=11.0,
        fontweight="bold",
        y=0.968,
    )
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)



def _extract_active_closure_spans(
    frame_results,
    times: np.ndarray,
    *,
    min_contacts: int = 3,
    min_c_new: float = 0.08,
) -> list[dict]:
    """Extract contiguous time spans where any cross-gap closure interface is active."""
    if len(times) == 0:
        return []
    seen_ids: list[str] = []
    for fr in frame_results:
        for cm in (getattr(fr, "closure_metrics", None) or []):
            iid = str(cm["interface_id"])
            if iid not in seen_ids:
                seen_ids.append(iid)
    if not seen_ids:
        return []

    t_span = float(times[-1] - times[0]) if len(times) > 1 else 1.0
    dt_med = float(np.median(np.diff(times))) if len(times) > 1 else 0.5
    min_w = max(dt_med, 0.008 * max(t_span, 1.0))

    active_rows: list[dict] = []
    for iid in seen_ids:
        mask = np.zeros(len(times), dtype=bool)
        for k, fr in enumerate(frame_results):
            for cm in (getattr(fr, "closure_metrics", None) or []):
                if str(cm["interface_id"]) == iid:
                    if (
                        int(cm.get("n_closure_contacts", 0)) >= min_contacts
                        or float(cm.get("c_new_max", 0.0)) >= min_c_new
                    ):
                        mask[k] = True
                    break
        if not np.any(mask):
            continue
        bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        spans: list[tuple[float, float]] = []
        for s_idx, e_idx in bounds:
            t0 = float(times[s_idx])
            t1 = float(times[e_idx - 1])
            if t1 - t0 < min_w:
                t1 = min(float(times[-1]), t0 + min_w) if t0 < float(times[-1]) else t0 + min_w
            spans.append((t0, t1))
        active_rows.append(
            {
                "interface_id": iid,
                "first_onset_ns": float(spans[0][0]),
                "spans": spans,
            }
        )
    active_rows.sort(key=lambda r: (r["first_onset_ns"], r["interface_id"]))
    return active_rows


def plot_t1_trajectory_overview(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
    show_reference_lines: bool = False,
) -> dict[str, str]:
    """Figure T1: Whole-MT Trajectory Overview with merged per-interface event timeline
    (duration bars + onset CI whiskers + optional de novo closure row), unified (L)/(R)
    legends on all 4 panels, and direct in-plot threshold & reference-window labels."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    win = _smoothing_window(t, 40)
    t_lo = float(t[0]) if len(t) else 0.0
    t_hi = float(t[-1]) if len(t) else 1.0
    t_span = max(1e-6, t_hi - t_lo)
    dt_med = float(np.median(np.diff(t))) if len(t) > 1 else 0.5
    min_bar_w = max(dt_med, 0.008 * t_span)

    def _series(key: str) -> np.ndarray:
        return np.array(
            [float(fr.summary_card[key]) if fr.summary_card.get(key) is not None else np.nan for fr in result.frame_results],
            dtype=np.float64,
        )

    # 1. Group lateral events by entity_id (ordered by earliest t_onset_ns)
    raw_events = sorted(result.lateral_events, key=lambda ev: (ev.t_onset_ns, ev.entity_id))
    grouped_map: dict[str, list] = {}
    for ev in raw_events:
        grouped_map.setdefault(ev.entity_id, []).append(ev)
    merged_lat_rows: list[tuple[str, list]] = sorted(
        grouped_map.items(),
        key=lambda item: (item[1][0].t_onset_ns, item[0]),
    )

    # 2. Extract optional active de novo cross-gap closure rows across trajectory
    closure_rows = _extract_active_closure_spans(result.frame_results, t)

    n_lat_rows = len(merged_lat_rows)
    n_cls_rows = len(closure_rows)
    n_strip_rows = n_lat_rows + n_cls_rows
    has_strip = n_strip_rows > 0

    strip_extra = (0.55 + 0.30 * n_strip_rows) if has_strip else 0.0
    fig_h = 8.45 + strip_extra
    fig = plt.figure(figsize=(9.8, fig_h), facecolor="white")

    if has_strip:
        strip_ratio = max(0.55, 0.24 * n_strip_rows + 0.28)
        gs = fig.add_gridspec(
            5, 1,
            height_ratios=[strip_ratio, 1.35, 1.35, 1.35, 1.35],
            left=0.115 if n_cls_rows else 0.095,
            right=0.905,
            top=0.920,
            bottom=0.068,
            hspace=0.45,
        )
        event_ax = fig.add_subplot(gs[0, 0])
        axes = [fig.add_subplot(gs[i + 1, 0], sharex=event_ax) for i in range(4)]
    else:
        gs = fig.add_gridspec(
            4, 1,
            height_ratios=[1.35, 1.35, 1.35, 1.35],
            left=0.095,
            right=0.905,
            top=0.920,
            bottom=0.072,
            hspace=0.44,
        )
        event_ax = None
        axes = [fig.add_subplot(gs[0, 0])]
        for i in range(1, 4):
            axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0]))

    diag = result.ref_window_diagnostics

    # --- Top Event Timeline Strip (Merged per interface + Duration + Optional Closure; no Onset CI whisker) ---
    if event_ax is not None:
        if diag is not None:
            event_ax.axvspan(diag.ref_start_ns, diag.ref_end_ns, color="#e5e7eb", alpha=0.65, zorder=0)

        strip_labels: list[str] = []
        strip_styles: list[tuple[str, str]] = []  # (color, weight)

        for row_idx, (eid, ev_list) in enumerate(merged_lat_rows):
            is_seam = any(getattr(ev, "lattice_kind", "") == "Seam" for ev in ev_list)
            strip_labels.append(f"★ {eid}" if is_seam else eid)
            strip_styles.append(("#8a6100", "bold") if is_seam else ("#1f2328", "normal"))

            # Subtle horizontal row guide
            event_ax.axhline(row_idx, color="#eef2f6", lw=0.75, zorder=0)

            for ev in ev_list:
                t_on = float(ev.t_onset_ns)
                t_end = float(getattr(ev, "t_end_ns", t_on))
                if not np.isfinite(t_end) or t_end < t_on:
                    t_end = t_on
                bar_hi = max(t_end, min(t_hi, t_on + min_bar_w))
                # Clean solid coral/crimson duration bar [t_onset, t_end] (left edge = exact onset)
                event_ax.hlines(
                    row_idx, t_on, bar_hi,
                    color="#d94841", lw=6.4, alpha=0.88, capstyle="butt", zorder=3,
                )

        if n_lat_rows > 0 and n_cls_rows > 0:
            event_ax.axhline(n_lat_rows - 0.5, color="#94a3b8", ls="--", lw=0.85, zorder=2)

        for k_c, crow in enumerate(closure_rows):
            row_idx = n_lat_rows + k_c
            lbl = f"{crow['interface_id']} [Closure]" if lang == "en" else f"{crow['interface_id']} [闭合]"
            strip_labels.append(lbl)
            strip_styles.append(("#047857", "bold"))
            event_ax.axhline(row_idx, color="#eef2f6", lw=0.75, zorder=0)
            for s0, s1 in crow["spans"]:
                event_ax.hlines(
                    row_idx, s0, s1,
                    color="#059669", lw=6.4, alpha=0.90, capstyle="butt", zorder=3,
                )

        event_ax.set_yticks(range(n_strip_rows))
        event_ax.set_yticklabels(strip_labels, fontsize=8.0)
        for tlbl, (col, wt) in zip(event_ax.get_yticklabels(), strip_styles):
            tlbl.set_color(col)
            tlbl.set_fontweight(wt)
        event_ax.set_ylim(n_strip_rows - 0.5, -0.5)
        event_ax.spines[["left", "bottom"]].set_visible(False)
        event_ax.tick_params(left=False, bottom=False, labelbottom=False)

        if diag is not None:
            if lang == "en":
                strip_title = (
                    "Event timeline (BH-FDR q < 0.05 vs. Ref & de novo closure)"
                    if n_cls_rows
                    else "Lateral opening timeline (BH-FDR q < 0.05 vs. Ref)"
                )
            else:
                strip_title = (
                    "关键事件时间线（相对参考窗 BH-FDR q < 0.05 与新建闭合）"
                    if n_cls_rows
                    else "横向开裂事件时间线（相对参考窗 BH-FDR q < 0.05）"
                )
        else:
            if lang == "en":
                strip_title = (
                    "Event timeline (opening & de novo closure)"
                    if n_cls_rows
                    else "Lateral opening timeline"
                )
            else:
                strip_title = (
                    "关键事件时间线（横向开裂与新建闭合）"
                    if n_cls_rows
                    else "横向开裂事件时间线"
                )
        event_ax.set_title(strip_title, loc="left", fontsize=8.8, fontweight="bold", pad=16.0)

        # Inline event-strip legend right-aligned above the strip (clean Gantt-bar style)
        ev_handles = [
            Line2D([0], [0], color="#d94841", lw=5.6, solid_capstyle="butt",
                   label="Separated duration" if lang == "en" else "持续分离期"),
        ]
        if n_cls_rows:
            ev_handles.append(
                Line2D([0], [0], color="#059669", lw=5.6, solid_capstyle="butt",
                       label="De novo closure" if lang == "en" else "跨缺口闭合")
            )
        event_ax.legend(
            handles=ev_handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.04),
            ncol=len(ev_handles),
            frameon=False,
            fontsize=7.7,
            handlelength=1.45,
            columnspacing=1.1,
            handletextpad=0.45,
            borderaxespad=0.0,
        )

    # Background shading (reference window) & subtle vertical onset guides across all 4 panels
    earliest_lat_onsets = [ev_list[0].t_onset_ns for _, ev_list in merged_lat_rows]
    closure_onsets = [crow["first_onset_ns"] for crow in closure_rows]
    for idx_p, ax in enumerate(axes):
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1", alpha=0.55, zorder=0)
        if diag is not None:
            ax.axvspan(diag.ref_start_ns, diag.ref_end_ns, color="#e5e7eb", alpha=0.65, zorder=0)
        for t_on in earliest_lat_onsets:
            ax.axvline(t_on, ls="--", lw=0.70, color="#b13a33", alpha=0.32, zorder=1)
        for t_c in closure_onsets:
            ax.axvline(t_c, ls="--", lw=0.80, color="#059669", alpha=0.44, zorder=1)
        if idx_p < 3:
            ax.tick_params(labelbottom=False)

    # Direct in-plot reference window tag in Panel 1
    if diag is not None:
        ref_tag = (
            f"← Ref ({diag.ref_start_ns:.3g}–{diag.ref_end_ns:.3g} ns)"
            if lang == "en"
            else f"← 参考窗 ({diag.ref_start_ns:.3g}–{diag.ref_end_ns:.3g} ns)"
        )
        axes[0].text(
            diag.ref_end_ns + 0.010 * t_span,
            0.96,
            ref_tag,
            transform=axes[0].get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=7.4,
            color="#475569",
            bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.88, "pad": 1.4, "lw": 0.6},
            zorder=7,
        )

    def _unified_panel_legend(ax, handles):
        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.03),
            borderaxespad=0.0,
            frameon=False,
            ncol=len(handles),
            fontsize=8.0,
            handlelength=1.8,
            columnspacing=1.35,
            handletextpad=0.45,
        )

    # --- Panel 1: Global Q_lat (L) & Max Δd_perp (R) ---
    q_lat = _series("Q_lat_mean")
    max_dd = np.asarray(
        [
            max(
                (
                    float(im["delta_d_perp_max_nm"])
                    for im in (getattr(fr, "interface_metrics", None) or [])
                    if im.get("kind") != "open_boundary"
                    and im.get("delta_d_perp_max_nm") is not None
                    and np.isfinite(float(im["delta_d_perp_max_nm"]))
                ),
                default=0.0,
            )
            for fr in result.frame_results
        ],
        dtype=np.float64,
    )
    axes[0].plot(t, q_lat, color=OKABE_ITO[0], alpha=0.22, lw=0.75)
    l0_q, = axes[0].plot(
        t, _moving_average(q_lat, win), color=OKABE_ITO[0], lw=1.85,
        label="Q_lat mean (L)" if lang == "en" else "平均 Q_lat (左)",
    )
    axes[0].set_ylabel("Q_lat", color=OKABE_ITO[0], fontsize=9.0)
    axes[0].set_ylim(-0.05, 1.08)
    ax0r = axes[0].twinx()
    ax0r.spines["top"].set_visible(False)
    ax0r.plot(t, max_dd, color=OKABE_ITO[1], alpha=0.22, lw=0.75)
    l0_dd, = ax0r.plot(
        t, _moving_average(max_dd, win), color=OKABE_ITO[1], lw=1.55, ls="-.",
        label="Max Δd_perp (R)" if lang == "en" else "最大横向分离 Δd_perp (右)",
    )
    ax0r.set_ylabel("Max Δd_perp (nm)" if lang == "en" else "最大横向分离 (nm)", color=OKABE_ITO[1], fontsize=9.0)
    fin_dd = max_dd[np.isfinite(max_dd)]
    y_hi_dd = float(np.max(fin_dd)) if fin_dd.size else 0.0
    ymax_dd = max(1.5, 1.15 * y_hi_dd)
    ax0r.set_ylim(-0.05 * ymax_dd, ymax_dd)
    _unified_panel_legend(axes[0], [l0_q, l0_dd])

    # --- Panel 2: RMSD_ref (L) & Whole-Shaft Curvature |κ_shaft| (R) ---
    rmsd = _series("rmsd_ref_nm")
    ks = _series("kappa_shaft_mag_nm_inv")
    axes[1].plot(t, rmsd, color=OKABE_ITO[0], alpha=0.22, lw=0.75)
    l1_r, = axes[1].plot(
        t, _moving_average(rmsd, win), color=OKABE_ITO[0], lw=1.85,
        label="RMSD_ref (L)" if lang == "en" else "RMSD_ref (左)",
    )
    axes[1].set_ylabel("RMSD (nm)", color=OKABE_ITO[0], fontsize=9.0)
    ax1r = axes[1].twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.plot(t, ks, color=OKABE_ITO[2], alpha=0.22, lw=0.75)
    l1_ks, = ax1r.plot(
        t, _moving_average(ks, win), color=OKABE_ITO[2], lw=1.65,
        label="|κ_shaft| (R)" if lang == "en" else "|κ_shaft| 整管弯曲 (右)",
    )
    curv_unit = "|κ_shaft| (nm⁻¹)" if lang == "en" else r"整管曲率 |κ_shaft| ($\mathrm{nm}^{-1}$)"
    ax1r.set_ylabel(curv_unit, color=OKABE_ITO[2], fontsize=9.0)
    _unified_panel_legend(axes[1], [l1_r, l1_ks])

    # --- Panel 3: Cross-section Flattening e_Memet (single-axis, clean) ---
    emax = _series("e_memet_max")
    emean = _series("e_memet_mean")
    axes[2].plot(t, emax, color=OKABE_ITO[1], alpha=0.22, lw=0.75)
    mode = result.frame_results[0].summary_card.get("slice_coordinate_mode", "")
    emax_lbl = (
        ("e_max (PTF)" if mode == "local_ptf" else "e_max")
        if lang == "en"
        else ("最大压扁度 e_max (PTF)" if mode == "local_ptf" else "最大压扁度 e_max")
    )
    l2_em, = axes[2].plot(t, _moving_average(emax, win), color=OKABE_ITO[1], lw=1.85, label=emax_lbl)
    l2_ea, = axes[2].plot(
        t, _moving_average(emean, win), color=OKABE_ITO[4], lw=1.45, ls="--",
        label="e_mean" if lang == "en" else "平均压扁度 e_mean",
    )
    obs_e = emax[np.isfinite(emax)]
    e_bot = min(0.0, float(np.nanmin(emean)) - 0.005) if np.any(np.isfinite(emean)) else 0.0
    if show_reference_lines:
        axes[2].axhline(0.15, ls=":", lw=0.95, color="#64748b", zorder=2)
        axes[2].axhline(2.0 / 9.0, ls="--", lw=1.0, color="#b91c1c", zorder=2)
        e_top = max(0.258, float(obs_e.max()) * 1.14) if obs_e.size else 0.258
        axes[2].text(
            0.992, 0.15 + 0.004,
            "0.15 (moderate)" if lang == "en" else "0.15 中度压扁",
            transform=axes[2].get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.2, color="#475569",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
            zorder=6,
        )
        axes[2].text(
            0.992, 2.0 / 9.0 + 0.004,
            "0.222 (Brazier)" if lang == "en" else "0.222 屈曲临界",
            transform=axes[2].get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.2, fontweight="bold", color="#b91c1c",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.6},
            zorder=6,
        )
    else:
        e_top = max(0.05, float(obs_e.max()) * 1.15) if obs_e.size else 0.20
    axes[2].set_ylim(e_bot, e_top)
    axes[2].set_ylabel("e_Memet", color="#222222", fontsize=9.0)
    _unified_panel_legend(axes[2], [l2_em, l2_ea])

    # --- Panel 4: Tip Angle (unified pink family; optional reference lines & flaring %) ---
    tip_max = _series("theta_tip_max_deg")
    tip_mean = _series("theta_tip_mean_deg")
    axes[3].plot(t, tip_max, color=OKABE_ITO[3], alpha=0.22, lw=0.75)
    tip_max_lbl = (
        ("θ_tip max (L)" if show_reference_lines else "θ_tip max")
        if lang == "en"
        else ("最大末端倾角 θ_tip max (左)" if show_reference_lines else "最大末端倾角 θ_tip max")
    )
    tip_mean_lbl = (
        ("θ_tip mean (L)" if show_reference_lines else "θ_tip mean")
        if lang == "en"
        else ("平均末端倾角 θ_tip mean (左)" if show_reference_lines else "平均末端倾角 θ_tip mean")
    )
    l3_tm, = axes[3].plot(t, _moving_average(tip_max, win), color=OKABE_ITO[3], lw=1.85, label=tip_max_lbl)
    l3_ta, = axes[3].plot(
        t, _moving_average(tip_mean, win), color=OKABE_ITO[3], lw=1.45, ls="--", alpha=0.88,
        label=tip_mean_lbl,
    )
    obs_tip = tip_max[np.isfinite(tip_max)]
    tip_bot = min(-0.5, float(np.nanmin(tip_mean)) - 1.0) if np.any(np.isfinite(tip_mean)) else 0.0
    axes[3].set_ylabel("Tip Angle (°)" if lang == "en" else "末端倾角 (°)", color=OKABE_ITO[3], fontsize=9.0)
    axes[3].set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=9.2)

    right_pct_axes: list[tuple] = []
    if show_reference_lines:
        fflare = _series("f_flare") * 100.0
        axes[3].axhline(12.0, ls=":", lw=0.95, color="#64748b", zorder=2)
        axes[3].axhline(20.0, ls="--", lw=1.0, color="#b91c1c", zorder=2)
        tip_top = max(24.5, float(obs_tip.max()) * 1.15) if obs_tip.size else 24.5
        axes[3].text(
            0.992, 12.0 + 0.45,
            "12° (onset)" if lang == "en" else "12° 起始外翻",
            transform=axes[3].get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.2, color="#475569",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
            zorder=6,
        )
        axes[3].text(
            0.992, 20.0 + 0.45,
            "20° (strong)" if lang == "en" else "20° 显著外翻",
            transform=axes[3].get_yaxis_transform(), ha="right", va="bottom",
            fontsize=7.2, fontweight="bold", color="#b91c1c",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.6},
            zorder=6,
        )
        ax3r = axes[3].twinx()
        ax3r.spines["top"].set_visible(False)
        l3_ff, = ax3r.plot(
            t, _moving_average(fflare, win), color=OKABE_ITO[2], lw=1.45,
            label="Flaring PFs % (R)" if lang == "en" else "外翻原丝比例 % (右)",
        )
        ax3r.set_ylabel("Flaring PFs (%)" if lang == "en" else "外翻原丝 (%)", color=OKABE_ITO[2], fontsize=9.0)
        _unified_panel_legend(axes[3], [l3_tm, l3_ta, l3_ff])
        right_pct_axes.append((ax3r, fflare))
    else:
        tip_top = max(5.0, float(obs_tip.max()) * 1.15) if obs_tip.size else 15.0
        _unified_panel_legend(axes[3], [l3_tm, l3_ta])
    axes[3].set_ylim(tip_bot, tip_top)

    for axis, values in right_pct_axes:
        observed = values[np.isfinite(values)]
        axis.set_ylim(0, min(100.0, max(1.0, 1.15 * observed.max())) if observed.size else 1.0)

    x_pad = max(0.5, 0.015 * t_span)
    axes[0].set_xlim(t_lo - x_pad, t_hi + x_pad)

    title = "T1  Whole-microtubule trajectory overview" if lang == "en" else "T1  微管整体动力学演化总览"
    fig.suptitle(title, fontsize=11.2, fontweight="bold", y=0.976)

    if diag is not None:
        foot_note = (
            f"Gray shading = reference window ({diag.ref_start_ns:.3g}–{diag.ref_end_ns:.3g} ns)   ·   "
            f"Faint curves = raw frames, bold curves = smoothed trend   ·   (L)/(R) = left/right y-axis"
            if lang == "en"
            else f"灰色阴影 = 参考时间窗 ({diag.ref_start_ns:.3g}–{diag.ref_end_ns:.3g} ns)   ·   "
                 f"浅色细线 = 原始帧，粗线 = 平滑趋势   ·   (左)/(右) = 对应纵轴"
        )
    else:
        foot_note = (
            "Faint curves = raw frames, bold curves = smoothed trend   ·   (L)/(R) = left/right y-axis"
            if lang == "en"
            else "浅色细线 = 原始帧，粗线 = 平滑趋势   ·   (左)/(右) = 对应纵轴"
        )
    fig.text(0.50, 0.014, foot_note, ha="center", va="bottom", fontsize=7.6, color="#475569")

    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_t2_interface_kymograph(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T2: Interface x Time Dual Kymograph (Delta d_perp max & Q_lat min, Seam row 0)
    with same-pair separation outlines, quantitative peak bars, and linked de novo cross-gap closure strip."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    ordered = _ordered_interfaces_seam_top(result.frame_results[0].interface_metrics)
    ids = [im["interface_id"] for im in ordered]
    n_if, n_f = len(ids), len(t)

    mat_dd = np.full((n_if, n_f), np.nan, dtype=np.float64)
    mat_q = np.full((n_if, n_f), np.nan, dtype=np.float64)
    mat_sep = np.zeros((n_if, n_f), dtype=bool)
    labels: list[str] = []
    seam_rows: set[int] = set()
    open_rows: set[int] = set()
    for r, im0 in enumerate(ordered):
        lbl = im0["interface_id"]
        if im0.get("lattice_kind") == "Seam":
            lbl = f"★ {lbl}"
            seam_rows.add(r)
        elif im0.get("kind") == "open_boundary":
            lbl = f"{lbl} [Open]" if lang == "en" else f"{lbl} [开放]"
            open_rows.add(r)
        labels.append(lbl)
    id_to_r = {iid: r for r, iid in enumerate(ids)}

    for c, fr in enumerate(result.frame_results):
        for im in fr.interface_metrics:
            r = id_to_r[im["interface_id"]]
            if im.get("kind") == "open_boundary":
                mat_dd[r, c] = im["open_chord_delta_nm"]
            else:
                mat_dd[r, c] = im["delta_d_perp_max_nm"]
                mat_q[r, c] = im["Q_lat_min"]
                n_sep_pairs = int(im.get("n_separated_pairs", im.get("n_pairs_separated", 0)) or 0)
                if n_sep_pairs > 0:
                    mat_sep[r, c] = True

    # Collect active/tracked de novo cross-gap closure boundaries across frames
    cls_meta: dict[str, dict] = {}
    for fr in result.frame_results:
        for cm in (getattr(fr, "closure_metrics", None) or []):
            cid = str(cm.get("interface_id", ""))
            if not cid:
                continue
            entry = cls_meta.setdefault(
                cid,
                {
                    "source_kind": str(cm.get("source_kind", "")),
                    "any_contacts": False,
                },
            )
            if int(cm.get("n_closure_contacts", 0) or 0) > 0:
                entry["any_contacts"] = True

    cls_ids = [
        cid for cid, meta in cls_meta.items()
        if meta["source_kind"] == "truncated_pf" or meta["any_contacts"]
    ]
    n_cls = len(cls_ids)
    has_closure = n_cls > 0

    mat_w_open = np.full((n_cls, n_f), np.nan, dtype=np.float64)
    mat_c_new = np.full((n_cls, n_f), np.nan, dtype=np.float64)
    if has_closure:
        cid_to_r = {cid: r for r, cid in enumerate(cls_ids)}
        for c, fr in enumerate(result.frame_results):
            for cm in (getattr(fr, "closure_metrics", None) or []):
                cid = str(cm.get("interface_id", ""))
                if cid in cid_to_r:
                    rc = cid_to_r[cid]
                    w_val = cm.get("min_gap_d_perp_nm", float("nan"))
                    c_val = cm.get("c_new_max", float("nan"))
                    mat_w_open[rc, c] = float(w_val) if w_val is not None else np.nan
                    mat_c_new[rc, c] = float(c_val) if c_val is not None else np.nan

    # Layout via explicit GridSpec for generous spacing and exact time-axis alignment
    width_ratios = [1.0, 0.022, 0.032, 0.130, 1.0, 0.022, 0.032, 0.120, 0.39]
    if has_closure:
        fig_h = 6.55 + 0.38 * max(0, n_cls - 1)
        main_h = max(3.6, 0.31 * max(n_if, 1))
        height_ratios = [main_h, 0.68, 0.50 * n_cls, 0.68, 0.16]
        fig = plt.figure(figsize=(11.4, fig_h))
        gs = fig.add_gridspec(
            5, 9,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            left=0.145, right=0.975, top=0.878, bottom=0.105,
            wspace=0.0, hspace=0.0,
        )
    else:
        fig = plt.figure(figsize=(11.4, 5.05))
        gs = fig.add_gridspec(
            1, 9,
            width_ratios=width_ratios,
            left=0.120, right=0.975, top=0.855, bottom=0.165,
            wspace=0.0, hspace=0.0,
        )

    ax1 = fig.add_subplot(gs[0, 0])
    cax1 = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4], sharex=ax1)
    cax2 = fig.add_subplot(gs[0, 6])
    ax3 = fig.add_subplot(gs[0, 8])

    # Panel 1 (Left): Max Δd_perp (nm)
    cmap1 = plt.get_cmap("YlOrRd").copy()
    cmap1.set_bad(color="#EBEBEB")
    im1 = _time_heatmap(ax1, t, mat_dd, cmap1, Normalize(0.0, 2.0))
    ax1.set_yticks(range(n_if))
    ax1.set_yticklabels(labels, fontsize=8.0)
    for r, tick_lbl in enumerate(ax1.get_yticklabels()):
        if r in seam_rows:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#8a5a00")
        elif r in open_rows:
            tick_lbl.set_color("#475569")
            tick_lbl.set_fontstyle("italic")
    has_open = bool(open_rows)
    ax1.set_title(
        ("Max Δd_perp / open Δchord (nm)" if has_open else "Max Δd_perp (nm)")
        if lang == "en"
        else ("最大横向伸长 Δd_perp / 开放弦长 (nm)" if has_open else "最大横向伸长 Δd_perp (nm)"),
        fontsize=9.6, fontweight="bold", pad=8, color="#1e293b",
    )
    cb1 = fig.colorbar(im1, cax=cax1, extend="both")
    cb1.ax.tick_params(labelsize=7.6)
    cb1.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])

    # Panel 2 (Middle): Min Q_lat + crisp cyan outlines around same-pair separated spans
    cmap2 = plt.get_cmap("magma").copy()
    cmap2.set_bad(color="#EBEBEB")
    im2 = _time_heatmap(ax2, t, mat_q, cmap2, Normalize(0.0, 1.0))
    ax2.set_yticks(range(n_if))
    ax2.set_yticklabels([])
    ax2.set_title(
        "Min Q_lat" if lang == "en" else "最小接触保留率 Min Q_lat",
        fontsize=9.6, fontweight="bold", pad=8, color="#1e293b",
    )
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.ax.tick_params(labelsize=7.6)
    cb2.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])

    edges = _time_cell_edges(t)
    for r in range(n_if):
        row_mask = mat_sep[r]
        if not np.any(row_mask):
            continue
        padded = np.r_[False, row_mask, False]
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for c0, c1 in zip(starts, ends):
            x0 = float(edges[c0])
            x1 = float(edges[c1])
            ax2.add_patch(
                Rectangle(
                    (x0, r - 0.46),
                    max(x1 - x0, 1e-9),
                    0.92,
                    facecolor="none",
                    edgecolor="#00e5ff",
                    linewidth=1.35,
                    zorder=5,
                )
            )

    # Subtle row separator gridlines + Seam row divider across main panels
    for ax_m in (ax1, ax2):
        for y_sep in range(n_if - 1):
            ax_m.axhline(y_sep + 0.5, color="#ffffff", lw=0.45, alpha=0.22, zorder=3)
        if 0 in seam_rows and n_if > 1:
            ax_m.axhline(0.5, color="#b45309", lw=0.9, ls="--", alpha=0.72, zorder=4)
        ax_m.tick_params(axis="x", labelsize=8.0)

    # Panel 3 (Right): Quantitative Peak Δd_perp bar chart
    peaks: list[tuple[int, float, bool]] = []
    for r in range(n_if):
        row_vals = mat_dd[r]
        finite = row_vals[np.isfinite(row_vals)]
        if finite.size:
            peaks.append((r, float(np.max(finite)), bool(np.any(mat_sep[r]))))
    max_peak = max((h for _, h, _ in peaks), default=1.0)
    xlim_max = max(max_peak, 1.0) * 1.32
    for r, h, is_sep in peaks:
        if is_sep:
            bar_color, edge_color = "#d55e00", "#a63e00"
            txt_color, txt_weight = "#b33c00", "bold"
        elif r in open_rows:
            bar_color, edge_color = "#94a3b8", "#64748b"
            txt_color, txt_weight = "#475569", "normal"
        else:
            bar_color, edge_color = "#cbd5e1", "#94a3b8"
            txt_color, txt_weight = "#475569", "normal"
        ax3.barh(r, max(h, 0.0), color=bar_color, edgecolor=edge_color, linewidth=0.55, height=0.68, zorder=3)
        ax3.text(
            max(h, 0.0) + 0.025 * xlim_max,
            r,
            f"{h:.2f}",
            va="center",
            ha="left",
            fontsize=7.4,
            fontweight=txt_weight,
            color=txt_color,
        )
    ax3.set_xlim(0.0, xlim_max)
    ax3.set_ylim(max(n_if, 1) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.45, color="#94a3b8", zorder=0)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_color("#cbd5e1")
    ax3.tick_params(axis="x", labelsize=7.6)
    if not has_closure:
        ax3.set_xlabel("nm", fontsize=8.4)
    ax3.set_title("Peak (nm)" if lang == "en" else "峰值 (nm)", fontsize=9.6, fontweight="bold", pad=8, color="#1e293b")
    if 0 in seam_rows and n_if > 1:
        ax3.axhline(0.5, color="#b45309", lw=0.85, ls="--", alpha=0.55, zorder=2)

    if has_closure:
        # Hide main heatmap x-tick labels; shared physical time axis lives on the linked bottom closure strip
        ax1.tick_params(axis="x", labelbottom=False)
        ax2.tick_params(axis="x", labelbottom=False)

        ax_w = fig.add_subplot(gs[2, 0], sharex=ax1)
        ax_c = fig.add_subplot(gs[2, 4], sharex=ax2)
        ax_cp = fig.add_subplot(gs[2, 8])
        cax_w = fig.add_subplot(gs[4, 0])
        cax_c = fig.add_subplot(gs[4, 4])

        cls_labels = [f"{cid} [Closure]" if lang == "en" else f"{cid} [闭合]" for cid in cls_ids]

        # Left closure panel: Min cross-gap width W_open (nm)
        cmap_w = plt.get_cmap("GnBu_r").copy()
        cmap_w.set_bad(color="#f1f5f9")
        im_w = _time_heatmap(ax_w, t, mat_w_open, cmap_w, Normalize(5.0, 11.5))
        ax_w.set_yticks(range(n_cls))
        ax_w.set_yticklabels(cls_labels, fontsize=8.1, fontweight="bold", color="#047857")
        ax_w.tick_params(axis="x", labelsize=8.0)
        ax_w.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8, labelpad=3)
        ax_w.set_title(
            "Min cross-gap width W_open (nm)" if lang == "en" else "跨缺口最小宽度 W_open (nm)",
            loc="left", fontsize=8.8, fontweight="bold", color="#047857", pad=5,
        )
        for sp in ax_w.spines.values():
            sp.set_edgecolor("#047857")
            sp.set_linewidth(0.85)
        cb_w = fig.colorbar(im_w, cax=cax_w, orientation="horizontal", extend="both")
        cb_w.set_ticks([5.0, 7.0, 9.0, 11.0])
        cb_w.ax.tick_params(labelsize=7.3, pad=1.5)
        cb_w.set_label(
            "W_open (nm)  [darker = tighter closure]" if lang == "en" else "W_open (nm) [越深越闭合]",
            fontsize=7.4, color="#334155", labelpad=2,
        )

        # Middle closure panel: Max C_new(t) = rho_new / rho_ref
        cmap_c = CLOSURE_CMAP.copy()
        cmap_c.set_bad(color="#f1f5f9")
        im_c = _time_heatmap(ax_c, t, mat_c_new, cmap_c, Normalize(0.0, 1.0))
        ax_c.set_yticks(range(n_cls))
        ax_c.set_yticklabels([])
        ax_c.tick_params(axis="x", labelsize=8.0)
        ax_c.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8, labelpad=3)
        ax_c.set_title(
            "De novo closure C_new(t) = ρ_new / ρ_ref" if lang == "en" else "新生跨缺口闭合度 C_new(t) = ρ_new / ρ_ref",
            loc="left", fontsize=8.8, fontweight="bold", color="#047857", pad=5,
        )
        for sp in ax_c.spines.values():
            sp.set_edgecolor("#047857")
            sp.set_linewidth(0.85)
        cb_c = fig.colorbar(im_c, cax=cax_c, orientation="horizontal", extend="max")
        cb_c.set_ticks([0.0, 0.25, 0.50, 0.75, 1.0])
        cb_c.ax.tick_params(labelsize=7.3, pad=1.5)
        cb_c.set_label(
            "C_new  [0 = open, 1 = native-like]" if lang == "en" else "C_new [0 = 敞开, 1 = 达原生密度]",
            fontsize=7.4, color="#334155", labelpad=2,
        )

        # Right closure panel: Emerald peak C_new bar chart
        c_peaks: list[tuple[int, float]] = []
        for r in range(n_cls):
            fin = mat_c_new[r][np.isfinite(mat_c_new[r])]
            c_peaks.append((r, float(np.max(fin)) if fin.size else 0.0))
        max_cp = max((v for _, v in c_peaks), default=1.0)
        cp_xlim = max(1.0, max_cp) * 1.32
        for r, val in c_peaks:
            ax_cp.barh(r, max(val, 0.0), color="#059669", edgecolor="#047857", linewidth=0.65, height=0.56, zorder=3)
            ax_cp.text(
                max(val, 0.0) + 0.025 * cp_xlim,
                r,
                f"{val:.2f}",
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color="#047857",
            )
        ax_cp.set_xlim(0.0, cp_xlim)
        ax_cp.set_ylim(n_cls - 0.5, -0.5)
        ax_cp.set_yticks([])
        ax_cp.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.45, color="#94a3b8", zorder=0)
        ax_cp.set_axisbelow(True)
        ax_cp.spines["top"].set_visible(False)
        ax_cp.spines["right"].set_visible(False)
        ax_cp.spines["left"].set_color("#a7f3d0")
        ax_cp.tick_params(axis="x", labelsize=7.6)
        ax_cp.set_xlabel("C_new", fontsize=8.4, labelpad=3)
        ax_cp.set_title("Peak C_new" if lang == "en" else "峰值 C_new", fontsize=8.8, fontweight="bold", color="#047857", pad=5)
    else:
        ax1.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8)
        ax2.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8)

    fig.suptitle(
        "T2  Interface lateral separation & contact retention kymograph"
        if lang == "en"
        else "T2  界面横向分离与接触保留时空图",
        x=0.025, y=0.962, ha="left", fontsize=11.4, fontweight="bold", color="#0f172a",
    )
    foot_txt = (
        "Source timestamps  ·  Cyan outline = same-pair separated (Δd_perp & Q_lat)  ·  Vermilion bar = reached separation"
        if lang == "en"
        else "横轴使用源时间  ·  青色框 = 同一单体对同时满足横向分离与接触丢失  ·  朱红柱 = 发生分离界面"
    )
    fig.text(0.50, 0.015 if has_closure else 0.026, foot_txt, ha="center", va="bottom", fontsize=7.6, color="#475569")

    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


def plot_t3_pf_kymograph(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T3: Protofilament x Time Dual Kymograph (Plus-end flaring θ_tip & radial shift ΔR_plus)
    with bidirectional Final θ_tip bar chart and missing/truncated-PF masking."""
    _configure_style(lang)
    t = np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64)
    n_f = len(t)

    # Identify missing PFs, +end-truncated PFs, and canonical Seam flanking PFs
    topo = getattr(result, "topology", None)
    rep = getattr(topo, "integrity_report", None)
    missing_pf_ids: set[int] = {int(pid) for pid in (getattr(rep, "missing_pf_ids", None) or [])}
    missing_plus_pf_ids: set[int] = set()
    for tp in (getattr(rep, "truncated_protofilaments", None) or []):
        m_end = tp.get("missing_end") if isinstance(tp, dict) else getattr(tp, "missing_end", None)
        pid_tp = tp.get("pf_id") if isinstance(tp, dict) else getattr(tp, "pf_id", None)
        if pid_tp is not None and m_end in ("plus", "both"):
            missing_plus_pf_ids.add(int(pid_tp))

    seam_flank_pfs: set[int] = set()
    for im0 in (getattr(result.frame_results[0], "interface_metrics", None) or []):
        if im0.get("lattice_kind") == "Seam":
            if im0.get("pf_i") is not None:
                seam_flank_pfs.add(int(im0["pf_i"]))
            if im0.get("pf_j") is not None:
                seam_flank_pfs.add(int(im0["pf_j"]))

    obs_pf_ids = [int(pm["pf_id"]) for pm in result.frame_results[0].pf_metrics]
    pf_ids = sorted(set(obs_pf_ids) | missing_pf_ids)
    n_pf = len(pf_ids)
    id_to_r = {pid: r for r, pid in enumerate(pf_ids)}
    masked_pf_ids = missing_pf_ids | missing_plus_pf_ids

    # Fallback reference radius for ΔR_plus when frame 0 lacks radius_plus_end_nm
    fallback_r = float("nan")
    for attr in ("user_baseline", "baseline"):
        bl = getattr(result, attr, None)
        if bl is not None and getattr(bl, "radius_nm", None) is not None:
            fallback_r = float(bl.radius_nm)
            break
    if not np.isfinite(fallback_r) and topo is not None and getattr(topo, "ref_radius_nm", None) is not None:
        fallback_r = float(topo.ref_radius_nm)

    r_plus_ref: dict[int, float] = {}
    for pm0 in result.frame_results[0].pf_metrics:
        pid = int(pm0["pf_id"])
        r0 = pm0.get("radius_plus_end_nm", float("nan"))
        r0_f = float(r0) if r0 is not None else float("nan")
        r_plus_ref[pid] = r0_f if np.isfinite(r0_f) else fallback_r

    mat_tip = np.full((n_pf, n_f), np.nan, dtype=np.float64)
    mat_dr = np.full((n_pf, n_f), np.nan, dtype=np.float64)
    for c, fr in enumerate(result.frame_results):
        for pm in fr.pf_metrics:
            pid = int(pm["pf_id"])
            if pid not in id_to_r or pid in masked_pf_ids:
                continue
            r = id_to_r[pid]
            tip_val = pm.get("theta_tip_deg", pm.get("theta_rad_deg", float("nan")))
            if tip_val is not None:
                mat_tip[r, c] = float(tip_val)
            r_now = pm.get("radius_plus_end_nm", float("nan"))
            r_ref = r_plus_ref.get(pid, fallback_r)
            if r_now is not None and np.isfinite(float(r_now)) and np.isfinite(r_ref):
                mat_dr[r, c] = float(r_now) - r_ref

    # Explicit 9-column GridSpec harmonized with Figure T2
    width_ratios = [1.0, 0.022, 0.032, 0.130, 1.0, 0.022, 0.032, 0.115, 0.44]
    fig = plt.figure(figsize=(11.4, 5.05))
    gs = fig.add_gridspec(
        1, 9,
        width_ratios=width_ratios,
        left=0.095, right=0.975, top=0.855, bottom=0.165,
        wspace=0.0, hspace=0.0,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    cax1 = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4], sharex=ax1)
    cax2 = fig.add_subplot(gs[0, 6])
    ax3 = fig.add_subplot(gs[0, 8])

    # Panel 1 (Left): Plus-end flaring θ_tip(t) (deg)
    finite_tip = np.abs(mat_tip[np.isfinite(mat_tip)])
    vmax_t = (
        max(15.0, float(np.ceil(np.percentile(finite_tip, 99) / 5.0) * 5.0))
        if finite_tip.size
        else 20.0
    )
    cmap1 = plt.get_cmap("RdBu_r").copy()
    cmap1.set_bad(color="#EBEBEB")
    im1 = _time_heatmap(ax1, t, mat_tip, cmap1, TwoSlopeNorm(vmin=-vmax_t, vcenter=0.0, vmax=vmax_t))
    labels = [f"★ PF{pid:02d}" if pid in seam_flank_pfs else f"PF{pid:02d}" for pid in pf_ids]
    ax1.set_yticks(range(n_pf))
    ax1.set_yticklabels(labels, fontsize=8.1)
    for r, (pid, tick_lbl) in enumerate(zip(pf_ids, ax1.get_yticklabels())):
        if pid in masked_pf_ids:
            tick_lbl.set_fontstyle("italic")
            tick_lbl.set_color("#9a7b4f" if pid in seam_flank_pfs else "#64748b")
        elif pid in seam_flank_pfs:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#8a5a00")
        else:
            tick_lbl.set_color("#1e293b")
    ax1.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8)
    ax1.set_title(
        "Plus-end flaring θ_tip (deg)" if lang == "en" else "正端外翻角 θ_tip (°)",
        fontsize=9.6, fontweight="bold", pad=8, color="#1e293b",
    )
    cb1 = fig.colorbar(im1, cax=cax1, extend="both")
    cb1.set_ticks([-vmax_t, -0.5 * vmax_t, 0.0, 0.5 * vmax_t, vmax_t])
    cb1.ax.tick_params(labelsize=7.6)

    # Panel 2 (Middle): Plus-end radial shift ΔR_plus(t) (nm)
    finite_dr = np.abs(mat_dr[np.isfinite(mat_dr)])
    vmax_r = (
        max(3.0, float(np.ceil(np.percentile(finite_dr, 99))))
        if finite_dr.size
        else 4.0
    )
    cmap2 = plt.get_cmap("RdBu_r").copy()
    cmap2.set_bad(color="#EBEBEB")
    im2 = _time_heatmap(ax2, t, mat_dr, cmap2, TwoSlopeNorm(vmin=-vmax_r, vcenter=0.0, vmax=vmax_r))
    ax2.set_yticks(range(n_pf))
    ax2.set_yticklabels([])
    ax2.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8)
    ax2.set_title(
        "Plus-end radial shift ΔR_plus (nm)" if lang == "en" else "正端径向位移 ΔR_plus (nm)",
        fontsize=9.6, fontweight="bold", pad=8, color="#1e293b",
    )
    cb2 = fig.colorbar(im2, cax=cax2, extend="both")
    cb2.set_ticks([-vmax_r, -0.5 * vmax_r, 0.0, 0.5 * vmax_r, vmax_r])
    cb2.ax.tick_params(labelsize=7.6)

    # Subtle row separator gridlines + hatched masking for missing / +end-truncated PFs
    edges = _time_cell_edges(t)
    x0_all, x1_all = float(edges[0]), float(edges[-1])
    for ax_m in (ax1, ax2):
        for y_sep in range(n_pf - 1):
            ax_m.axhline(y_sep + 0.5, color="#ffffff", lw=0.45, alpha=0.25, zorder=3)
        ax_m.tick_params(axis="x", labelsize=8.0)
        for r, pid in enumerate(pf_ids):
            if pid not in masked_pf_ids:
                continue
            ax_m.add_patch(
                Rectangle(
                    (x0_all, r - 0.48),
                    max(x1_all - x0_all, 1e-9),
                    0.96,
                    facecolor="#f1f5f9",
                    edgecolor="#cbd5e1",
                    hatch="////",
                    linewidth=0.45,
                    zorder=4,
                )
            )
            if pid in missing_pf_ids:
                mask_lbl = "missing PF" if lang == "en" else "原丝缺失"
            else:
                mask_lbl = "missing +end" if lang == "en" else "正端缺失"
            ax_m.text(
                0.5 * (x0_all + x1_all),
                r,
                mask_lbl,
                ha="center",
                va="center",
                fontsize=7.6,
                fontstyle="italic",
                color="#64748b",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.84, "pad": 1.2},
                zorder=5,
            )

    # Panel 3 (Right): Bidirectional Final θ_tip (deg) bar chart
    final_vals = mat_tip[:, -1] if n_f > 0 else np.full(n_pf, np.nan)
    fin_f = final_vals[np.isfinite(final_vals)]
    min_v = min(0.0, float(np.min(fin_f))) if fin_f.size else 0.0
    max_v = max(0.0, float(np.max(fin_f))) if fin_f.size else 15.0
    span = max(15.0, max_v - min_v)
    pad_left = max(5.5, 0.38 * span) if min_v < 0.0 else max(4.5, 0.22 * span)
    pad_right = max(6.5, 0.38 * span)
    xlim_lo, xlim_hi = min_v - pad_left, max_v + pad_right
    txt_offset = 0.028 * (xlim_hi - xlim_lo)

    ax3.axvline(0.0, color="#334155", linewidth=0.85, zorder=2)
    for r, val in enumerate(final_vals):
        if np.isfinite(val):
            val_disp = 0.0 if abs(val) < 0.05 else float(val)
            lbl_str = "0.0" if val_disp == 0.0 else f"{val_disp:+.1f}"
            if val >= 0.0:
                txt_color = "#9a3412" if val >= 10.0 else "#334155"
                txt_weight = "bold" if val >= 10.0 else "normal"
                ax3.barh(r, val, color="#d95319", edgecolor="#9a3412", linewidth=0.55, height=0.62, zorder=3)
                ax3.text(
                    val + txt_offset, r, lbl_str,
                    va="center", ha="left", fontsize=7.3, fontweight=txt_weight, color=txt_color,
                )
            else:
                txt_color = "#1e40af" if val <= -5.0 else "#334155"
                txt_weight = "bold" if val <= -5.0 else "normal"
                ax3.barh(r, val, color="#2563eb", edgecolor="#1e40af", linewidth=0.55, height=0.62, zorder=3)
                ax3.text(
                    val - txt_offset, r, lbl_str,
                    va="center", ha="right", fontsize=7.3, fontweight=txt_weight, color=txt_color,
                )
        else:
            ax3.text(
                0.0, r, "N/A",
                va="center", ha="center", fontsize=7.2, fontstyle="italic", color="#64748b",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.90, "pad": 1.0},
                zorder=4,
            )

    ax3.set_xlim(xlim_lo, xlim_hi)
    ax3.set_ylim(max(n_pf, 1) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax3.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.45, color="#94a3b8", zorder=0)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.tick_params(axis="x", labelsize=7.6)
    ax3.set_xlabel("deg" if lang == "en" else "度 (°)", fontsize=8.4)
    ax3.set_title(
        "Final θ_tip (deg)" if lang == "en" else "末态 θ_tip (°)",
        fontsize=9.6, fontweight="bold", pad=8, color="#1e293b",
    )

    fig.suptitle(
        "T3  Protofilament plus-end flaring & radial shift kymograph"
        if lang == "en"
        else "T3  原丝正端外翻与径向位移时空图",
        x=0.025, y=0.962, ha="left", fontsize=11.4, fontweight="bold", color="#0f172a",
    )
    foot_txt = (
        "Source timestamps  ·  ★ Seam flanks  ·  Red = outward flaring / expansion  ·  Blue = inward bending / collapse"
        if lang == "en"
        else "横轴使用源时间  ·  ★ 微管接缝两侧原丝  ·  红 = 向外外翻/扩张  ·  蓝 = 向内弯折/塌陷"
    )
    fig.text(0.50, 0.026, foot_txt, ha="center", va="bottom", fontsize=7.6, color="#475569")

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
    """Figure C1: 2x2 Multi-Run Structural Comparison focused on e_max and θ_tip max
    with ice-blue common window shading and aligned time-weighted mean ± within-run SD bars."""
    if not runs:
        raise ValueError("C1 requires at least one run.")
    _configure_style(lang)
    fig = plt.figure(figsize=(9.2, 6.4))
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.15, 1.0],
        left=0.095, right=0.965, top=0.815, bottom=0.145,
        wspace=0.28, hspace=0.40,
    )
    ax_e_ts = fig.add_subplot(gs[0, 0])
    ax_t_ts = fig.add_subplot(gs[0, 1])
    ax_e_bar = fig.add_subplot(gs[1, 0])
    ax_t_bar = fig.add_subplot(gs[1, 1])

    labels = [lbl for lbl, _ in runs]
    times = [np.array([fr.time_ns for fr in result.frame_results], dtype=np.float64) for _, result in runs]

    if time_window_ns is None:
        timed = [t for t in times if len(t) > 1] or times
        lower, end = max(float(t[0]) for t in timed), min(float(t[-1]) for t in timed)
        start = end - 0.2 * (end - lower) if lower <= end else lower
    else:
        start, end = float(time_window_ns[0]), float(time_window_ns[1])
        if not np.isfinite([start, end]).all() or start > end:
            raise ValueError("C1 comparison window must contain finite times in increasing order.")

    metric_specs = [
        {
            "key": "e_memet_max",
            "ts_ax": ax_e_ts,
            "bar_ax": ax_e_bar,
            "ts_title": "Cross-sectional flattening e_max(t)" if lang == "en" else "最大截面压扁率 e_max(t)",
            "ts_ylabel": "e_max (PTF)" if lang == "en" else "e_max",
            "bar_title": "Window mean e_max" if lang == "en" else "对比窗均值 e_max",
            "bar_ylabel": "e_max",
            "fmt": lambda m, s: f"{m:.3f} ± {s:.3f}",
            "min_top": 0.25,
            "force_zero_bottom": True,
        },
        {
            "key": "theta_tip_max_deg",
            "ts_ax": ax_t_ts,
            "bar_ax": ax_t_bar,
            "ts_title": "Plus-end outward flaring θ_tip max(t)" if lang == "en" else "最大正端外翻角 θ_tip max(t)",
            "ts_ylabel": "θ_tip max (deg)" if lang == "en" else "θ_tip max (°)",
            "bar_title": "Window mean θ_tip max (°)" if lang == "en" else "对比窗均值 θ_tip max (°)",
            "bar_ylabel": "θ_tip max (°)",
            "fmt": lambda m, s: f"{m:.1f} ± {s:.1f}",
            "min_top": 15.0,
            "force_zero_bottom": False,
        },
    ]

    leg_handles: list[Line2D] = []
    window_stats_by_key: dict[str, list[tuple[float, float]]] = {sp["key"]: [] for sp in metric_specs}
    all_ts_vals: dict[str, list[float]] = {sp["key"]: [] for sp in metric_specs}

    for idx, ((label, res), t) in enumerate(zip(runs, times)):
        col = OKABE_ITO[idx % len(OKABE_ITO)]
        ls = "-" if idx < len(OKABE_ITO) else "--"
        w = _smoothing_window(t, 30)
        leg_handles.append(Line2D([0], [0], color=col, ls=ls, lw=2.2, label=label))
        for sp in metric_specs:
            key = sp["key"]
            ts_ax = sp["ts_ax"]
            y = np.asarray(
                [fr.summary_card.get(key, np.nan) if fr.summary_card.get(key) is not None else np.nan for fr in res.frame_results],
                dtype=np.float64,
            )
            fin_y = y[np.isfinite(y)]
            if fin_y.size:
                all_ts_vals[key].extend(fin_y.tolist())
            if len(t) > 1:
                ts_ax.plot(t, y, color=col, ls=ls, lw=0.75, alpha=0.20, zorder=2)
                ts_ax.plot(t, _moving_average(y, w), color=col, ls=ls, lw=1.8, zorder=3)
            else:
                ts_ax.plot(t, y, color=col, ls=ls, lw=1.8, marker="o", ms=4.5, zorder=3)
            window_stats_by_key[key].append(_window_stats(t, y, start, end))

    # Style top-row time-series panels with ice-blue window band + badge
    win_badge = "Window" if lang == "en" else "对比窗"
    for sp in metric_specs:
        ax = sp["ts_ax"]
        vals = np.asarray(all_ts_vals[sp["key"]], dtype=np.float64)
        if vals.size:
            y_max_raw = float(np.max(vals))
            y_min_raw = float(np.min(vals))
            if sp["force_zero_bottom"]:
                y_lo = 0.0
                y_hi = max(sp["min_top"], 1.24 * y_max_raw)
            else:
                base_lo = min(0.0, y_min_raw)
                span_y = max(10.0, y_max_raw - base_lo)
                y_lo = base_lo - (0.08 * span_y if y_min_raw < 0.0 else 0.04 * span_y)
                y_hi = max(sp["min_top"], y_max_raw + 0.24 * span_y)
            ax.set_ylim(y_lo, y_hi)
        else:
            ax.set_ylim(0.0, sp["min_top"])

        if start < end:
            ax.axvspan(start, end, facecolor="#e0f2fe", alpha=0.65, edgecolor="none", zorder=0)
            ax.axvline(start, color="#0284c7", ls="--", lw=0.85, alpha=0.65, zorder=1)
            ax.text(
                0.5 * (start + end),
                0.965,
                win_badge,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.4,
                fontweight="bold",
                color="#0369a1",
                bbox={"facecolor": "#f0f9ff", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
                zorder=5,
            )
        ax.yaxis.grid(True, linestyle=":", linewidth=0.65, color="#cbd5e1", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8.0)
        ax.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=8.8)
        ax.set_ylabel(sp["ts_ylabel"], fontsize=9.0, color="#1e293b")
        ax.set_title(sp["ts_title"], fontsize=9.6, fontweight="bold", pad=8, color="#1e293b")

    # Style bottom-row aligned window-summary bar charts with explicit mean ± SD labels
    bar_w = min(0.52, 0.72 / max(1.0, len(runs) / 2.0))
    use_rot = (len(runs) > 3) or any(len(lbl) > 18 for lbl in labels)
    for sp in metric_specs:
        ax = sp["bar_ax"]
        stats_list = window_stats_by_key[sp["key"]]
        hi_vals = [m + (s if np.isfinite(s) and s > 0 else 0.0) for m, s in stats_list if np.isfinite(m)]
        lo_vals = [m - (s if np.isfinite(s) and s > 0 else 0.0) for m, s in stats_list if np.isfinite(m)]
        if hi_vals:
            y_lo = 0.0 if sp["force_zero_bottom"] else min(0.0, min(lo_vals) * 1.18)
            y_hi_raw = max(max(hi_vals), 0.05 if sp["force_zero_bottom"] else 5.0)
            y_hi = y_lo + (y_hi_raw - y_lo) * 1.26
        else:
            y_lo, y_hi = 0.0, sp["min_top"]
        ax.set_ylim(y_lo, y_hi)
        y_span = max(y_hi - y_lo, 1e-6)

        for i, (mean, sd) in enumerate(stats_list):
            if not np.isfinite(mean):
                ax.text(
                    i, 0.06, "N/A",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom",
                    fontsize=8.0, fontstyle="italic", color="#64748b",
                )
                continue
            sd_safe = float(sd) if (sd is not None and np.isfinite(sd) and sd > 0.0) else 0.0
            col = OKABE_ITO[i % len(OKABE_ITO)]
            ax.bar(
                i, mean,
                yerr=sd_safe if sd_safe > 0.0 else None,
                color=col, alpha=0.90, edgecolor="#1e293b", linewidth=0.6,
                width=bar_w,
                error_kw={"ecolor": "#1e293b", "elinewidth": 1.1, "capsize": 3.5, "capthick": 1.1},
                zorder=3,
            )
            lbl_val = sp["fmt"](mean, sd_safe)
            if mean >= 0.0:
                ax.text(
                    i, mean + sd_safe + 0.030 * y_span, lbl_val,
                    ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color="#1e293b",
                    zorder=5,
                )
            else:
                ax.text(
                    i, mean - sd_safe - 0.030 * y_span, lbl_val,
                    ha="center", va="top",
                    fontsize=8.0, fontweight="bold", color="#1e293b",
                    zorder=5,
                )

        ax.set_xlim(-0.55, len(runs) - 0.45)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.grid(True, linestyle=":", linewidth=0.65, color="#cbd5e1", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.0)
        ax.set_xticks(
            np.arange(len(runs)),
            labels,
            rotation=20 if use_rot else 0,
            ha="right" if use_rot else "center",
            fontsize=8.2,
        )
        ax.set_ylabel(sp["bar_ylabel"], fontsize=9.0, color="#1e293b")
        ax.set_title(sp["bar_title"], fontsize=9.6, fontweight="bold", pad=8, color="#1e293b")

    fig.suptitle(
        "C1  Multi-run structural comparison" if lang == "en" else "C1  多轨迹结构特征对比",
        x=0.025, y=0.962, ha="left", fontsize=11.4, fontweight="bold", color="#0f172a",
    )
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.915),
        frameon=False,
        ncol=min(4, len(runs)),
        fontsize=8.6,
        handlelength=2.2,
        columnspacing=1.5,
    )

    if lang == "en":
        note = (
            f"Common window: {start:.3g}–{end:.3g} ns  ·  Bars & error bars = time-weighted mean ± within-run temporal SD (single-run fluctuation)"
            if start <= end
            else "No common time window"
        )
    else:
        note = (
            f"共同对比窗: {start:.3g}–{end:.3g} ns  ·  柱高与误差棒 = 窗内时间加权均值 ± 轨迹内时间波动标准差"
            if start <= end
            else "无共同时间窗"
        )
    fig.text(0.50, 0.022, note, ha="center", va="bottom", fontsize=7.8, color="#475569")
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
