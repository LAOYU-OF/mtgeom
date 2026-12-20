"""Publication-grade plotting module for mtgeom (S1, S2, T1, T2, T3).

Standards:
- Dual export: 300 DPI PNG + editable vector PDF (or SVG) with TrueType font embedding.
- White background, no top/right spines, colorblind-safe colormaps (RdBu_r zero-centered,
  YlOrRd, reversed Q highlight, Okabe-Ito qualitative).
- Seam at 12 o'clock when visible (S1) and row 1 (S2/T2); unavailable measurements are gray.
- English default labels with optional `--lang zh` Chinese labels.
"""

from __future__ import annotations

import functools
from pathlib import Path
import sys
from typing import Literal, Optional, Sequence
import numpy as np

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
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


def _style_rc(lang: Literal["en", "zh"] = "en") -> dict:
    rc = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "axes.titlesize": 12.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    if lang == "zh":
        rc["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        rc["axes.unicode_minus"] = False
    else:
        rc["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    return rc


def _configure_style(lang: Literal["en", "zh"] = "en") -> None:
    plt.rcParams.update(_style_rc(lang))


def _with_plot_style(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_style_rc(kwargs.get("lang", "en"))):
            return func(*args, **kwargs)
    return wrapper


def _new_figure(*args, **kwargs) -> Figure:
    fig = Figure(*args, **kwargs)
    FigureCanvasAgg(fig)
    return fig


def _new_subplots(nrows: int = 1, ncols: int = 1, **kwargs):
    fig_kw = {}
    for key in ("figsize", "dpi", "facecolor", "edgecolor"):
        if key in kwargs:
            fig_kw[key] = kwargs.pop(key)
    fig = _new_figure(**fig_kw)
    axes = fig.subplots(nrows, ncols, **kwargs)
    return fig, axes


def _save_dual(fig, out_base: Path, vector_fmt: Literal["pdf", "svg"] = "pdf") -> dict[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    vec_path = out_base.with_suffix(f".{vector_fmt}")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(vec_path, bbox_inches="tight")
    fig.clear()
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


@_with_plot_style
def plot_s1_ring_map(
    result,
    out_base: Path,
    *,
    frame_position: int = -1,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure S1: 3-panel (Minus / Mid / Plus) cross-sections with Seam at 12 o'clock,
    local interface loss rate, absent/missing PF placeholders, and parameter key."""
    fr = result.frame_results[frame_position]
    all_local_ilr = [
        _get_ilr_pct(p, local=True)
        for im in fr.interface_metrics for p in im["pairs"]
    ]
    cr_map, cr_norm, cr_extend = _s1_ilr_scale(all_local_ilr)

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
    any_absent_pf = False
    any_na_local = False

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

    label_radius = max(1.0, float(global_extent)) * 1.18
    axis_limit = label_radius * 1.15

    fig_w = max(13.8, 4.85 * n_panels) if n_panels >= 2 else 11.4
    fig = _new_figure(figsize=(fig_w, 6.6), facecolor="white")
    outer = fig.add_gridspec(
        2, 1,
        height_ratios=[5.55, 1.12],
        left=0.052, right=0.985, top=0.875, bottom=0.025,
        hspace=0.17,
    )
    top_gs = outer[0].subgridspec(1, n_panels, wspace=0.11)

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
                    status = "open"
                    if im and im["kind"] != "open_boundary":
                        status = "local"
                        candidates = [p for p in im["pairs"] if p.get("axial_position_nm") is not None]
                        value = np.nan
                        if candidates and z_slice is not None:
                            pair = min(candidates, key=lambda p: abs(p["axial_position_nm"] - z_slice))
                            if abs(pair["axial_position_nm"] - z_slice) <= 1.5 * mon_rise:
                                value = _get_ilr_pct(pair, local=True)
                        if np.isfinite(value):
                            colors["local"] = cr_map(cr_norm(value))
                        else:
                            any_na_local = True
                            colors["local"] = "#b5bcc5"
                else:
                    cm = closure_by_pair.get(frozenset((p_id, q_id)))
                    status = "closure" if _is_slice_closed(cm, z_slice, mon_rise) else "open"
                used_states.add(status)
                pts_link = np.array([xy[p_id], xy[q_id]])
                link_ls = ":" if status == "open" else ("-." if status == "closure" else "-")
                link_lw = 2.8 if status in ("local", "closure") else 1.5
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
            ax.scatter([0.0], [r0], marker="*", s=84, color="#d49b00", edgecolors="#6e4e00", linewidths=0.5, zorder=6)
            seam_txt = "★ Seam" if lang == "en" else "★ 接缝"
            ax.text(
                0.0,
                0.73 * r0,
                seam_txt,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#8a5a00",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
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
        seam_flanks = {int(seam["pf_i"]), int(seam["pf_j"])} if seam else set()
        all_ring_xy = {**xy, **absent_xy}
        for pf_id, lbl_theta in _ring_label_angles(all_ring_xy):
            direction = np.array([np.cos(lbl_theta), np.sin(lbl_theta)])
            lx, ly = label_radius * direction
            is_abs = pf_id in absent_xy
            start = all_ring_xy[pf_id]
            end = label_radius * 0.87 * direction
            ax.annotate(
                "",
                end,
                xytext=start,
                zorder=3,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#b4bbc2" if is_abs else "#8d9297",
                    "lw": 0.75,
                    "ls": "--" if is_abs else "-",
                    "shrinkA": 2,
                    "shrinkB": 3,
                },
            )
            if is_abs:
                tag = "×" if pf_id in missing_whole else "*"
                ax.text(
                    lx, ly, f"PF{pf_id:02d}{tag}",
                    fontsize=9.2, style="italic", color="#64748b",
                    ha="center", va="center", zorder=6,
                )
            else:
                is_sf = pf_id in seam_flanks
                ax.text(
                    lx, ly, f"PF{pf_id:02d}",
                    fontsize=9.6,
                    fontweight="bold" if is_sf else "normal",
                    color="#8a5a00" if is_sf else "#1e293b",
                    ha="center", va="center", zorder=6,
                )

        ax.set(xlim=(-axis_limit, axis_limit), ylim=(-axis_limit, axis_limit), xlabel="x (nm)")
        ax.xaxis.label.set_fontsize(11.0)
        ax.tick_params(labelsize=9.8)
        if p_idx == 0:
            ax.set_ylabel("y (nm)", fontsize=11.0)
        else:
            ax.tick_params(labelleft=False)

        # Clean 2-line per-panel header: slice location + flattening metrics
        if z_slice is not None:
            role_short = pdata["role"].replace(" (− end)", "").replace(" (+ end)", "").replace(" (Mid)", "")
            head_l1 = f"{role_short}  (z = {z_slice:+.1f} nm)"
        else:
            head_l1 = pdata["role"]

        if section and section["valid_ellipse"] and np.isfinite(section["e_memet"]) and np.isfinite(section["eta"]):
            head_l2 = f"$e$ = {section['e_memet']:.3f},  $\\eta$ = {section['eta']:.2f}"
        elif section and not section["valid_ellipse"]:
            head_l2 = "Partial arc" if lang == "en" else "部分圆弧"
        else:
            head_l2 = ""
        ax.set_title(
            f"{head_l1}\n{head_l2}" if head_l2 else head_l1,
            fontsize=10.8, fontweight="bold", pad=6.0, linespacing=1.28, color="#0f172a",
        )

    # --- Compact Footer Bar (Key summary + dynamic legend | Local ILR colorbar | Radial tilt colorbar) ---
    ax_foot = fig.add_subplot(outer[1, 0])
    ax_foot.set_xlim(0.0, 1.0)
    ax_foot.set_ylim(0.0, 1.0)
    ax_foot.set_axis_off()
    ax_foot.add_patch(
        FancyBboxPatch(
            (0.002, 0.03), 0.996, 0.94,
            boxstyle="round,pad=0.006,rounding_size=0.025",
            facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.8,
            transform=ax_foot.transAxes, zorder=0,
        )
    )
    ax_foot.plot([0.525, 0.525], [0.14, 0.86], color="#cbd5e1", lw=0.8, transform=ax_foot.transAxes, zorder=1)
    ax_foot.plot([0.752, 0.752], [0.14, 0.86], color="#cbd5e1", lw=0.8, transform=ax_foot.transAxes, zorder=1)

    summary = fr.summary_card
    ilr = _get_ilr_pct(summary)
    ilr_text = _fmt_signed_pct(ilr)
    emax_v = summary.get("e_memet_max", np.nan)
    emax_str = f"{emax_v:.3f}" if (emax_v is not None and np.isfinite(emax_v)) else "N/A"
    etamax_v = summary.get("eta_max", np.nan)
    etamax_str = f"{etamax_v:.2f}" if (etamax_v is not None and np.isfinite(etamax_v)) else "N/A"

    sum_parts = [f"ILR = {ilr_text}", f"$e_{{\\max}}$ = {emax_str}", f"$\\eta_{{\\max}}$ = {etamax_str}"]
    if missing_whole:
        miss_str = ", ".join(f"PF{pid:02d}" for pid in sorted(missing_whole))
        sum_parts.append((f"Missing: {miss_str}" if lang == "en" else f"缺失: {miss_str}"))
    if truncated_list:
        trunc_str = ", ".join(f"PF{t['pf_id']:02d}" for t in truncated_list)
        sum_parts.append((f"Truncated: {trunc_str}" if lang == "en" else f"截断: {trunc_str}"))

    ax_foot.text(
        0.016, 0.79, "   ·   ".join(sum_parts),
        fontsize=9.8, fontweight="bold", color="#0f172a", va="top", ha="left",
        transform=ax_foot.transAxes,
    )

    has_s1_closure = "closure" in used_states
    handles = [
        Line2D([0], [0], color="#9aa0a6", ls="--", lw=1.2, label="Ref. $R_0$" if lang == "en" else "参考 $R_0$"),
    ]
    if any_ellipse:
        handles.append(
            Line2D([0], [0], color="#202020", ls="-", lw=1.6, label="Ellipse" if lang == "en" else "拟合椭圆")
        )
    if any_na_local:
        handles.append(Line2D([0], [0], color="#b5bcc5", lw=2.8, label="N/A"))
    if "open" in used_states:
        handles.append(
            Line2D([0], [0], color=colors["open"], ls=":", lw=1.8, label="Open" if lang == "en" else "开放")
        )
    if has_s1_closure:
        handles.append(
            Line2D([0], [0], color=colors["closure"], ls="-.", lw=2.2,
                   label="Closure" if lang == "en" else "新建闭合")
        )
    if any_absent_pf:
        absent_lbl = "* / × absent" if lang == "en" else "* / × 缺失"
        handles.append(
            Line2D(
                [0], [0], marker="o", color="none", markerfacecolor="#f4f6f8",
                markeredgecolor="#7c858e", markeredgewidth=1.2, markersize=6.0,
                label=absent_lbl,
            )
        )
    ax_foot.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.012, 0.08),
        ncol=len(handles),
        frameon=False,
        fontsize=9.2,
        handlelength=1.4,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    cr_ticks = [int(round(cr_norm.vmin)), 0, 50, 100]
    ax_foot.text(
        0.638, 0.85,
        "Local ILR (%)" if lang == "en" else "局部界面损失率 (%)",
        fontsize=9.8, fontweight="bold", color="#1e293b", ha="center", va="top",
        transform=ax_foot.transAxes,
    )
    cax_cr = ax_foot.inset_axes([0.545, 0.27, 0.186, 0.25])
    cr_cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=cr_norm, cmap=cr_map),
        cax=cax_cr,
        orientation="horizontal",
        ticks=cr_ticks,
        extend=cr_extend,
    )
    cr_cb.ax.tick_params(labelsize=9.2, length=3.0, pad=2.0)

    ax_foot.text(
        0.876, 0.85,
        "Radial tilt $\\theta_{\\mathrm{rad}}$ (°)" if lang == "en" else "径向倾角 $\\theta_{\\mathrm{rad}}$ (°)",
        fontsize=9.8, fontweight="bold", color="#1e293b", ha="center", va="top",
        transform=ax_foot.transAxes,
    )
    cax_cb = ax_foot.inset_axes([0.775, 0.27, 0.200, 0.25])
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax_cb,
        orientation="horizontal",
        ticks=[-20, -10, 0, 10, 20],
        extend="both",
    )
    cb.ax.tick_params(labelsize=9.2, length=3.0, pad=2.0)

    # Main figure title
    title = (
        "S1  Cross-sections & local interface loss rate"
        if lang == "en"
        else "S1  微管截面形态与局部界面损失率"
    )
    fig.suptitle(
        f"{title}   ·   t = {fr.time_ns:g} ns",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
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
                    s_sub = np.concatenate(([pos], s_arc[(s_arc > pos) & (s_arc < end_pos)], [end_pos]))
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
    intact interfaces remains pure white. 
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

    ax.set_ylim(max(len(interfaces), 1) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    rep_sigma = float(np.median(sigmas)) if sigmas else round(0.45 * rise, 2)
    return meshes, rep_sigma


@_with_plot_style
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
    fig = _new_figure(figsize=(13.8, 6.6), facecolor="white")
    outer = fig.add_gridspec(
        2, 2,
        height_ratios=[5.35, 0.95],
        width_ratios=[1.02, 1.04],
        left=0.060, right=0.922, top=0.865, bottom=0.025,
        wspace=0.26, hspace=0.19,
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
    z_pad_top = 7.2

    views = [
        (
            ax_v0,
            u_right,
            u_front,
            "0° Front (★ Seam)" if lang == "en" else "0° 正视（★ 接缝）",
            "x (nm)",
            True,
        ),
        (
            ax_v90,
            u_front,
            -u_right,
            "90° Side (★ Seam right)" if lang == "en" else "90° 侧视（★ 接缝在右）",
            "x (nm)",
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
                if pf_metrics_map.get(item["pf_id"], {}).get("curve_segments_nm") is None and len(xs) >= 2:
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

            for curve_points in (pf_metrics_map.get(item["pf_id"], {}).get("curve_segments_nm") or []):
                curve_rel = np.asarray(curve_points, dtype=np.float64) - origin
                if len(curve_rel) < 2:
                    continue
                sx = curve_rel @ x_vec
                sz = curve_rel @ a_hat
                sdepth = curve_rel @ d_vec
                sdr = np.linalg.norm(curve_rel - np.outer(sz, a_hat), axis=1) - r0
                _draw_depth_aware_pf_spine(
                    ax_v, sx, sz, sdr, sdepth,
                    cmap=cmap_dr, norm=dr_norm,
                    front_lw=front_lw, front_alpha=front_alpha,
                    back_lw=back_lw, back_alpha=back_alpha,
                    zorder_base=zo,
                )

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
            # Cap at 5 cleanest labels (keep missing/truncated + Seam + spread across x)
            if len(top_labels) > 5:
                top_labels.sort(key=lambda t: (0 if ("*" in t[0] or "×" in t[0]) else 1, abs(t[1])))
                top_labels = top_labels[:5]
            lbl_z = z_mon_hi + 4.1
            spread_xs = _spread_1d_positions(
                [t[1] for t in top_labels],
                min_gap=6.2,
                lo=-x_lim + 3.0,
                hi=x_lim - 3.0,
            )
            for (txt, x_anc, z_anc, col, st), x_lbl_pos in zip(top_labels, spread_xs):
                ax_v.plot(
                    [x_anc, x_lbl_pos],
                    [min(z_anc + 0.9, lbl_z - 1.1), lbl_z - 1.0],
                    color="#94a3b8",
                    lw=0.7,
                    ls="--" if st == "italic" else "-",
                    zorder=20,
                )
                is_sf = bool(seam and txt in (f"PF{seam['pf_i']:02d}", f"PF{seam['pf_j']:02d}"))
                ax_v.text(
                    x_lbl_pos,
                    lbl_z,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    style=st,
                    fontweight="bold" if is_sf else "normal",
                    color="#8a5a00" if is_sf else col,
                    zorder=21,
                )

        # Subtle Seam indicator marker at minus end / top corner
        if ref_seam_az is not None or seam is not None:
            seam_x = 0.0 if is_front_view else r0
            ax_v.scatter(
                [seam_x], [z_mon_lo - 1.9],
                marker="*", s=68, color="#d49b00", edgecolors="#6e4e00", linewidths=0.5, zorder=22,
            )

        ax_v.set_xlim(-x_lim, x_lim)
        ax_v.set_ylim(z_mon_lo - z_pad_bot, z_mon_hi + z_pad_top)
        ax_v.set_xlabel(x_lbl, fontsize=10.8)
        ax_v.set_title(v_title, fontsize=11.2, fontweight="bold", pad=8.0, color="#0f172a")
        ax_v.tick_params(labelsize=9.6)
        ax_v.xaxis.set_major_locator(MaxNLocator(4))
        if is_front_view:
            ax_v.set_ylabel("Axial z (nm)  (− → +)" if lang == "en" else "轴向位置 z (nm)  (− → +)", fontsize=10.8)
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
    ax_q.set_yticklabels(y_labels, fontsize=9.4 if extra_closure_rows else 9.8)
    for r_idx, tick_lbl in enumerate(ax_q.get_yticklabels()):
        if r_idx < len(interfaces):
            if interfaces[r_idx]["lattice_kind"] == "Seam":
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#8a5a00")
            elif r_idx in closed_open_rows:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#047857")
        else:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#047857")

    ax_q.tick_params(axis="x", labelsize=9.8)
    ax_q.set_xlabel("Axial z (nm)  (− → +)" if lang == "en" else "轴向位置 z (nm)  (− → +)", fontsize=10.8)
    if use_q:
        q_title = (
            "Lateral contact fraction $Q_{\\mathrm{lat}}(z)$"
            if lang == "en"
            else "横向接触保留率 $Q_{\\mathrm{lat}}(z)$"
        )
    else:
        q_title = (
            "Lateral spacing $d_{\\perp}(z)$"
            if lang == "en"
            else "横向间距 $d_{\\perp}(z)$"
        )
    ax_q.set_title(q_title, fontsize=11.6, fontweight="bold", pad=8.0, color="#0f172a")

    # Vertical colorbar cleanly docked to the right of ax_q
    cax_q = fig.add_axes([0.935, 0.215, 0.015, 0.635])
    cb_q = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm_q, cmap=cmap_q),
        cax=cax_q,
        orientation="vertical",
        extend="neither" if use_q else "both",
    )
    cb_q.ax.tick_params(labelsize=9.6)
    cb_q.set_label("$Q_{\\mathrm{lat}}(z)$" if use_q else "$d_{\\perp}(z)$ (nm)", fontsize=10.8, labelpad=6.0)

    # --- Compact Bottom Footer Strip (omit empty right box when no defects/closure exist) ---
    show_right_footer = bool(any_closure_ribbon or missing_whole or truncated_list)
    if show_right_footer:
        ax_fl = fig.add_subplot(outer[1, 0])
    else:
        ax_fl = fig.add_subplot(outer[1, :])
    ax_fl.set_xlim(0.0, 1.0)
    ax_fl.set_ylim(0.0, 1.0)
    ax_fl.set_axis_off()
    ax_fl.add_patch(
        FancyBboxPatch(
            (0.0, 0.05), 1.0, 0.90,
            boxstyle="round,pad=0.008,rounding_size=0.03",
            facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.8,
            transform=ax_fl.transAxes, zorder=0,
        )
    )
    cb_cx = 0.20 if show_right_footer else 0.145
    cb_w = 0.34 if show_right_footer else 0.23
    cb_x0 = cb_cx - 0.5 * cb_w
    ax_fl.text(
        cb_cx, 0.85,
        "$\\Delta R = R - R_0$ (nm)  [− in / + out]" if lang == "en" else "$\\Delta R = R - R_0$ (nm)  [− 内 / + 外]",
        fontsize=9.2, fontweight="bold", color="#1e293b", ha="center", va="top",
        transform=ax_fl.transAxes,
    )
    cax_dr = ax_fl.inset_axes([cb_x0, 0.26, cb_w, 0.26])
    cb_dr = fig.colorbar(
        plt.cm.ScalarMappable(norm=dr_norm, cmap=cmap_dr),
        cax=cax_dr,
        orientation="horizontal",
        ticks=[-3, 0, 3],
        extend="both",
    )
    cb_dr.ax.tick_params(labelsize=8.8, length=2.8, pad=1.8)

    handles_l = [
        Line2D([0], [0], color="#334155", ls="-", lw=2.2,
               label="Front PF" if lang == "en" else "前侧原丝"),
        Line2D([0], [0], color="#334155", ls="--", lw=1.6, alpha=0.65,
               label="Back PF" if lang == "en" else "背面原丝"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#cbd5e1", markeredgecolor="#475569",
               markersize=6.8, label="Monomer" if lang == "en" else "单体"),
    ]
    if missing_guides:
        handles_l.append(
            Line2D([0], [0], color="#64748b", ls=":", lw=2.0,
                   label="Missing/trunc." if lang == "en" else "缺失/截断")
        )
    if sep_connectors_3d:
        handles_l.append(
            Line2D([0], [0], color="#e11d48", ls="-", lw=2.1,
                   label="Crack" if lang == "en" else "分离裂口")
        )
    if closure_connectors_3d:
        handles_l.append(
            Line2D([0], [0], color="#059669", ls="-", lw=2.1,
                   label="Closure" if lang == "en" else "新建闭合")
        )
    ax_fl.legend(
        handles=handles_l,
        loc="center left",
        bbox_to_anchor=(0.395 if show_right_footer else 0.30, 0.50),
        ncol=2 if show_right_footer else len(handles_l),
        frameon=False,
        fontsize=8.8 if show_right_footer else 9.4,
        handlelength=1.6,
        columnspacing=1.1 if show_right_footer else 1.5,
        labelspacing=0.30,
    )

    if show_right_footer:
        ax_fr = fig.add_subplot(outer[1, 1])
        ax_fr.set_xlim(0.0, 1.0)
        ax_fr.set_ylim(0.0, 1.0)
        ax_fr.set_axis_off()
        ax_fr.add_patch(
            FancyBboxPatch(
                (0.0, 0.05), 1.0, 0.90,
                boxstyle="round,pad=0.008,rounding_size=0.03",
                facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.8,
                transform=ax_fr.transAxes, zorder=0,
            )
        )
        handles_r = []
        if missing_whole or truncated_list:
            handles_r.append(
                Rectangle((0, 0), 1, 1, facecolor="#fafbfd", edgecolor="#cbd5e1", linestyle="--", hatch="////",
                          label="Absent / truncated" if lang == "en" else "缺失 / 截断区域")
            )
        if any_closure_ribbon:
            ax_fr.text(
                0.23, 0.85,
                "$C_{\\mathrm{new}}(z)$" if lang == "en" else "新建闭合 $C_{\\mathrm{new}}(z)$",
                fontsize=9.2, fontweight="bold", color="#065f46", ha="center", va="top",
                transform=ax_fr.transAxes,
            )
            cax_cnew = ax_fr.inset_axes([0.04, 0.26, 0.38, 0.26])
            cb_cn = fig.colorbar(
                plt.cm.ScalarMappable(norm=closure_norm, cmap=CLOSURE_CMAP),
                cax=cax_cnew,
                orientation="horizontal",
                ticks=[0.0, 0.5, 1.0],
                extend="max",
            )
            cb_cn.ax.tick_params(labelsize=8.8, length=2.8, pad=1.8)
            if handles_r:
                ax_fr.plot([0.46, 0.46], [0.16, 0.84], color="#cbd5e1", lw=0.8, transform=ax_fr.transAxes, zorder=1)
                ax_fr.legend(
                    handles=handles_r,
                    loc="center left",
                    bbox_to_anchor=(0.49, 0.50),
                    ncol=1,
                    frameon=False,
                    fontsize=9.0,
                    handlelength=1.6,
                )
        elif handles_r:
            ax_fr.legend(
                handles=handles_r,
                loc="center",
                bbox_to_anchor=(0.50, 0.50),
                ncol=1,
                frameon=False,
                fontsize=9.2,
                handlelength=1.6,
            )

    sup_title = (
        "S2  3D geometry & lateral contact fraction"
        if (lang == "en" and use_q)
        else (
            "S2  3D geometry & lateral spacing"
            if lang == "en"
            else (
                "S2  三维微管形态与横向接触保留率"
                if use_q
                else "S2  三维微管形态与横向间距"
            )
        )
    )
    fig.suptitle(
        f"{sup_title}   ·   t = {fr.time_ns:g} ns",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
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


def _get_ilr_pct(mapping: dict, *, local: bool = False) -> float:
    """Return ILR (%) from dict, falling back to 100 - CRR (%) for legacy cached results."""
    ilr_key = "local_ILR_pct" if local else "ILR_pct"
    crr_key = "local_CRR_pct" if local else "CRR_pct"
    val = mapping.get(ilr_key)
    if val is not None:
        return float(val)
    crr = mapping.get(crr_key)
    if crr is not None:
        return 100.0 - float(crr)
    return float("nan")


def _fmt_signed_pct(val) -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    fval = float(val)
    return "0.0%" if abs(fval) < 0.05 else f"{fval:+.1f}%"


def _ilr_scale(data):
    vals = np.asarray(data, dtype=float)
    finite = vals[np.isfinite(vals)]
    lower = min(-20.0, float(np.floor(finite.min() / 10.0) * 10.0)) if finite.size else -20.0
    upper = max(100.0, float(np.ceil(finite.max() / 10.0) * 10.0)) if finite.size else 100.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#d5d9df")
    return cmap, TwoSlopeNorm(vmin=lower, vcenter=0.0, vmax=upper)


def _s1_ilr_scale(data):
    """Robust S1 local ILR scale: blue-teal (gain) -> warm cream (0%, visible on white) -> coral-crimson (loss)."""
    vals = np.asarray(data, dtype=float)
    finite = vals[np.isfinite(vals)]
    cmap = LinearSegmentedColormap.from_list("ilr", ["#11466b", "#5ab6af", "#ffefbc", "#ed835f", "#91254b"])
    cmap.set_bad("#d5d9df")
    if not finite.size:
        return cmap, TwoSlopeNorm(vmin=-50.0, vcenter=0.0, vmax=100.0), "neither"
    p02 = float(np.percentile(finite, 2))
    lower = max(-150.0, min(-50.0, float(np.floor(p02 / 10.0) * 10.0)))
    extend = "min" if float(finite.min()) < lower - 1e-6 else "neither"
    return cmap, TwoSlopeNorm(vmin=lower, vcenter=0.0, vmax=100.0), extend


def _t2_ilr_ticks(vmin: float, vmax: float) -> list[float]:
    vmin_i = int(round(vmin))
    vmax_i = int(round(vmax))
    neg_step = 25 if vmin_i >= -60 else 50
    neg_ticks = sorted(range(-neg_step, vmin_i - 1, -neg_step))
    if neg_ticks and (neg_ticks[0] - vmin_i) >= neg_step * 0.45:
        neg_ticks = [vmin_i] + neg_ticks
    elif not neg_ticks and vmin_i < 0:
        neg_ticks = [vmin_i]
    # Keep strictly inside [vmin_i, 0)
    neg_ticks = [t for t in neg_ticks if vmin_i <= t < 0]

    pos_ticks = [0, 50, 100]
    if vmax_i > 100:
        pos_step = 25 if vmax_i <= 150 else 50
        hi_ticks = list(range(100 + pos_step, vmax_i, pos_step))
        pos_ticks.extend(hi_ticks)
        if vmax_i - pos_ticks[-1] >= pos_step * 0.45:
            pos_ticks.append(vmax_i)
    return neg_ticks + pos_ticks


@_with_plot_style
def plot_t1_trajectory_overview(result, out_base: Path, *, lang="en", vector_fmt="pdf", show_reference_lines=False):
    """Four-panel raw trajectory overview (ILR + synced T axis, curvature, flattening, tip angle)."""
    zh = lang == "zh"
    frames = result.frame_results
    times = np.array([fr.time_ns for fr in frames], dtype=np.float64)
    fig, axes = _new_subplots(4, 1, sharex=True, figsize=(10.4, 9.2))
    fig.subplots_adjust(left=0.105, right=0.885, hspace=0.34, top=0.905, bottom=0.075)
    fig.suptitle(
        "T1  整管轨迹总览" if zh else "T1  Whole-microtubule trajectory",
        y=0.968, fontsize=13.5, fontweight="bold", color="#0f172a",
    )

    ilr_vals = np.array([_get_ilr_pct(f.summary_card) for f in frames], dtype=np.float64)
    t_vals = np.array([f.summary_card.get("T_nm_inv3", np.nan) for f in frames], dtype=np.float64)
    kap_vals = np.array([f.summary_card.get("kappa_shaft_mag_nm_inv", np.nan) for f in frames], dtype=np.float64)
    emax_vals = np.array([f.summary_card.get("e_memet_max", np.nan) for f in frames], dtype=np.float64)
    emean_vals = np.array([f.summary_card.get("e_memet_mean", np.nan) for f in frames], dtype=np.float64)
    tmax_vals = np.array([f.summary_card.get("theta_tip_max_deg", np.nan) for f in frames], dtype=np.float64)
    tmean_vals = np.array([f.summary_card.get("theta_tip_mean_deg", np.nan) for f in frames], dtype=np.float64)

    # Panel 1: Whole-MT ILR (%) with synced secondary axis for T (nm^-3)
    ax0 = axes[0]
    ax0.plot(times, ilr_vals, color="#0072B2", lw=1.05, label="整管界面损失率" if zh else "Interface loss rate")
    ax0.set_ylabel("ILR (%)", fontsize=11.0, color="#0072B2", labelpad=6)
    ax0.set_title("整管界面损失率" if zh else "Interface loss rate", loc="left", fontsize=11.5, fontweight="bold", pad=5, color="#0f172a")
    if np.isfinite(ilr_vals).any():
        ax0.axhline(0.0, lw=0.95, ls="--", color="#64748b", zorder=1)
        valid_both = np.isfinite(ilr_vals) & np.isfinite(t_vals) & ((100.0 - ilr_vals) > 1e-6)
        if np.any(valid_both):
            first_i = int(np.flatnonzero(valid_both)[0])
            t0_scale = float(t_vals[first_i] / (1.0 - ilr_vals[first_i] / 100.0))
            if np.isfinite(t0_scale) and t0_scale > 0:
                ax0_r = ax0.twinx()
                ax0_r.spines["top"].set_visible(False)
                ax0_r.spines["right"].set_visible(True)
                ax0_r.spines["right"].set_color("#475569")
                ax0_r.spines["right"].set_linewidth(0.85)
                y0_lo, y0_hi = ax0.get_ylim()
                ax0_r.set_ylim(t0_scale * (1.0 - y0_lo / 100.0), t0_scale * (1.0 - y0_hi / 100.0))
                ax0_r.yaxis.set_major_locator(MaxNLocator(4))
                ax0_r.set_ylabel("$T$ (nm$^{-3}$)", fontsize=11.0, color="#475569", labelpad=7)
                ax0_r.tick_params(axis="y", labelsize=9.8, colors="#475569")
                ax0_r.ticklabel_format(axis="y", style="sci", scilimits=(-2, 4), useMathText=True)
    else:
        ax0.text(0.5, 0.5, "N/A", transform=ax0.transAxes, ha="center", va="center", fontsize=10.5, color="#64748b")

    # Panel 2: Shaft curvature
    ax1 = axes[1]
    ax1.plot(times, kap_vals, color="#009E73", lw=1.05, label="管身曲率" if zh else "Shaft curvature")
    ax1.set_ylabel("$\\kappa_{\\mathrm{shaft}}$ (nm$^{-1}$)", fontsize=11.0, color="#009E73", labelpad=6)
    ax1.set_title("管身曲率" if zh else "Shaft curvature", loc="left", fontsize=11.5, fontweight="bold", pad=5, color="#0f172a")
    if not np.isfinite(kap_vals).any():
        ax1.text(0.5, 0.5, "N/A", transform=ax1.transAxes, ha="center", va="center", fontsize=10.5, color="#64748b")

    # Panel 3: Cross-section flattening
    ax2 = axes[2]
    l_e1 = ax2.plot(times, emax_vals, color="#D55E00", lw=1.05, label="最大" if zh else "Max")
    l_e2 = ax2.plot(times, emean_vals, color="#E69F00", lw=1.05, label="平均" if zh else "Mean")
    ax2.set_ylabel("$e_{\\mathrm{Memet}}$", fontsize=11.0, color="#D55E00", labelpad=6)
    ax2.set_title("截面扁平化" if zh else "Cross-section flattening", loc="left", fontsize=11.5, fontweight="bold", pad=5, color="#0f172a")
    ax2.legend(handles=l_e1 + l_e2, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, frameon=False, fontsize=10.0, handlelength=1.8, columnspacing=1.2)
    if not (np.isfinite(emax_vals).any() or np.isfinite(emean_vals).any()):
        ax2.text(0.5, 0.5, "N/A", transform=ax2.transAxes, ha="center", va="center", fontsize=10.5, color="#64748b")

    # Panel 4: Plus-end flaring angle
    ax3 = axes[3]
    l_t1 = ax3.plot(times, tmax_vals, color="#93346b", lw=1.05, label="最大" if zh else "Max")
    l_t2 = ax3.plot(times, tmean_vals, color="#cc79a7", lw=1.05, label="平均" if zh else "Mean")
    ax3.set_ylabel("$\\theta_{\\mathrm{tip}}$ (°)", fontsize=11.0, color="#93346b", labelpad=6)
    ax3.set_title("正端外翻角" if zh else "Plus-end flaring angle", loc="left", fontsize=11.5, fontweight="bold", pad=5, color="#0f172a")
    ax3.legend(handles=l_t1 + l_t2, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, frameon=False, fontsize=10.0, handlelength=1.8, columnspacing=1.2)
    if not (np.isfinite(tmax_vals).any() or np.isfinite(tmean_vals).any()):
        ax3.text(0.5, 0.5, "N/A", transform=ax3.transAxes, ha="center", va="center", fontsize=10.5, color="#64748b")

    for ax in axes:
        ax.grid(axis="y", color="#cbd5e1", alpha=0.35, lw=0.75)
        ax.set_axisbelow(True)
        ax.margins(x=0)
        ax.tick_params(axis="both", labelsize=10.0, length=4.0, pad=4)

    axes[-1].set_xlabel("时间 (ns)" if zh else "Time (ns)", fontsize=11.8, labelpad=6, color="#0f172a")
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)


@_with_plot_style
def plot_t2_interface_kymograph(result, out_base: Path, *, lang="en", vector_fmt="pdf"):
    """Single interface-by-time map. Missing baselines stay undefined."""
    zh = lang == "zh"
    frames = result.frame_results
    ordered = _ordered_interfaces_seam_top(frames[0].interface_metrics)
    ids = [im["interface_id"] for im in ordered]
    labels = [("★ " if im["lattice_kind"] == "Seam" else "") + im["interface_id"] for im in ordered]
    data = np.full((len(ids), len(frames)), np.nan)
    for c, fr in enumerate(frames):
        values = {im["interface_id"]: _get_ilr_pct(im) for im in fr.interface_metrics}
        data[:, c] = [values.get(key, np.nan) for key in ids]
    fig, ax = _new_subplots(figsize=(11.2, 5.4))
    fig.subplots_adjust(left=0.145, right=0.955, bottom=0.145, top=0.855)
    cmap, norm = _ilr_scale(data)
    mesh = _time_heatmap(ax, np.array([fr.time_ns for fr in frames]), data, cmap, norm)
    ax.set_yticks(range(len(ids)), labels, fontsize=10.4)
    for im_rec, tick_lbl in zip(ordered, ax.get_yticklabels()):
        if im_rec["lattice_kind"] == "Seam":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#8a5a00")
        else:
            tick_lbl.set_color("#1e293b")
    ax.tick_params(axis="x", labelsize=10.4, pad=5)
    ax.grid(False)
    ax.set_xlabel("时间 (ns)" if zh else "Time (ns)", fontsize=11.6, labelpad=6, color="#0f172a")
    ax.set_title(
        "T2  逐缝界面损失率" if zh else "T2  Interface loss rate by interface",
        fontsize=13.0, fontweight="bold", loc="left", pad=18, color="#0f172a",
    )
    has_na = bool(np.isnan(data).any())
    if zh:
        note = "★ 接缝  ·  首帧 = 0%（红：损失 / 蓝：增强）" + ("  ·  灰：无基准" if has_na else "")
    else:
        note = "★ Seam  ·  First frame = 0% (red: loss / blue: gain)" + ("  ·  Grey: N/A" if has_na else "")
    ax.text(1.0, 1.045, note, ha="right", transform=ax.transAxes, fontsize=9.8, color="#475569")
    cb = fig.colorbar(mesh, ax=ax, pad=0.024, fraction=0.036, ticks=_t2_ilr_ticks(norm.vmin, norm.vmax))
    cb.ax.tick_params(labelsize=10.0)
    cb.set_label("界面损失率 (%)" if zh else "Interface loss rate (%)", fontsize=11.4, labelpad=6)
    return _save_dual(fig, out_base, vector_fmt=vector_fmt)




@_with_plot_style
def plot_t3_pf_kymograph(
    result,
    out_base: Path,
    *,
    lang: Literal["en", "zh"] = "en",
    vector_fmt: Literal["pdf", "svg"] = "pdf",
) -> dict[str, str]:
    """Figure T3: Protofilament x Time Dual Kymograph (Plus-end flaring θ_tip & radial shift ΔR_plus)
    with bidirectional Final θ_tip bar chart and missing/truncated-PF masking."""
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
    width_ratios = [1.0, 0.022, 0.032, 0.135, 1.0, 0.022, 0.032, 0.120, 0.50]
    fig = _new_figure(figsize=(12.0, 5.5))
    gs = fig.add_gridspec(1, 9, width_ratios=width_ratios,
                          left=0.098, right=0.975, top=0.835, bottom=0.170, wspace=0.0)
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
    ax1.set_yticklabels(labels, fontsize=9.8)
    for r, (pid, tick_lbl) in enumerate(zip(pf_ids, ax1.get_yticklabels())):
        if pid in masked_pf_ids:
            tick_lbl.set_fontstyle("italic")
            tick_lbl.set_color("#9a7b4f" if pid in seam_flank_pfs else "#64748b")
        elif pid in seam_flank_pfs:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#8a5a00")
        else:
            tick_lbl.set_color("#1e293b")
    ax1.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=10.8, labelpad=5)
    ax1.set_title(
        "Plus-end flaring $\\theta_{\\mathrm{tip}}$ (°)" if lang == "en" else "正端外翻角 $\\theta_{\\mathrm{tip}}$ (°)",
        fontsize=11.2, fontweight="bold", pad=9, color="#0f172a",
    )
    cb1 = fig.colorbar(im1, cax=cax1, extend="both")
    cb1.set_ticks([-vmax_t, -0.5 * vmax_t, 0.0, 0.5 * vmax_t, vmax_t])
    cb1.ax.tick_params(labelsize=9.2)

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
    ax2.set_xlabel("Time (ns)" if lang == "en" else "时间 (ns)", fontsize=10.8, labelpad=5)
    ax2.set_title(
        "Radial shift $\\Delta R_{+}$ (nm)" if lang == "en" else "正端径向位移 $\\Delta R_{+}$ (nm)",
        fontsize=11.2, fontweight="bold", pad=9, color="#0f172a",
    )
    cb2 = fig.colorbar(im2, cax=cax2, extend="both")
    cb2.set_ticks([-vmax_r, -0.5 * vmax_r, 0.0, 0.5 * vmax_r, vmax_r])
    cb2.ax.tick_params(labelsize=9.2)

    # Subtle row separator gridlines + hatched masking for missing / +end-truncated PFs
    edges = _time_cell_edges(t)
    x0_all, x1_all = float(edges[0]), float(edges[-1])
    for ax_m in (ax1, ax2):
        for y_sep in range(n_pf - 1):
            ax_m.axhline(y_sep + 0.5, color="#ffffff", lw=0.45, alpha=0.25, zorder=3)
        ax_m.tick_params(axis="x", labelsize=9.8, pad=4)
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
                fontsize=8.6,
                fontstyle="italic",
                color="#475569",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 1.3},
                zorder=5,
            )

    # Panel 3 (Right): Bidirectional Final θ_tip (deg) bar chart
    final_vals = mat_tip[:, -1] if n_f > 0 else np.full(n_pf, np.nan)
    fin_f = final_vals[np.isfinite(final_vals)]
    min_v = min(0.0, float(np.min(fin_f))) if fin_f.size else 0.0
    max_v = max(0.0, float(np.max(fin_f))) if fin_f.size else 15.0
    span = max(15.0, max_v - min_v)
    pad_left = max(6.5, 0.46 * span) if min_v < 0.0 else max(4.5, 0.22 * span)
    pad_right = max(8.5, 0.46 * span)
    xlim_lo, xlim_hi = min_v - pad_left, max_v + pad_right
    txt_offset = 0.030 * (xlim_hi - xlim_lo)

    ax3.axvline(0.0, color="#334155", linewidth=0.9, zorder=2)
    for r, val in enumerate(final_vals):
        if np.isfinite(val):
            val_disp = 0.0 if abs(val) < 0.05 else float(val)
            lbl_str = "0.0" if val_disp == 0.0 else f"{val_disp:+.1f}"
            if val >= 0.0:
                txt_color = "#9a3412" if val >= 10.0 else "#334155"
                txt_weight = "bold" if val >= 10.0 else "normal"
                ax3.barh(r, val, color="#d95319", edgecolor="#9a3412", linewidth=0.55, height=0.64, zorder=3)
                ax3.text(
                    val + txt_offset, r, lbl_str,
                    va="center", ha="left", fontsize=9.0, fontweight=txt_weight, color=txt_color,
                )
            else:
                txt_color = "#1e40af" if val <= -5.0 else "#334155"
                txt_weight = "bold" if val <= -5.0 else "normal"
                ax3.barh(r, val, color="#2563eb", edgecolor="#1e40af", linewidth=0.55, height=0.64, zorder=3)
                ax3.text(
                    val - txt_offset, r, lbl_str,
                    va="center", ha="right", fontsize=9.0, fontweight=txt_weight, color=txt_color,
                )
        else:
            ax3.text(
                0.0, r, "N/A",
                va="center", ha="center", fontsize=8.6, fontstyle="italic", color="#64748b",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.0},
                zorder=4,
            )

    ax3.set_xlim(xlim_lo, xlim_hi)
    ax3.set_ylim(max(n_pf, 1) - 0.5, -0.5)
    ax3.set_yticks([])
    ax3.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax3.xaxis.grid(True, linestyle=":", linewidth=0.65, alpha=0.45, color="#94a3b8", zorder=0)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.spines["left"].set_visible(False)
    ax3.tick_params(axis="x", labelsize=9.6, pad=4)
    ax3.set_xlabel("deg" if lang == "en" else "度 (°)", fontsize=10.6, labelpad=5)
    ax3.set_title(
        "Final $\\theta_{\\mathrm{tip}}$ (°)" if lang == "en" else "末态 $\\theta_{\\mathrm{tip}}$ (°)",
        fontsize=11.2, fontweight="bold", pad=9, color="#0f172a",
    )

    fig.suptitle(
        "T3  Protofilament plus-end flaring & radial shift"
        if lang == "en"
        else "T3  原丝正端外翻角与径向位移",
        x=0.025, y=0.962, ha="left", fontsize=13.2, fontweight="bold", color="#0f172a",
    )
    foot_txt = (
        "★ Seam flanks  ·  Red: outward flaring / expansion  ·  Blue: inward bending / collapse"
        if lang == "en"
        else "★ 接缝两侧原丝  ·  红：向外外翻/扩张  ·  蓝：向内弯折/塌陷"
    )
    fig.text(0.50, 0.026, foot_txt, ha="center", va="bottom", fontsize=9.4, color="#475569")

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
