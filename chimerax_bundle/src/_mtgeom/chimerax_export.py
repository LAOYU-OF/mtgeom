"""ChimeraX 3D geometry and protofilament label exporter (.bild + .cxc).

Generates 4 independent toggleable ChimeraX layers (in Angstroms, since ChimeraX PDB/BILD uses Å):
1. MT_Axis.bild          (central axis cylinder + plus-end arrow + optional golden bend arrow)
2. PF_Lines.bild         (protofilament curves color-coded by radial tilt RdBu_r)
3. Interface_Links.bild  (amber warning / red separated lateral links only; intact hidden)
4. Reference_Overlay.bild (reference circles; hidden by default)
`visualize.cxc` adds the PF_Labels layer and defines 3 preset views:
`view_ring`, `view_seam`, `view_max_sep`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from . import __version__
from .io_readers import write_dcd
from .topology import make_orthonormal_basis


PF_LABEL_HEIGHT_A = 8
PF_LABEL_OFFSET_A = (-9, -4, 0)


def protofilament_labels(frame, topology):
    """Yield (PF ID, anchor in Å, text, is seam) for each detected PF."""
    origin = np.asarray(frame.axis_origin_nm)
    axis = np.asarray(frame.axis_unit)
    seam_pfs = {
        pf_id
        for interface in topology.interfaces
        if interface.interface_id == topology.integrity_report.seam_interface_id
        for pf_id in (interface.pf_i, interface.pf_j)
    }
    for pm in frame.pf_metrics:
        pf_id = pm["pf_id"]
        tip = np.asarray(pm["plus_end_nm"])
        radial = tip - origin
        radial -= (radial @ axis) * axis
        radius = np.linalg.norm(radial)
        if radius > 0:
            radial /= radius
        # Clear the terminal monomer radially and toward the plus end.
        anchor = 10.0 * tip + 20.0 * radial + 20.0 * axis
        is_seam = pf_id in seam_pfs
        yield pf_id, anchor, f"PF{pf_id:02d}" + (" ★" if is_seam else ""), is_seam


def _rdbu_rgb(val_deg: float, vmax: float = 20.0) -> tuple[float, float, float]:
    """Smooth diverging Blue (-vmax) -> Light Gray (0) -> Red (+vmax) color."""
    x = float(np.clip(val_deg / vmax, -1.0, 1.0))
    if x >= 0.0:
        # light gray (0.85, 0.85, 0.85) -> red (0.84, 0.15, 0.16)
        r = 0.85 + x * (0.84 - 0.85)
        g = 0.85 + x * (0.15 - 0.85)
        b = 0.85 + x * (0.16 - 0.85)
    else:
        t = -x
        # light gray -> blue (0.12, 0.47, 0.71)
        r = 0.85 + t * (0.12 - 0.85)
        g = 0.85 + t * (0.47 - 0.85)
        b = 0.85 + t * (0.71 - 0.85)
    return (round(r, 3), round(g, 3), round(b, 3))


def export_chimerax_overlay(
    result,
    out_dir: str | Path,
    *,
    frame_position: int = -1,
    snapshot_coords_nm: np.ndarray | None = None,
) -> dict[str, str]:
    """Export BILD layers, labels and a DCD matching the topology opened by the script.

    Adapters that analyze a subset of atoms can supply the full snapshot separately.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fr = result.frame_results[frame_position]
    trajectory = result.mode == "trajectory"
    if snapshot_coords_nm is None:
        snapshot_coords_nm = result.final_coords_nm
    if trajectory and (fr is not result.frame_results[-1] or snapshot_coords_nm is None):
        raise ValueError("ChimeraX trajectory export requires the coordinates of the last analyzed frame.")
    topo = result.topology
    # Internal coordinates are nm; ChimeraX BILD coordinates are Angstroms (x10)
    S = 10.0

    origin = np.array(fr.axis_origin_nm, dtype=np.float64)
    axis = np.array(fr.axis_unit, dtype=np.float64)
    e1 = np.asarray(fr.basis_e1) if fr.basis_e1 is not None else topo.basis_e1
    e2 = np.asarray(fr.basis_e2) if fr.basis_e2 is not None else topo.basis_e2
    pts = topo.ref_centroids_nm  # fallback bounds
    pf_starts = [np.array(pm["line_start_nm"]) for pm in fr.pf_metrics]
    pf_ends = [np.array(pm["line_end_nm"]) for pm in fr.pf_metrics]
    all_endpts = np.vstack(pf_starts + pf_ends) if pf_starts else pts
    z_proj = (all_endpts - origin) @ axis
    z_min, z_max = float(z_proj.min()) - 2.0, float(z_proj.max()) + 2.0

    # Layer 1: MT_Axis.bild
    p_minus = (origin + z_min * axis) * S
    p_plus_shaft = (origin + (z_max - 1.5) * axis) * S
    p_plus_tip = (origin + (z_max + 1.0) * axis) * S
    axis_lines = [".transparency 0.2", ".color 0.122 0.353 0.600"]
    centerline = np.asarray(getattr(fr, "centerline_points_nm", []) or [], dtype=float)
    if len(centerline) >= 2:
        centerline = centerline * S
        for p0, p1 in zip(centerline[:-1], centerline[1:]):
            axis_lines.append(f".cylinder {p0[0]:.3f} {p0[1]:.3f} {p0[2]:.3f} {p1[0]:.3f} {p1[1]:.3f} {p1[2]:.3f} 3.5")
        tangent = centerline[-1] - centerline[-2]
        norm = np.linalg.norm(tangent)
        if norm > 0:
            p_plus_shaft = centerline[-1]
            p_plus_tip = p_plus_shaft + 25.0 * tangent / norm
    else:
        axis_lines.append(f".cylinder {p_minus[0]:.3f} {p_minus[1]:.3f} {p_minus[2]:.3f} {p_plus_shaft[0]:.3f} {p_plus_shaft[1]:.3f} {p_plus_shaft[2]:.3f} 3.5")
    axis_lines.append(f".cone {p_plus_shaft[0]:.3f} {p_plus_shaft[1]:.3f} {p_plus_shaft[2]:.3f} {p_plus_tip[0]:.3f} {p_plus_tip[1]:.3f} {p_plus_tip[2]:.3f} 6.5")
    cd = fr.curvature_decomposition
    if cd.get("available") and np.isfinite(cd["kappa_shaft_mag_nm_inv"]) and cd["kappa_shaft_mag_nm_inv"] > 0.002:
        kv = cd["kappa_shaft_vec_nm_inv"]
        bdir = kv[0] * e1 + kv[1] * e2
        bdir /= np.linalg.norm(bdir) + 1e-12
        mid_ax = (origin + 0.5 * (z_min + z_max) * axis) * S
        bend_tip = mid_ax + bdir * 55.0
        axis_lines.extend(
            [
                ".color 0.902 0.624 0.000",
                f".arrow {mid_ax[0]:.3f} {mid_ax[1]:.3f} {mid_ax[2]:.3f} "
                f"{bend_tip[0]:.3f} {bend_tip[1]:.3f} {bend_tip[2]:.3f} 2.0 4.5 0.75",
            ]
        )
    axis_path = out / "MT_Axis.bild"
    axis_path.write_text("\n".join(axis_lines) + "\n", encoding="utf-8")

    # Layer 2: PF_Lines.bild
    pf_lines = [".transparency 0.0"]
    for pm in fr.pf_metrics:
        r, g, b = _rdbu_rgb(pm["theta_rad_deg"])
        pf_lines.append(f".color {r:.3f} {g:.3f} {b:.3f}")
        segments = pm.get("curve_segments_nm")
        if segments is None:
            segments = [[pm["line_start_nm"], pm["line_end_nm"]]]
        for segment in segments:
            points = np.asarray(segment, dtype=float) * S
            for p0, p1 in zip(points[:-1], points[1:]):
                pf_lines.append(f".cylinder {p0[0]:.3f} {p0[1]:.3f} {p0[2]:.3f} {p1[0]:.3f} {p1[1]:.3f} {p1[2]:.3f} 2.2")
            for p in points[1:-1]:
                pf_lines.append(f".sphere {p[0]:.3f} {p[1]:.3f} {p[2]:.3f} 2.2")
    pf_path = out / "PF_Lines.bild"
    pf_path.write_text("\n".join(pf_lines) + "\n", encoding="utf-8")

    # Layer 3: Interface_Links.bild (only warning / separated native pairs)
    # Reconstruct monomer centers for this frame using topology + PF centroids (exact per-frame centers
    # are saved via centroids if available; use PF line positions when standalone)
    link_lines = [".transparency 0.0"]
    pm_by_id = {pm["pf_id"]: pm for pm in fr.pf_metrics}
    n_links = 0
    for im in fr.interface_metrics:
        if im["kind"] != "native_interface":
            continue
        p0_i = np.array(pm_by_id[im["pf_i"]]["line_start_nm"])
        p1_i = np.array(pm_by_id[im["pf_i"]]["line_end_nm"])
        p0_j = np.array(pm_by_id[im["pf_j"]]["line_start_nm"])
        p1_j = np.array(pm_by_id[im["pf_j"]]["line_end_nm"])
        n_p = max(1, len(im["pairs"]))
        for p in im["pairs"]:
            st = p["state"]
            if st not in ("warning", "separated"):
                continue
            if "pos_i_nm" in p and "pos_j_nm" in p:
                ca = np.array(p["pos_i_nm"], dtype=np.float64) * S
                cb = np.array(p["pos_j_nm"], dtype=np.float64) * S
            else:
                frac = (p["axial_rank"] + 0.5) / n_p
                ca = (p0_i + frac * (p1_i - p0_i)) * S
                cb = (p0_j + frac * (p1_j - p0_j)) * S
            if st == "separated":
                link_lines.append(".color 0.839 0.153 0.157")
                rad = 2.2
            else:
                link_lines.append(".color 0.902 0.624 0.000")
                rad = 1.4
            link_lines.append(
                f".cylinder {ca[0]:.3f} {ca[1]:.3f} {ca[2]:.3f} {cb[0]:.3f} {cb[1]:.3f} {cb[2]:.3f} {rad:.1f}"
            )
            n_links += 1
    if n_links == 0:
        link_lines.append(".comment No warning or separated lateral interfaces in this frame.")
    links_path = out / "Interface_Links.bild"
    links_path.write_text("\n".join(link_lines) + "\n", encoding="utf-8")

    # Layer 4: Reference_Overlay.bild (reference circle rings at minus & plus ends)
    ref_r = result.user_baseline.radius_nm * S
    ref_lines = [".transparency 0.5", ".color 0.690 0.690 0.690"]
    n_seg = 48
    for z_ring in (z_min + 2.0, z_max - 2.0):
        c_ring = (origin + z_ring * axis) * S
        for k in range(n_seg):
            a0 = 2.0 * np.pi * k / n_seg
            a1 = 2.0 * np.pi * ((k + 1) % n_seg) / n_seg
            q0 = c_ring + ref_r * (np.cos(a0) * e1 + np.sin(a0) * e2)
            q1 = c_ring + ref_r * (np.cos(a1) * e1 + np.sin(a1) * e2)
            ref_lines.append(
                f".cylinder {q0[0]:.3f} {q0[1]:.3f} {q0[2]:.3f} {q1[0]:.3f} {q1[1]:.3f} {q1[2]:.3f} 0.8"
            )
    ref_path = out / "Reference_Overlay.bild"
    ref_path.write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

    # The script opens in a clean ChimeraX session, starting with model #1.
    try:
        src_struct = Path(result.structure.source_path).resolve().as_posix()
    except OSError:
        src_struct = str(result.structure.source_path).replace("\\", "/")
    cxc_lines = [
        f"# mtgeom v{__version__} ChimeraX 3D overlay (frame_idx={fr.frame_idx}, time_ns={fr.time_ns:.3f})",
        f'open "{src_struct}"',
    ]
    snapshot = None
    if trajectory:
        snapshot = write_dcd(out / "overlay_frame.dcd", [snapshot_coords_nm * S])
        cxc_lines.extend([
            f'open "{snapshot.name}" format dcd structureModel #1 slider false',
            "coordset #1 1",
        ])
    cxc_lines.extend([
        "cartoon; color #1 lightgrey; transparency #1 45 cartoon",
        f'open "{axis_path.name}" name MT_Axis',
        f'open "{pf_path.name}" name PF_Lines',
        f'open "{links_path.name}" name Interface_Links',
        f'open "{ref_path.name}" name Reference_Overlay',
        "hide #5 models",
    ])
    offset = ",".join(str(v) for v in PF_LABEL_OFFSET_A)
    labels = list(protofilament_labels(fr, topo))
    for marker_id, (_, anchor, label, is_seam) in enumerate(labels, start=1):
        xyz = ",".join(f"{v:.3f}" for v in anchor)
        style = " color gold bgColor #241b10" if is_seam else ""
        cxc_lines.extend([
            f"marker #6 position {xyz} radius 0.05 color #ffffff00",
            f'label #6/M:{marker_id} atoms text "{label}" height {PF_LABEL_HEIGHT_A} '
            f"offset {offset}{style}",
        ])
    if labels:
        cxc_lines.append("rename #6 PF_Labels")

    e1, e2 = make_orthonormal_basis(axis)
    camera_matrix = np.column_stack((e1, e2, axis, origin * S))
    camera = ",".join(f"{v:.8g}" for v in camera_matrix.flat)
    cxc_lines.extend([
        f"view matrix camera {camera}",
        "view",
        "view name view_ring",
        "turn x 90; view; view name view_seam",
        "turn y 90; view; view name view_max_sep",
        "view view_ring",
    ])
    cxc_path = out / "visualize.cxc"
    cxc_path.write_text("\n".join(cxc_lines) + "\n", encoding="utf-8")

    files = {
        "chimerax_cxc": str(cxc_path),
        "chimerax_axis_bild": str(axis_path),
        "chimerax_pf_lines_bild": str(pf_path),
        "chimerax_links_bild": str(links_path),
        "chimerax_ref_bild": str(ref_path),
    }
    if snapshot is not None:
        files["chimerax_frame_dcd"] = str(snapshot)
    return files
