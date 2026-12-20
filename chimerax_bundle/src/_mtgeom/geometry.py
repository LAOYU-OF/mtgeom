"""A-E Geometry Engine, Parallel Transport Frame (PTF) Local Cross-Sections,
Opposite-PF Curvature Vector Decomposition, AA/CG Independent Q, and Whole-MT Summary Card.

Implements v6.1 Revisions 1 & 2 alongside frozen v6 A-E local metrics & whole-MT summaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Sequence
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from .curves import ProtofilamentCurve, calibrate_lattice_zigzag, dezigzag_segment, intersect_curve_with_plane

from .baselines import ContactCalibrationProfile, UserReferenceBaseline
from .io_readers import StructureTopology
from .topology import (
    MicrotubuleTopology,
    _angular_coverage_deg,
    make_orthonormal_basis,
    robust_circle_fit_2d,
)


# ---------------------------------------------------------------------------
# Basic geometric helpers: Kabsch alignment, 2D ellipse fit, Parallel Transport Frame
# ---------------------------------------------------------------------------

def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Rigid-body Kabsch SVD alignment (det R = +1) returning (rmsd, R, t) with mobile @ R.T + t."""
    P = np.asarray(mobile, dtype=np.float64)
    Q = np.asarray(target, dtype=np.float64)
    if len(P) == 0:
        return float("nan"), np.eye(3), np.zeros(3)
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    H = (P - p_mean).T @ (Q - q_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = q_mean - R @ p_mean
    aligned = P @ R.T + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - Q) ** 2, axis=1))))
    return rmsd, R, t


def wrap_angle_deg(angle_deg: float) -> float:
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def fit_ellipse_2d(xy: np.ndarray, ref_radius_nm: float) -> dict:
    """Fit 2D ellipse to cross-sectional points using Fitzgibbon direct algebraic + geometric check.

    Returns dict with semi-major `a_nm`, semi-minor `b_nm`, center `(xc, yc)`,
    angle `phi_rad`, `e_memet = 1 - b / R0`, `eta = a / b`, `flattening = 1 - b / a`, `fit_rmse_nm`.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 6:
        return {
            "valid": False,
            "a_nm": float("nan"),
            "b_nm": float("nan"),
            "xc_nm": float("nan"),
            "yc_nm": float("nan"),
            "phi_rad": float("nan"),
            "e_memet": float("nan"),
            "eta": float("nan"),
            "flattening": float("nan"),
            "fit_rmse_nm": float("nan"),
        }

    # Normalize coordinates for numerical stability
    mean = pts.mean(axis=0)
    scale = float(np.max(np.linalg.norm(pts - mean, axis=1))) + 1e-12
    x = (pts[:, 0] - mean[0]) / scale
    y = (pts[:, 1] - mean[1]) / scale

    # Fitzgibbon / Halir-Flusser direct least-squares ellipse fit
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1 = D1.T @ D1
    S2 = D1.T @ D2
    S3 = D2.T @ D2
    T = -np.linalg.pinv(S3) @ S2.T
    M = S1 + S2 @ T
    C1_inv = np.array([[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]])
    eigvals, eigvecs = np.linalg.eig(C1_inv @ M)
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)
    cond = 4.0 * eigvecs[0] * eigvecs[2] - eigvecs[1] ** 2
    valid_idx = np.where(cond > 1e-12)[0]

    a_nm = b_nm = xc_nm = yc_nm = phi = float("nan")
    ok = False
    if len(valid_idx) > 0:
        best = valid_idx[int(np.argmin(np.abs(eigvals[valid_idx])))]
        a1 = eigvecs[:, best]
        a2 = T @ a1
        A, B, C, D, E, F = a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]
        denom = B * B - 4.0 * A * C
        if denom < -1e-12:
            xc_n = (2.0 * C * D - B * E) / denom
            yc_n = (2.0 * A * E - B * D) / denom
            num = 2.0 * (A * E * E + C * D * D - B * D * E + denom * F)
            root = np.sqrt((A - C) ** 2 + B * B)
            t1 = num / (denom * (root - (A + C)))
            t2 = num / (denom * (-root - (A + C)))
            if t1 > 0 and t2 > 0:
                r1, r2 = np.sqrt(t1) * scale, np.sqrt(t2) * scale
                a_nm, b_nm = (float(max(r1, r2)), float(min(r1, r2)))
                xc_nm = float(xc_n * scale + mean[0])
                yc_nm = float(yc_n * scale + mean[1])
                principal_values, principal_axes = np.linalg.eigh([[A, B / 2], [B / 2, C]])
                # The conic coefficients can have either sign. The major axis has smaller absolute curvature.
                major = principal_axes[:, np.argmin(np.abs(principal_values))]
                phi = float(np.arctan2(major[1], major[0]))
                ok = (a_nm / (b_nm + 1e-12)) < 5.0 and 0.3 * ref_radius_nm <= b_nm <= 3.0 * ref_radius_nm

    if not ok:
        # Geometric fallback via centered covariance principal radii
        xc0, yc0, r0, _ = robust_circle_fit_2d(pts)
        rel = pts - np.array([xc0, yc0])
        cov = (rel.T @ rel) / len(pts)
        w, v = np.linalg.eigh(cov)
        w = np.maximum(w, 1e-6)
        # For uniform points on an ellipse, E[x'^2] = a^2/2, E[y'^2] = b^2/2
        b_nm = float(np.sqrt(2.0 * w[0]))
        a_nm = float(np.sqrt(2.0 * w[1]))
        xc_nm, yc_nm = xc0, yc0
        phi = float(np.arctan2(v[1, 1], v[0, 1]))

    # Compute geometric radial fit RMSE
    rel = pts - np.array([xc_nm, yc_nm])
    c_p, s_p = np.cos(-phi), np.sin(-phi)
    u = rel[:, 0] * c_p - rel[:, 1] * s_p
    v_c = rel[:, 0] * s_p + rel[:, 1] * c_p
    ang = np.arctan2(v_c / (b_nm + 1e-12), u / (a_nm + 1e-12))
    r_obs = np.hypot(u, v_c)
    r_mod = np.hypot(a_nm * np.cos(ang), b_nm * np.sin(ang))
    fit_rmse = float(np.sqrt(np.mean((r_obs - r_mod) ** 2)))

    e_memet = float(1.0 - b_nm / ref_radius_nm)
    eta = float(a_nm / (b_nm + 1e-12))
    flattening = float(1.0 - b_nm / (a_nm + 1e-12))
    return {
        "valid": True,
        "a_nm": a_nm,
        "b_nm": b_nm,
        "xc_nm": xc_nm,
        "yc_nm": yc_nm,
        "phi_rad": phi,
        "e_memet": e_memet,
        "eta": eta,
        "flattening": flattening,
        "fit_rmse_nm": fit_rmse,
    }


def _rodrigues_transport(t_prev: np.ndarray, t_next: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Parallel-transport `vec` from tangent `t_prev` to `t_next` via minimal rotation."""
    k = np.cross(t_prev, t_next)
    sin_th = float(np.linalg.norm(k))
    cos_th = float(np.clip(np.dot(t_prev, t_next), -1.0, 1.0))
    if sin_th < 1e-10:
        return vec.copy()
    k /= sin_th
    return vec * cos_th + np.cross(k, vec) * sin_th + k * np.dot(k, vec) * (1.0 - cos_th)


def build_parallel_transport_frames(
    centers_3d: np.ndarray,
    tangents_3d: np.ndarray,
    *,
    ref_e1: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate twist-free Parallel Transport Frame (N, B) along centerline tangents T."""
    K = len(centers_3d)
    N = np.zeros((K, 3), dtype=np.float64)
    B = np.zeros((K, 3), dtype=np.float64)
    if ref_e1 is not None:
        t0 = tangents_3d[0] / (np.linalg.norm(tangents_3d[0]) + 1e-12)
        n0 = ref_e1 - np.dot(ref_e1, t0) * t0
        if np.linalg.norm(n0) > 1e-8:
            n0 /= np.linalg.norm(n0)
            b0 = np.cross(t0, n0)
            b0 /= np.linalg.norm(b0) + 1e-12
        else:
            n0, b0 = make_orthonormal_basis(t0)
    else:
        n0, b0 = make_orthonormal_basis(tangents_3d[0])
    N[0], B[0] = n0, b0
    for m in range(1, K):
        n_m = _rodrigues_transport(tangents_3d[m - 1], tangents_3d[m], N[m - 1])
        n_m = n_m - np.dot(n_m, tangents_3d[m]) * tangents_3d[m]
        n_m /= np.linalg.norm(n_m) + 1e-12
        b_m = np.cross(tangents_3d[m], n_m)
        b_m /= np.linalg.norm(b_m) + 1e-12
        N[m], B[m] = n_m, b_m
    return N, B


def _intersect_polyline_with_plane(
    pts_3d: np.ndarray,
    plane_origin: np.ndarray,
    plane_normal: np.ndarray,
) -> Optional[np.ndarray]:
    """Find unique intersection of a contiguous 3D polyline with plane (x - O) . n = 0."""
    signed = (pts_3d - plane_origin) @ plane_normal
    best_pt: Optional[np.ndarray] = None
    best_dist = np.inf
    for k in range(len(pts_3d) - 1):
        s0, s1 = float(signed[k]), float(signed[k + 1])
        if (s0 <= 0.0 <= s1) or (s1 <= 0.0 <= s0):
            denom = s1 - s0
            t = 0.0 if abs(denom) < 1e-12 else (-s0 / denom)
            t = float(np.clip(t, 0.0, 1.0))
            cand = pts_3d[k] + t * (pts_3d[k + 1] - pts_3d[k])
            d = float(np.linalg.norm(cand - plane_origin))
            if d < best_dist:
                best_dist = d
                best_pt = cand
    return best_pt


# ---------------------------------------------------------------------------
# Pre-indexed Native Contacts (v6.1 Revision 2)
# ---------------------------------------------------------------------------

@dataclass
class PairNativeContacts:
    """Pre-indexed atom/bead index pairs forming native contacts at the reference frame."""

    idx_a: np.ndarray  # atom indices on monomer i
    idx_b: np.ndarray  # atom indices on monomer j
    r0_nm: np.ndarray  # reference pairwise distances (nm)


@dataclass
class LateralReferenceContacts:
    midpoints_nm: np.ndarray
    weights: np.ndarray
    weight_sum: float
    n_within_cutoff: int


@dataclass
class NativeContactBank:
    """Reference core lateral contact densities and native longitudinal contact indices."""

    profile: ContactCalibrationProfile
    lateral_contacts: dict[tuple[str, int], LateralReferenceContacts]
    lateral_core_indices: list[np.ndarray]
    longitudinal_contacts: dict[tuple[int, int], PairNativeContacts]  # (mon_minus, mon_plus) -> contacts
    monomer_atom_indices: Optional[list[np.ndarray]] = None
    mean_native_pair_contacts: float = float("nan")


def _scan_lateral_contacts(
    tree_a: cKDTree, tree_b: cKDTree, cutoff: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    pairs = tree_a.sparse_distance_matrix(tree_b, cutoff + 0.35, output_type="ndarray")
    distances = pairs["v"]
    weights = 1.0 / (1.0 + np.exp(25.0 * (distances - cutoff)))
    midpoints = 0.5 * (tree_a.data[pairs["i"]] + tree_b.data[pairs["j"]])
    return midpoints, weights, int(np.count_nonzero(distances <= cutoff))


def build_native_contact_bank(
    structure: StructureTopology,
    topology: MicrotubuleTopology,
    profile: ContactCalibrationProfile,
    ref_coords_nm: Optional[np.ndarray] = None,
) -> NativeContactBank:
    """Build smooth lateral reference densities and native longitudinal pairs via cKDTree."""
    xyz = structure.coords_nm if ref_coords_nm is None else ref_coords_nm
    cutoff = float(profile.native_contact_cutoff)

    # Pre-cache all backbone atom indices per monomer (full monomer backbone for interface contacts,
    # independent of CTT centroid trimming!)
    mon_bb = [m.atom_indices for m in structure.monomers]
    mon_trees = [cKDTree(xyz[idx]) for idx in mon_bb]

    def _pair_contacts(mi: int, mj: int) -> PairNativeContacts:
        ia_all = mon_bb[mi]
        ib_all = mon_bb[mj]
        pairs = mon_trees[mi].query_ball_tree(mon_trees[mj], r=cutoff)
        a_list: list[int] = []
        b_list: list[int] = []
        r0_list: list[float] = []
        for loc_a, loc_bs in enumerate(pairs):
            if not loc_bs:
                continue
            ga = int(ia_all[loc_a])
            pa = xyz[ga]
            for loc_b in loc_bs:
                gb = int(ib_all[loc_b])
                d = float(np.linalg.norm(xyz[gb] - pa))
                if d <= cutoff:
                    a_list.append(ga)
                    b_list.append(gb)
                    r0_list.append(d)
        return PairNativeContacts(
            idx_a=np.array(a_list, dtype=np.int64),
            idx_b=np.array(b_list, dtype=np.int64),
            r0_nm=np.array(r0_list, dtype=np.float64),
        )

    core_indices = [
        m.atom_indices[m.selected_mask] if np.any(m.selected_mask) else m.atom_indices
        for m in structure.monomers
    ]
    core_trees = [cKDTree(xyz[idx]) for idx in core_indices]
    lat_bank: dict[tuple[str, int], LateralReferenceContacts] = {}
    lat_counts: list[int] = []
    for ifc in topology.interfaces:
        if ifc.kind != "native_interface":
            continue
        for p in ifc.pairs:
            i, j = p.monomer_i, p.monomer_j
            midpoints, weights, n_core = _scan_lateral_contacts(core_trees[i], core_trees[j], cutoff)
            lat_bank[(ifc.interface_id, p.axial_rank)] = LateralReferenceContacts(
                midpoints, weights, float(weights.sum()), n_core,
            )
            # The separate neo-contact density metric uses full-backbone counts.
            n_full = mon_trees[i].count_neighbors(mon_trees[j], cutoff)
            if n_full > 0:
                lat_counts.append(n_full)

    long_bank: dict[tuple[int, int], PairNativeContacts] = {}
    for lp in topology.longitudinal_pairs:
        long_bank[(lp.monomer_minus, lp.monomer_plus)] = _pair_contacts(lp.monomer_minus, lp.monomer_plus)

    mean_lat_c = float(np.mean(lat_counts)) if lat_counts else float("nan")

    return NativeContactBank(
        profile=profile,
        lateral_contacts=lat_bank,
        lateral_core_indices=core_indices,
        longitudinal_contacts=long_bank,
        monomer_atom_indices=mon_bb,
        mean_native_pair_contacts=mean_lat_c,
    )


def _evaluate_contact_q_array(
    coords_nm: np.ndarray,
    contacts: PairNativeContacts,
    profile: ContactCalibrationProfile,
) -> tuple[np.ndarray, float, float, int]:
    """Return (per_contact_q, Q_smooth, Q_hard, n_native_contacts) via Best-Hummer-Eaton formula."""
    n_c = len(contacts.r0_nm)
    if n_c == 0:
        return np.empty(0, dtype=np.float64), float("nan"), float("nan"), 0
    r = np.linalg.norm(coords_nm[contacts.idx_b] - coords_nm[contacts.idx_a], axis=1)
    exponent = np.clip(profile.beta_Q * (r - profile.lambda_Q * contacts.r0_nm), -60.0, 60.0)
    q_each = 1.0 / (1.0 + np.exp(exponent))
    q_smooth = float(np.mean(q_each))
    q_hard = float(np.mean(r <= profile.lambda_Q * profile.native_contact_cutoff))
    return q_each, q_smooth, q_hard, n_c


def evaluate_contact_q(
    coords_nm: np.ndarray,
    contacts: PairNativeContacts,
    profile: ContactCalibrationProfile,
) -> tuple[float, float, int]:
    """Return (Q_smooth, Q_hard, n_native_contacts) via Best-Hummer-Eaton formula."""
    _, q_smooth, q_hard, n_c = _evaluate_contact_q_array(coords_nm, contacts, profile)
    return q_smooth, q_hard, n_c


def _group_contiguous_pair_runs(
    pair_rows: list[dict],
    ref_z_by_rank: dict[int, float],
    ref_monomer_rise_nm: float,
) -> list[list[dict]]:
    """Split lateral pairs along an interface into physically contiguous axial runs.

    Never bridges across missing/deleted monomer gaps or internal vacancies:
    a new run starts whenever consecutive pair axial spacing exceeds 1.6 * ref_monomer_rise_nm
    in either reference or current coordinates.
    """
    valid = [r for r in pair_rows if np.isfinite(r.get("axial_position_nm", np.nan))]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda r: (int(r["axial_rank"]), float(r["axial_position_nm"])))
    rise = float(ref_monomer_rise_nm) if (np.isfinite(ref_monomer_rise_nm) and ref_monomer_rise_nm > 0) else 4.07
    gap_thresh = 1.6 * rise

    runs: list[list[dict]] = [[ordered[0]]]
    for prev, curr in zip(ordered[:-1], ordered[1:]):
        dz_cur = abs(float(curr["axial_position_nm"]) - float(prev["axial_position_nm"]))
        rk_prev = int(prev["axial_rank"])
        rk_curr = int(curr["axial_rank"])
        dz_ref = (
            abs(ref_z_by_rank[rk_curr] - ref_z_by_rank[rk_prev])
            if (rk_prev in ref_z_by_rank and rk_curr in ref_z_by_rank)
            else dz_cur
        )
        if dz_cur > gap_thresh or dz_ref > gap_thresh:
            runs.append([curr])
        else:
            runs[-1].append(curr)
    return runs


def _build_interface_axial_profiles(
    pair_rows: list[dict],
    ref_z_by_rank: dict[int, float],
    contact_z_q_by_rank: dict[int, tuple[np.ndarray, np.ndarray]],
    ref_monomer_rise_nm: float,
    *,
    ref_contact_z_q_by_rank: dict[int, tuple[np.ndarray, np.ndarray]],
    dz_grid_nm: float = 0.35,
    sigma_factor: float = 0.45,
) -> tuple[list[dict], list[dict]]:
    """Build smooth continuous axial profiles along each physically contiguous run.

    Returns (axial_q_profile, axial_d_perp_profile), where each is a list of segment dicts
    `{"z_nm": [...], "q"|"d_perp_nm": [...], "z_lo_nm": ..., "z_hi_nm": ..., "n_contacts": ..., "n_pairs": ...}`.
    """
    rise = float(ref_monomer_rise_nm) if (np.isfinite(ref_monomer_rise_nm) and ref_monomer_rise_nm > 0) else 4.07
    sigma_z = max(0.25, float(sigma_factor) * rise)
    runs = _group_contiguous_pair_runs(pair_rows, ref_z_by_rank, rise)
    if not runs:
        return [], []

    q_segments: list[dict] = []
    d_segments: list[dict] = []

    for run in runs:
        zs_pair = np.array([float(r["axial_position_nm"]) for r in run], dtype=np.float64)
        ds_pair = np.array([float(r["d_perp_nm"]) for r in run], dtype=np.float64)
        z_lo = float(zs_pair.min() - 0.5 * rise)
        z_hi = float(zs_pair.max() + 0.5 * rise)
        n_grid = max(8, int(round((z_hi - z_lo) / max(0.1, float(dz_grid_nm)))) + 1)
        z_grid = np.linspace(z_lo, z_hi, n_grid)

        # Smooth d_perp(z) along this contiguous run (always available even in static self-only mode)
        finite_d = np.isfinite(ds_pair)
        if np.any(finite_d):
            zf = zs_pair[finite_d]
            df = ds_pair[finite_d]
            order = np.argsort(zf)
            zf, df = zf[order], df[order]
            if len(zf) == 1:
                d_grid = np.full_like(z_grid, df[0])
            else:
                # Gaussian-smoothed or PCHIP monotone interpolation over contiguous pairs
                from scipy.interpolate import PchipInterpolator
                # Deduplicate identical z values if any
                u_z, u_inv = np.unique(zf, return_inverse=True)
                if len(u_z) == 1:
                    d_grid = np.full_like(z_grid, float(np.mean(df)))
                else:
                    u_d = np.array([float(np.mean(df[u_inv == k])) for k in range(len(u_z))], dtype=np.float64)
                    interp = PchipInterpolator(u_z, u_d, extrapolate=False)
                    z_clamped = np.clip(z_grid, u_z[0], u_z[-1])
                    d_grid = interp(z_clamped)
            d_segments.append(
                {
                    "z_nm": [round(float(v), 4) for v in z_grid],
                    "d_perp_nm": [round(float(v), 4) for v in d_grid],
                    "z_lo_nm": round(z_lo, 4),
                    "z_hi_nm": round(z_hi, 4),
                    "n_pairs": len(run),
                }
            )

        # Normalize the smooth contact density by the reference on this same run.
        ranks = [int(r["axial_rank"]) for r in run]
        ref_samples = [ref_contact_z_q_by_rank[rk] for rk in ranks if rk in ref_contact_z_q_by_rank]
        if ref_samples:
            samples = [contact_z_q_by_rank[rk] for rk in ranks if rk in contact_z_q_by_rank]

            def density(contact_samples: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
                rho = np.zeros_like(z_grid)
                for contact_z, contact_weights in contact_samples:
                    diff = (z_grid[:, None] - contact_z[None, :]) / sigma_z
                    rho += np.sum(np.exp(-0.5 * diff * diff) * contact_weights, axis=1)
                return rho

            rho_ref = density(ref_samples)
            q_grid = np.divide(density(samples), rho_ref, out=np.full_like(rho_ref, np.nan), where=rho_ref > 0)
            q_grid = np.clip(q_grid, 0.0, 1.0)
            q_segments.append(
                {
                    "z_nm": [round(float(v), 4) for v in z_grid],
                    "q": [round(float(v), 5) for v in q_grid],
                    "z_lo_nm": round(z_lo, 4),
                    "z_hi_nm": round(z_hi, 4),
                    "n_contacts": sum(len(z) for z, _ in samples),
                    "n_pairs": len(run),
                    "sigma_z_nm": round(sigma_z, 4),
                }
            )
        else:
            # Fallback if Q_lat exists at pair level without per-bead contacts
            qs_pair = np.array([float(r["Q_lat"]) for r in run], dtype=np.float64)
            finite_q = np.isfinite(qs_pair)
            if np.any(finite_q):
                zf = zs_pair[finite_q]
                qf = qs_pair[finite_q]
                diff = (z_grid[:, None] - zf[None, :]) / (0.55 * rise)
                weights = np.exp(-0.5 * diff * diff)
                w_sum = np.sum(weights, axis=1)
                q_grid = np.clip((weights @ qf) / np.maximum(w_sum, 1e-12), 0.0, 1.0)
                q_segments.append(
                    {
                        "z_nm": [round(float(v), 4) for v in z_grid],
                        "q": [round(float(v), 5) for v in q_grid],
                        "z_lo_nm": round(z_lo, 4),
                        "z_hi_nm": round(z_hi, 4),
                        "n_contacts": 0,
                        "n_pairs": len(run),
                        "sigma_z_nm": round(0.55 * rise, 4),
                    }
                )

    return q_segments, d_segments


def _identify_cross_gap_boundaries(
    topology: MicrotubuleTopology,
    pts: np.ndarray,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    rise_nm: float,
) -> list[dict]:
    """Identify all cross-gap boundary pairs (open_boundary interfaces + truncated PF flanking pairs)."""
    rep = topology.integrity_report
    est_n = max(1, int(rep.estimated_lattice_pf_count))
    pf_by_id = {pf.pf_id: pf for pf in topology.protofilaments}
    slot_to_pf = {pf.slot_idx: pf for pf in topology.protofilaments}
    rise = float(rise_nm) if (np.isfinite(rise_nm) and rise_nm > 0) else 4.07

    candidates: list[dict] = []
    seen_pairs: dict[frozenset[int], dict] = {}

    # 1. Whole-PF missing open_boundary interfaces (e.g. G08 PF07-PF09 across missing PF08)
    for ifc in topology.interfaces:
        if ifc.kind != "open_boundary":
            continue
        pfa = pf_by_id.get(ifc.pf_i)
        pfb = pf_by_id.get(ifc.pf_j)
        if pfa is None or pfb is None:
            continue
        za = (pts[pfa.monomer_indices] - origin) @ axis_unit
        zb = (pts[pfb.monomer_indices] - origin) @ axis_unit
        ov_lo = max(float(za.min()), float(zb.min()))
        ov_hi = min(float(za.max()), float(zb.max()))
        if ov_hi <= ov_lo:
            ov_lo = min(float(za.min()), float(zb.min()))
            ov_hi = max(float(za.max()), float(zb.max()))
        absent = [((ifc.slot_i + step) % est_n) + 1 for step in range(1, max(1, int(ifc.missing_slots)) + 1)]
        rec = {
            "interface_id": ifc.interface_id,
            "pf_i": int(ifc.pf_i),
            "pf_j": int(ifc.pf_j),
            "absent_pf_ids": absent,
            "source_kind": "open_boundary",
            "missing_end": "full",
            "gap_z_range_nm": [ov_lo - 0.5 * rise, ov_hi + 0.5 * rise],
        }
        key = frozenset((rec["pf_i"], rec["pf_j"]))
        seen_pairs[key] = rec
        candidates.append(rec)

    # 2. Truncated protofilaments (e.g. G24 PF13 missing +end -> flanking PF12 & PF01)
    for tr in list(getattr(rep, "truncated_protofilaments", []) or []):
        slot = int(tr["slot_idx"])
        pid_tr = int(tr["pf_id"])
        m_lo, m_hi = float(tr["missing_z_range_nm"][0]), float(tr["missing_z_range_nm"][1])
        if m_hi - m_lo < 0.5 * rise:
            continue
        pf_prev = None
        for step in range(1, est_n):
            cand = slot_to_pf.get((slot - step) % est_n)
            if cand is not None and cand.pf_id != pid_tr:
                pf_prev = cand
                break
        pf_next = None
        for step in range(1, est_n):
            cand = slot_to_pf.get((slot + step) % est_n)
            if cand is not None and cand.pf_id != pid_tr:
                pf_next = cand
                break
        if pf_prev is None or pf_next is None or pf_prev.pf_id == pf_next.pf_id:
            continue
        key = frozenset((pf_prev.pf_id, pf_next.pf_id))
        if key in seen_pairs:
            existing = seen_pairs[key]
            if pid_tr not in existing["absent_pf_ids"]:
                existing["absent_pf_ids"].append(pid_tr)
            existing["gap_z_range_nm"] = [
                min(existing["gap_z_range_nm"][0], m_lo),
                max(existing["gap_z_range_nm"][1], m_hi),
            ]
        else:
            rec = {
                "interface_id": f"PF{pf_prev.pf_id:02d}-PF{pf_next.pf_id:02d}",
                "pf_i": int(pf_prev.pf_id),
                "pf_j": int(pf_next.pf_id),
                "absent_pf_ids": [pid_tr],
                "source_kind": "truncated_pf",
                "missing_end": str(tr.get("missing_end", "plus")),
                "gap_z_range_nm": [m_lo, m_hi],
            }
            seen_pairs[key] = rec
            candidates.append(rec)

    return candidates


def _evaluate_cross_gap_closure(
    topology: MicrotubuleTopology,
    pts: np.ndarray,
    full_coords_nm: Optional[np.ndarray],
    monomer_atom_indices: Optional[Sequence[np.ndarray]],
    origin: np.ndarray,
    axis_unit: np.ndarray,
    *,
    rise_nm: float,
    contact_bank: Optional[NativeContactBank],
    contact_profile: Optional[ContactCalibrationProfile],
    dz_grid_nm: float = 0.35,
    sigma_factor: float = 0.45,
) -> list[dict]:
    """Measure de novo cross-gap closure contacts C_new(z) = rho_new(z) / rho_native_ref
    across missing or truncated protofilament slots.
    """
    rise = float(rise_nm) if (np.isfinite(rise_nm) and rise_nm > 0) else 4.07
    boundaries = _identify_cross_gap_boundaries(topology, pts, origin, axis_unit, rise)
    if not boundaries or full_coords_nm is None:
        return []

    mon_bb = monomer_atom_indices
    if mon_bb is None and contact_bank is not None:
        mon_bb = contact_bank.monomer_atom_indices
    if mon_bb is None:
        return []

    prof = contact_profile or (contact_bank.profile if contact_bank is not None else None)
    cutoff = float(prof.native_contact_cutoff) if prof is not None else 1.10

    # Reference native lateral contact linear density rho_native_ref (contacts / nm) from user's own baseline
    mean_native_c = float("nan")
    if contact_bank is not None:
        if np.isfinite(contact_bank.mean_native_pair_contacts) and contact_bank.mean_native_pair_contacts > 0:
            mean_native_c = float(contact_bank.mean_native_pair_contacts)
    else:
        # Static self-only fallback: measure mean lateral contacts across intact native pairs in current frame
        self_counts: list[int] = []
        tree_cache_ref: dict[int, cKDTree] = {}
        for ifc in topology.interfaces:
            if ifc.kind != "native_interface":
                continue
            for p in ifc.pairs:
                mi, mj = int(p.monomer_i), int(p.monomer_j)
                if np.linalg.norm(pts[mj] - pts[mi]) > 10.0:
                    continue
                if mi not in tree_cache_ref:
                    tree_cache_ref[mi] = cKDTree(full_coords_nm[mon_bb[mi]])
                if mj not in tree_cache_ref:
                    tree_cache_ref[mj] = cKDTree(full_coords_nm[mon_bb[mj]])
                hits = tree_cache_ref[mi].query_ball_tree(tree_cache_ref[mj], r=cutoff)
                n_h = sum(len(bs) for bs in hits)
                if n_h > 0:
                    self_counts.append(n_h)
        if self_counts:
            mean_native_c = float(np.mean(self_counts))

    rho_native_ref = (mean_native_c / rise) if (np.isfinite(mean_native_c) and mean_native_c > 0) else float("nan")
    sigma_z = max(0.25, float(sigma_factor) * rise)
    pf_by_id = {pf.pf_id: pf for pf in topology.protofilaments}

    results: list[dict] = []
    tree_cache: dict[int, cKDTree] = {}

    for b in boundaries:
        pfa = pf_by_id.get(b["pf_i"])
        pfb = pf_by_id.get(b["pf_j"])
        if pfa is None or pfb is None:
            continue
        za_all = (pts[pfa.monomer_indices] - origin) @ axis_unit
        zb_all = (pts[pfb.monomer_indices] - origin) @ axis_unit
        raw_lo, raw_hi = float(b["gap_z_range_nm"][0]), float(b["gap_z_range_nm"][1])
        m_end = b["missing_end"]

        # Select flanking monomers lying inside the gap span (strictly excluding where truncated PF is present)
        if b["source_kind"] == "open_boundary":
            mons_a = list(pfa.monomer_indices)
            mons_b = list(pfb.monomer_indices)
            grid_lo, grid_hi = raw_lo, raw_hi
        elif m_end == "plus":
            z_cut_lo = raw_lo + 0.10 * rise
            mons_a = [m for m, zm in zip(pfa.monomer_indices, za_all) if float(zm) >= z_cut_lo]
            mons_b = [m for m, zm in zip(pfb.monomer_indices, zb_all) if float(zm) >= z_cut_lo]
            max_flank_z = max(
                [raw_hi]
                + [float(zm) + 0.5 * rise for zm in za_all if float(zm) >= z_cut_lo]
                + [float(zm) + 0.5 * rise for zm in zb_all if float(zm) >= z_cut_lo]
            )
            grid_lo, grid_hi = raw_lo, max_flank_z
        elif m_end == "minus":
            z_cut_hi = raw_hi - 0.10 * rise
            mons_a = [m for m, zm in zip(pfa.monomer_indices, za_all) if float(zm) <= z_cut_hi]
            mons_b = [m for m, zm in zip(pfb.monomer_indices, zb_all) if float(zm) <= z_cut_hi]
            min_flank_z = min(
                [raw_lo]
                + [float(zm) - 0.5 * rise for zm in za_all if float(zm) <= z_cut_hi]
                + [float(zm) - 0.5 * rise for zm in zb_all if float(zm) <= z_cut_hi]
            )
            grid_lo, grid_hi = min_flank_z, raw_hi
        else:
            mons_a = [m for m, zm in zip(pfa.monomer_indices, za_all) if raw_lo - 0.25 * rise <= float(zm) <= raw_hi + 0.25 * rise]
            mons_b = [m for m, zm in zip(pfb.monomer_indices, zb_all) if raw_lo - 0.25 * rise <= float(zm) <= raw_hi + 0.25 * rise]
            grid_lo, grid_hi = raw_lo, raw_hi

        all_contact_z: list[float] = []
        closure_pairs: list[dict] = []
        min_gap_d_perp_matched = float("inf")
        min_gap_d_perp_all = float("inf")

        for ma in mons_a:
            pa = pts[ma]
            ia_all = mon_bb[ma]
            for mb in mons_b:
                pb = pts[mb]
                dr = pb - pa
                dz_ab = float(np.dot(dr, axis_unit))
                d_perp_ab = float(np.linalg.norm(dr - dz_ab * axis_unit))
                if d_perp_ab < min_gap_d_perp_all:
                    min_gap_d_perp_all = d_perp_ab
                if abs(dz_ab) <= 1.25 * rise and d_perp_ab < min_gap_d_perp_matched:
                    min_gap_d_perp_matched = d_perp_ab
                # Generous centroid distance pre-filter (tubulin monomer max radius ~2.8 nm)
                if float(np.linalg.norm(dr)) > 10.0:
                    continue
                if ma not in tree_cache:
                    tree_cache[ma] = cKDTree(full_coords_nm[ia_all])
                ib_all = mon_bb[mb]
                if mb not in tree_cache:
                    tree_cache[mb] = cKDTree(full_coords_nm[ib_all])
                hits = tree_cache[ma].query_ball_tree(tree_cache[mb], r=cutoff)
                n_pair_c = 0
                for loc_a, loc_bs in enumerate(hits):
                    if not loc_bs:
                        continue
                    ra = full_coords_nm[int(ia_all[loc_a])]
                    for loc_b in loc_bs:
                        rb = full_coords_nm[int(ib_all[loc_b])]
                        mid_c = 0.5 * (ra + rb)
                        all_contact_z.append(float((mid_c - origin) @ axis_unit))
                        n_pair_c += 1
                if n_pair_c >= 3:
                    mid_m = 0.5 * (pa + pb)
                    closure_pairs.append(
                        {
                            "monomer_i": int(ma),
                            "monomer_j": int(mb),
                            "axial_position_nm": float((mid_m - origin) @ axis_unit),
                            "n_contacts": int(n_pair_c),
                            "c_new_pair": (
                                float(n_pair_c / mean_native_c)
                                if (np.isfinite(mean_native_c) and mean_native_c > 0)
                                else float("nan")
                            ),
                            "d_perp_nm": d_perp_ab,
                            "pos_i_nm": [float(v) for v in pa],
                            "pos_j_nm": [float(v) for v in pb],
                        }
                    )

        min_gap_d_perp = (
            min_gap_d_perp_matched
            if np.isfinite(min_gap_d_perp_matched)
            else (min_gap_d_perp_all if np.isfinite(min_gap_d_perp_all) else float("nan"))
        )

        closure_pairs.sort(key=lambda r: r["axial_position_nm"])
        n_grid = max(8, int(round((grid_hi - grid_lo) / max(0.1, float(dz_grid_nm)))) + 1)
        z_grid = np.linspace(grid_lo, grid_hi, n_grid)
        if all_contact_z:
            cz_arr = np.asarray(all_contact_z, dtype=np.float64)
            norm_const = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_z)
            diff = (z_grid[:, None] - cz_arr[None, :]) / sigma_z
            rho_grid = norm_const * np.sum(np.exp(-0.5 * diff * diff), axis=1)
            c_new_grid = (
                rho_grid / rho_native_ref
                if (np.isfinite(rho_native_ref) and rho_native_ref > 0)
                else np.zeros_like(rho_grid)
            )
        else:
            rho_grid = np.zeros_like(z_grid)
            c_new_grid = np.zeros_like(z_grid)

        results.append(
            {
                "interface_id": b["interface_id"],
                "pf_i": int(b["pf_i"]),
                "pf_j": int(b["pf_j"]),
                "absent_pf_ids": list(b["absent_pf_ids"]),
                "source_kind": b["source_kind"],
                "gap_z_range_nm": [round(grid_lo, 4), round(grid_hi, 4)],
                "n_closure_contacts": int(len(all_contact_z)),
                "min_gap_d_perp_nm": round(float(min_gap_d_perp), 4) if np.isfinite(min_gap_d_perp) else float("nan"),
                "rho_native_ref_per_nm": round(rho_native_ref, 4) if np.isfinite(rho_native_ref) else float("nan"),
                "c_new_max": round(float(np.max(c_new_grid)), 4) if len(c_new_grid) else 0.0,
                "closure_profile": {
                    "z_nm": [round(float(v), 4) for v in z_grid],
                    "c_new": [round(float(v), 5) for v in c_new_grid],
                    "rho_per_nm": [round(float(v), 5) for v in rho_grid],
                    "sigma_z_nm": round(sigma_z, 4),
                },
                "closure_pairs": closure_pairs,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Core Per-Frame Geometry Evaluation
# ---------------------------------------------------------------------------

def _pf_quadratic_curvature_2d(
    pts_3d: np.ndarray,
    origin: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    axis_unit: np.ndarray,
) -> Optional[np.ndarray]:
    """Fit de-zig-zagged quadratic transverse curve (x(z), y(z)) -> 2D curvature vector (kx, ky).

    To eliminate the intrinsic ~3 deg alpha/beta zig-zag, fits even-indexed and odd-indexed
    sub-sequences separately (each sub-sequence contains same-type monomers) and averages their
    second derivatives. Requires >= 5 contiguous monomers so at least one sub-sequence has >= 3 pts.
    """
    n = len(pts_3d)
    if n < 5:
        return None
    rel = pts_3d - origin
    x = rel @ e1
    y = rel @ e2
    z = rel @ axis_unit

    def _fit_sub(idx: np.ndarray) -> Optional[np.ndarray]:
        if len(idx) < 3:
            return None
        zs = z[idx] - z[idx].mean()
        if np.ptp(zs) < 1.0:
            return None
        A = np.column_stack([np.ones_like(zs), zs, 0.5 * zs * zs])
        cx, _, _, _ = np.linalg.lstsq(A, x[idx], rcond=None)
        cy, _, _, _ = np.linalg.lstsq(A, y[idx], rcond=None)
        # Curvature correction for slope: kappa = x'' / (1 + x'^2 + y'^2)^(3/2)
        slope_factor = (1.0 + cx[1] ** 2 + cy[1] ** 2) ** 1.5
        return np.array([cx[2] / slope_factor, cy[2] / slope_factor], dtype=np.float64)

    even_k = _fit_sub(np.arange(0, n, 2))
    odd_k = _fit_sub(np.arange(1, n, 2))
    valid = [k for k in (even_k, odd_k) if k is not None]
    if not valid:
        return None
    return np.mean(valid, axis=0)


def decompose_opposite_pf_curvature(
    pf_kappas: dict[int, np.ndarray],
    pf_radial_2d: dict[int, np.ndarray],
    pf_azimuths_rad: dict[int, float],
) -> dict:
    """Huber-robust whole-ring opposite-PF curvature decomposition:

        kappa_i = kappa_shaft + kappa_sym * e_{r,i} + eps_i

    Requires azimuthal coverage > 180 deg and >= 4 valid PFs (true opposite PFs present).
    """
    valid_ids = sorted(pf_kappas.keys())
    if len(valid_ids) < 4:
        return {
            "available": False,
            "reason": "fewer_than_4_valid_protofilaments",
            "kappa_shaft_vec_nm_inv": [float("nan"), float("nan")],
            "kappa_shaft_mag_nm_inv": float("nan"),
            "bend_radius_nm": float("nan"),
            "bend_plane_deg": float("nan"),
            "kappa_sym_nm_inv": float("nan"),
            "opposite_cosine_consistency": float("nan"),
            "per_pf_residual_nm_inv": {},
        }

    cov = _angular_coverage_deg(np.array([pf_azimuths_rad[pid] for pid in valid_ids]))
    if cov <= 180.0:
        return {
            "available": False,
            "reason": "no_opposite_protofilaments_coverage_le_180deg",
            "kappa_shaft_vec_nm_inv": [float("nan"), float("nan")],
            "kappa_shaft_mag_nm_inv": float("nan"),
            "bend_radius_nm": float("nan"),
            "bend_plane_deg": float("nan"),
            "kappa_sym_nm_inv": float("nan"),
            "opposite_cosine_consistency": float("nan"),
            "per_pf_residual_nm_inv": {},
        }

    # Stack 2*N linear equations for 3 unknowns [kx_shaft, ky_shaft, k_sym]
    rows_A = []
    rows_y = []
    for pid in valid_ids:
        er = pf_radial_2d[pid]
        kv = pf_kappas[pid]
        rows_A.append([1.0, 0.0, er[0]])
        rows_y.append(kv[0])
        rows_A.append([0.0, 1.0, er[1]])
        rows_y.append(kv[1])
    A = np.asarray(rows_A, dtype=np.float64)
    y = np.asarray(rows_y, dtype=np.float64)

    x0, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    res = least_squares(lambda p: A @ p - y, x0=x0, loss="huber", f_scale=0.005, max_nfev=200)
    kx_s, ky_s, k_sym = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    k_shaft_vec = np.array([kx_s, ky_s], dtype=np.float64)
    k_shaft_mag = float(np.linalg.norm(k_shaft_vec))
    bend_radius = float(1.0 / k_shaft_mag) if k_shaft_mag > 1e-6 else float("inf")
    bend_plane_deg = float(np.rad2deg(np.arctan2(ky_s, kx_s))) if k_shaft_mag > 1e-6 else float("nan")

    # Per-PF local asymmetric residual magnitude
    per_pf_res: dict[int, float] = {}
    for pid in valid_ids:
        pred = k_shaft_vec + k_sym * pf_radial_2d[pid]
        per_pf_res[pid] = float(np.linalg.norm(pf_kappas[pid] - pred))

    # Opposite-pair cosine consistency check (verify both sides of the tube bend in same 3D direction)
    opp_cos: list[float] = []
    for pid in valid_ids:
        az = pf_azimuths_rad[pid]
        opps = [
            oid for oid in valid_ids
            if abs(abs(np.arctan2(np.sin(pf_azimuths_rad[oid] - az), np.cos(pf_azimuths_rad[oid] - az))) - np.pi)
            <= np.deg2rad(30.0)
        ]
        if not opps:
            continue
        k_opp = np.mean([pf_kappas[oid] for oid in opps], axis=0)
        n1, n2 = float(np.linalg.norm(pf_kappas[pid])), float(np.linalg.norm(k_opp))
        if n1 > 1e-4 and n2 > 1e-4:
            opp_cos.append(float(np.dot(pf_kappas[pid], k_opp) / (n1 * n2)))

    return {
        "available": True,
        "reason": "ok",
        "kappa_shaft_vec_nm_inv": [kx_s, ky_s],
        "kappa_shaft_mag_nm_inv": k_shaft_mag,
        "bend_radius_nm": bend_radius,
        "bend_plane_deg": bend_plane_deg,
        "kappa_sym_nm_inv": k_sym,
        "opposite_cosine_consistency": float(np.mean(opp_cos)) if opp_cos else float("nan"),
        "per_pf_residual_nm_inv": per_pf_res,
    }


class _StraightFrame:
    def __init__(self, origin, tangent, n, b):
        self.origin, self.tangent, self.n, self.b = origin, tangent, n, b

    def at_point(self, point):
        c = self.origin + np.dot(point - self.origin, self.tangent) * self.tangent
        return c, self.tangent, self.n, self.b


class _PolynomialFrame:
    """Polynomial on its fitted interval, with linear tangent extension."""
    def __init__(self, s, coeffs, mean, tangents, normals):
        self.s, self.coeffs, self.mean = s, coeffs, mean
        self.tangents, self.normals = tangents, normals

    def _center(self, s):
        return np.array([np.polyval(c, s - self.mean) for c in self.coeffs])

    def at_point(self, point):
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(lambda s: np.sum((self._center(s) - point) ** 2), bounds=(self.s[0], self.s[-1]), method='bounded')
        s = float(result.x)
        c = self._center(s)
        d = np.array([np.polyval(np.polyder(p), s - self.mean) for p in self.coeffs])
        t = d / np.linalg.norm(d)
        if s - self.s[0] < 1e-4 or self.s[-1] - s < 1e-4:
            endpoint = 0 if s - self.s[0] < 1e-4 else -1
            c = self._center(self.s[endpoint])
            t = self.tangents[endpoint]
            delta = float(np.dot(point - c, t))
            if (endpoint == 0 and delta < 0) or (endpoint == -1 and delta > 0):
                c = c + delta * t
            else:
                c = self._center(s)
        idx = int(np.argmin(abs(self.s - s)))
        n = _rodrigues_transport(self.tangents[idx], t, self.normals[idx])
        n -= np.dot(n, t) * t
        n /= np.linalg.norm(n)
        return c, t, n, np.cross(t, n)


def _largest_intact_arc(points, interfaces, z, topology, rise):
    if not points:
        return set()
    if interfaces is None:
        return set(points)
    adjacency = {pid: set() for pid in points}
    for interface in interfaces:
        a, b = interface['pf_i'], interface['pf_j']
        if a not in points or b not in points or interface['kind'] != 'native_interface':
            continue
        separated = [p for p in interface['pairs'] if p['state'] == 'separated']
        if any(abs(p['axial_position_nm'] - z) <= rise for p in separated) or (separated and len(separated) == len(interface['pairs'])):
            continue
        adjacency[a].add(b)
        adjacency[b].add(a)
    components = []
    remaining = set(points)
    while remaining:
        stack = [next(iter(remaining))]
        component = set()
        while stack:
            p = stack.pop()
            if p in component:
                continue
            component.add(p)
            stack.extend(adjacency[p] - component)
        remaining -= component
        components.append(component)
    return max(components, key=len)


def _intact_coverage(ids, topology, interfaces=None, z=0.0, rise=4.1):
    count = max(1, topology.integrity_report.estimated_lattice_pf_count)
    if len(ids) == count:
        broken = any(i['kind'] != 'native_interface' or any(p['state'] == 'separated' and abs(p['axial_position_nm'] - z) <= rise for p in i['pairs']) for i in (interfaces or []))
        return 360.0 if not broken else (count - 1) * 360.0 / count
    return max(0.0, (len(ids) - 1) * 360.0 / count)


def _slice_intersections(centroids_nm, topology, center, normal, curves=None):
    points = {}
    for pf in topology.protofilaments:
        if curves is not None and pf.pf_id in curves:
            hits = [intersect_curve_with_plane(c, center, normal) for _, c in curves[pf.pf_id]]
            hits = [p for p in hits if p is not None]
            if hits:
                points[pf.pf_id] = min(hits, key=lambda p: np.linalg.norm(p - center))
            continue
        for segment in pf.contiguous_segments:
            if len(segment) < 2:
                continue
            hit = _intersect_polyline_with_plane(centroids_nm[segment], center, normal)
            if hit is not None:
                points[pf.pf_id] = hit
                break
    return points


def _compute_cross_sections(
    centroids_nm: np.ndarray,
    topology: MicrotubuleTopology,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    ref_radius_nm: float,
    *,
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
    slice_step_nm: float = 4.1,
    curves=None,
    interfaces=None,
    centerline_out=None,
) -> tuple[list[dict], list[str]]:
    """Compute cross-sectional flattening e_Memet & aspect ratio eta.

    Default `local_ptf` (v6.1 Revision 1): fits smooth centerline C(s), propagates a
    Parallel Transport Frame (T, N, B), and intersects each PF polyline with the true
    orthogonal plane Pi(s) = {x : (x - C(s)) . T(s) = 0} to eliminate bend-induced false ovalization.
    """
    warnings_list: list[str] = []
    z_all = (centroids_nm - origin) @ axis_unit

    # Determine axial span covering full-length PFs near both minus and plus ends
    pf_z_ranges: list[tuple[float, float]] = []
    pf_lens: list[int] = []
    for pf in topology.protofilaments:
        zs = z_all[pf.monomer_indices]
        if len(zs) >= 2:
            pf_z_ranges.append((float(zs.min()), float(zs.max())))
            pf_lens.append(len(zs))
    if not pf_z_ranges:
        warnings_list.append("No protofilaments of length >= 2 available for cross-section slicing.")
        return [], warnings_list

    max_len = max(pf_lens)
    full_ranges = [r for r, L in zip(pf_z_ranges, pf_lens) if L >= 0.75 * max_len]
    if not full_ranges:
        full_ranges = pf_z_ranges

    z_ov_lo = max(r[0] for r in full_ranges)
    z_ov_hi = min(r[1] for r in full_ranges)
    if z_ov_hi - z_ov_lo >= 4.0:
        margin = min(0.5, 0.1 * (z_ov_hi - z_ov_lo))
        z_lo, z_hi = z_ov_lo + margin, z_ov_hi - margin
    else:
        z_lo = float(np.percentile([r[0] for r in pf_z_ranges], 20))
        z_hi = float(np.percentile([r[1] for r in pf_z_ranges], 80))
        if z_hi - z_lo < 2.0:
            z_lo = min(r[0] for r in pf_z_ranges)
            z_hi = max(r[1] for r in pf_z_ranges)
        margin = min(0.3, 0.1 * max(0.0, z_hi - z_lo))
        z_lo, z_hi = z_lo + margin, z_hi - margin

    n_stations = max(5 if z_ov_hi - z_ov_lo >= 4 else 3, int(round((z_hi - z_lo) / slice_step_nm)) + 1)
    z_stations = np.linspace(z_lo, z_hi, n_stations)

    # First collect preliminary centers at each z station on global planes
    raw_centers_3d: list[np.ndarray] = []
    raw_z_valid: list[float] = []
    coverages = []
    for zq in z_stations:
        plane_o = origin + zq * axis_unit
        inter_pts = _slice_intersections(centroids_nm, topology, plane_o, axis_unit, curves)
        intact = _largest_intact_arc(inter_pts, interfaces, zq, topology, slice_step_nm)
        if intact:
            inter_pts = {pid: inter_pts[pid] for pid in intact}
        coverages.append(_intact_coverage(intact, topology, interfaces, zq, slice_step_nm))
        if (len(inter_pts) < max(6, int(0.6 * topology.integrity_report.estimated_lattice_pf_count))
                or coverages[-1] < 220.0):
            continue
        arr = np.asarray(list(inter_pts.values()), dtype=np.float64)
        xy = np.column_stack([(arr - plane_o) @ e1, (arr - plane_o) @ e2])
        xc0, yc0, _, _ = robust_circle_fit_2d(xy)
        cov = _angular_coverage_deg(np.arctan2(xy[:, 1] - yc0, xy[:, 0] - xc0))
        prior = (8.0, 15.0) if cov < 180.0 else None
        xc, yc, _, _ = robust_circle_fit_2d(xy, radius_prior_nm=prior)
        raw_centers_3d.append(plane_o + xc * e1 + yc * e2)
        raw_z_valid.append(float(zq))

    slices_out: list[dict] = []

    if slice_mode == "global_z":
        for zq in z_stations:
            plane_o = origin + zq * axis_unit
            inter_pts = _slice_intersections(centroids_nm, topology, plane_o, axis_unit, curves)
            slices_out.append(
                _evaluate_single_slice(
                    inter_pts,
                    plane_o,
                    axis_unit,
                    e1,
                    e2,
                    ref_radius_nm,
                    coord_s=float(zq),
                    coord_z=float(zq),
                    slice_mode="global_z",
                )
            )
        return slices_out, warnings_list

    # slice_mode == "local_ptf"
    lengths = [sum(np.linalg.norm(np.diff(centroids_nm[seg], axis=0), axis=1).sum() for seg in pf.contiguous_segments) for pf in topology.protofilaments]
    # Staggered ends naturally omit some PFs; assess the common shaft.
    coverage = max(coverages, default=0.0)
    report = topology.integrity_report
    ring_defect = bool(report.missing_pf_slots or report.truncated_protofilaments or
                       any(p['state'] == 'separated' for i in (interfaces or [])
                           for p in i['pairs']))
    fallback = None
    if ring_defect and lengths and np.median(lengths) <= 2.2 * ref_radius_nm and coverage < 280:
        fallback = 'short_tube_incomplete_ring'
    elif ring_defect and coverage <= 180:
        fallback = 'insufficient_intact_coverage'
    elif len(raw_centers_3d) < 3:
        fallback = 'insufficient_centerline_stations'
    if fallback:
        if centerline_out is not None:
            centerline_out.update(reason=fallback, points=[(origin + z * axis_unit).tolist() for z in z_stations], frame=_StraightFrame(origin, axis_unit, e1, e2))
        return [_evaluate_single_slice(_slice_intersections(centroids_nm, topology, origin + z * axis_unit, axis_unit, curves), origin + z * axis_unit, axis_unit, e1, e2, ref_radius_nm, coord_s=float(z), coord_z=float(z), slice_mode='local_ptf') for z in z_stations], warnings_list
    if len(raw_centers_3d) < 3:
        warnings_list.append(
            f"Insufficient valid axial stations ({len(raw_centers_3d)} < 3) for local_ptf centerline fit; "
            "cross-section flattening marked unavailable."
        )
        return [], warnings_list

    c_arr = np.asarray(raw_centers_3d, dtype=np.float64)
    # Fit only intact shaft stations; use global axial coordinates for all slices.
    s_raw = np.asarray(raw_z_valid, dtype=np.float64)
    s_mean = s_raw.mean()
    s_center = s_raw - s_mean
    deg = 2 if len(s_raw) >= 4 else 1
    poly_coeffs = [np.polyfit(s_center, c_arr[:, dim], deg=deg) for dim in range(3)]
    c_fit = np.column_stack([np.polyval(poly_coeffs[d], s_center) for d in range(3)])
    fit_rmse = float(np.sqrt(np.mean(np.sum((c_arr - c_fit) ** 2, axis=1))))
    if fit_rmse > 1.5:
        warnings_list.append(
            f"Centerline fit RMSE ({fit_rmse:.3f} nm > 1.5 nm) indicates severely degraded cylinder; "
            "local_ptf flattening results may be unreliable."
        )
        if centerline_out is not None:
            centerline_out.update(reason='centerline_fit_rmse', points=[(origin + z * axis_unit).tolist() for z in z_stations], frame=_StraightFrame(origin, axis_unit, e1, e2))
        return [_evaluate_single_slice(_slice_intersections(centroids_nm, topology, origin + z * axis_unit, axis_unit, curves), origin + z * axis_unit, axis_unit, e1, e2, ref_radius_nm, coord_s=float(z), coord_z=float(z), slice_mode='local_ptf') for z in z_stations], warnings_list

    # Analytical tangent T(s) = dC/ds normalized
    d_coeffs = [np.polyder(pc) for pc in poly_coeffs]
    tangents = np.column_stack([np.polyval(d_coeffs[d], s_center) for d in range(3)])
    t_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / (t_norms + 1e-12)
    # Enforce orientation aligned with global axis_unit
    for m in range(len(tangents)):
        if np.dot(tangents[m], axis_unit) < 0:
            tangents[m] = -tangents[m]

    # Build the frame on the shaft and extend its endpoint tangents to all stations.
    N_frames, B_frames = build_parallel_transport_frames(c_fit, tangents, ref_e1=e1)
    frame = _PolynomialFrame(s_raw, poly_coeffs, s_mean, tangents, N_frames)
    if centerline_out is not None:
        centerline_out.update(reason=None, points=c_fit.tolist(), frame=frame)

    d_coeffs = [np.polyder(pc) for pc in poly_coeffs]
    for z in z_stations:
        shaft_z = float(np.clip(z, s_raw[0], s_raw[-1]))
        cm = frame._center(shaft_z)
        derivative = np.array([np.polyval(dc, shaft_z - s_mean) for dc in d_coeffs])
        tm = derivative / np.linalg.norm(derivative)
        if np.dot(tm, axis_unit) < 0:
            tm = -tm
        if z != shaft_z:
            cm = cm + (z - shaft_z) * derivative
        idx = int(np.argmin(abs(s_raw - shaft_z)))
        nm = _rodrigues_transport(tangents[idx], tm, N_frames[idx])
        nm -= np.dot(nm, tm) * tm
        nm /= np.linalg.norm(nm)
        bm = np.cross(tm, nm)
        inter_pts = _slice_intersections(centroids_nm, topology, cm, tm, curves)
        slices_out.append(
            _evaluate_single_slice(
                inter_pts, cm, tm, nm, bm, ref_radius_nm,
                coord_s=float(z - s_raw[0]),
                coord_z=float((cm - origin) @ axis_unit),
                slice_mode="local_ptf", centerline_fit_rmse_nm=fit_rmse,
            )
        )
    return slices_out, warnings_list


def _evaluate_single_slice(
    inter_pts: dict[int, np.ndarray],
    center_3d: np.ndarray,
    tangent_3d: np.ndarray,
    n_vec: np.ndarray,
    b_vec: np.ndarray,
    ref_radius_nm: float,
    *,
    coord_s: float,
    coord_z: Optional[float] = None,
    slice_mode: str,
    centerline_fit_rmse_nm: Optional[float] = None,
) -> dict:
    """Evaluate 2D ellipse or partial-arc radius ratio on a single cross-section plane."""
    offsets = np.asarray(list(inter_pts.values()), dtype=np.float64).reshape(-1, 3) - center_3d
    xy = np.column_stack((offsets @ n_vec, offsets @ b_vec))
    z_val = float(coord_z if coord_z is not None else coord_s)
    raw_r_mean = float(np.mean(np.hypot(xy[:, 0], xy[:, 1]))) if len(xy) > 0 else float("nan")
    base = {
        "s_nm": round(coord_s, 4),
        "z_nm": round(z_val, 4),
        "slice_coordinate_mode": slice_mode,
        "center_nm": [round(float(v), 4) for v in center_3d],
        "tangent_unit": [round(float(v), 5) for v in tangent_3d],
        "normal_unit": [round(float(v), 5) for v in tangent_3d],
        "n_points": len(inter_pts),
        "r_mean_nm": raw_r_mean,
        "pf_xy_nm": dict(zip(inter_pts, xy.tolist())),
        "slice_basis": [n_vec.tolist(), b_vec.tolist()],
        "centerline_fit_rmse_nm": round(centerline_fit_rmse_nm, 4) if centerline_fit_rmse_nm is not None else None,
    }
    if len(inter_pts) < 4:
        base.update(
            {
                "valid_ellipse": False,
                "azimuthal_coverage_deg": 0.0,
                "a_nm": float("nan"),
                "b_nm": float("nan"),
                "e_memet": float("nan"),
                "eta": float("nan"),
                "flattening": float("nan"),
                "arc_radius_ratio": float("nan"),
                "shape_note": "insufficient_points",
            }
        )
        return base

    xc, yc, r_arc, _ = robust_circle_fit_2d(xy)
    cov = _angular_coverage_deg(np.arctan2(xy[:, 1] - yc, xy[:, 0] - xc))

    if cov < 210.0 or len(inter_pts) < 6:
        # Partial arc protection: report arc radius ratio instead of closed ellipse
        _, _, r_arc_c, _ = robust_circle_fit_2d(xy, radius_prior_nm=(7.5, 30.0))
        base.update(
            {
                "valid_ellipse": False,
                "azimuthal_coverage_deg": round(cov, 2),
                "r_mean_nm": float(r_arc_c),
                "a_nm": float("nan"),
                "b_nm": float("nan"),
                "e_memet": float("nan"),
                "eta": float("nan"),
                "flattening": float("nan"),
                "arc_radius_ratio": float(r_arc_c / ref_radius_nm),
                "shape_note": "partial_arc_below_210deg",
            }
        )
        return base

    ell = fit_ellipse_2d(xy, ref_radius_nm)
    e_val = ell["e_memet"]
    eta_val = ell["eta"]
    if np.isfinite(e_val) and np.isfinite(eta_val):
        if e_val >= (2.0 / 9.0) and eta_val >= 1.20:
            note = "brazier_buckling_range"
        elif e_val >= 0.15 and eta_val >= 1.10:
            note = "flattened_range"
        elif e_val >= 0.15 and eta_val < 1.10:
            note = "uniform_radial_shrinkage"
        else:
            note = "circular_intact"
    else:
        note = "fit_failed"

    base.update(
        {
            "valid_ellipse": bool(ell["valid"]),
            "azimuthal_coverage_deg": round(cov, 2),
            "r_mean_nm": float(r_arc),
            "a_nm": ell["a_nm"],
            "b_nm": ell["b_nm"],
            "ellipse_center_xy_nm": [ell["xc_nm"], ell["yc_nm"]],
            "ellipse_angle_deg": float(np.rad2deg(ell["phi_rad"])),
            "e_memet": e_val,
            "eta": eta_val,
            "flattening": ell["flattening"],
            "arc_radius_ratio": float("nan"),
            "shape_note": note,
        }
    )
    return base


@dataclass
class FrameGeometryResult:
    """Complete per-frame A-E metrics + Whole-MT Summary Card."""

    frame_idx: int
    time_ns: float
    axis_origin_nm: list[float]
    axis_unit: list[float]
    pf_metrics: list[dict]
    interface_metrics: list[dict]
    longitudinal_metrics: list[dict]
    slice_metrics: list[dict]
    curvature_decomposition: dict
    summary_card: dict
    warnings: list[str] = field(default_factory=list)
    basis_e1: Optional[list[float]] = None
    basis_e2: Optional[list[float]] = None
    monomer_centroids_nm: Optional[np.ndarray] = None
    closure_metrics: list[dict] = field(default_factory=list)
    centerline_points_nm: list = field(default_factory=list)
    centerline_fallback_reason: Optional[str] = None


def evaluate_frame_geometry(
    frame_idx: int,
    time_ns: float,
    centroids_nm: np.ndarray,
    full_coords_nm: Optional[np.ndarray],
    topology: MicrotubuleTopology,
    *,
    user_baseline: UserReferenceBaseline,
    contact_bank: Optional[NativeContactBank] = None,
    contact_profile: Optional[ContactCalibrationProfile] = None,
    monomer_atom_indices: Optional[Sequence[np.ndarray]] = None,
    axis_mode: Literal["anchored", "per_frame"] = "anchored",
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
    curve_cutoff_nm: Optional[float] = None,
    zigzag_offset_nm: Optional[np.ndarray] = None,
) -> FrameGeometryResult:
    """Evaluate Groups A-E, PTF cross-sections, opposite-PF curvature decoupling, and summary card.

    Strictly uses the user's reference baseline (no hardcoded 76-chain or synthetic ideal lattice).
    """
    pts = np.asarray(centroids_nm, dtype=np.float64)
    ref_radius_nm = float(user_baseline.radius_nm)
    has_external_or_traj_ref = user_baseline.reference_source in ("external_user_ref", "trajectory_ref_frame")
    warnings_list: list[str] = []

    rmsd_ref, to_reference, shift = kabsch_rmsd(pts, topology.ref_centroids_nm)
    ref_pts = topology.ref_centroids_nm
    if axis_mode == "anchored":
        # Carry the reference axes into the current coordinate system for measurement and display.
        origin = (topology.axis_origin_nm - shift) @ to_reference
        axis_unit = topology.axis_unit @ to_reference
        e1, e2 = topology.basis_e1 @ to_reference, topology.basis_e2 @ to_reference
        ref_pts = (ref_pts - shift) @ to_reference
    else:
        # Per-frame robust consensus axis & circle center using locked PF membership
        frags = [seg for pf in topology.protofilaments for seg in pf.contiguous_segments if len(seg) >= 2]
        from .topology import _consensus_axis_from_fragments

        ax = _consensus_axis_from_fragments(pts, frags)
        if np.dot(ax, topology.axis_unit @ to_reference) < 0:
            ax = -ax
        axis_unit = ax
        e1_ref = topology.basis_e1 @ to_reference
        e1_proj = e1_ref - np.dot(e1_ref, axis_unit) * axis_unit
        if np.linalg.norm(e1_proj) > 1e-8:
            e1 = e1_proj / np.linalg.norm(e1_proj)
            e2 = np.cross(axis_unit, e1)
            e2 /= np.linalg.norm(e2) + 1e-12
        else:
            e1, e2 = make_orthonormal_basis(axis_unit)
        anchor = pts.mean(axis=0)
        pf_c = np.array([pts[pf.monomer_indices].mean(axis=0) for pf in topology.protofilaments])
        pf_xy = np.column_stack([(pf_c - anchor) @ e1, (pf_c - anchor) @ e2])
        prior = (8.0, 15.0) if topology.integrity_report.azimuthal_coverage_deg < 180.0 else None
        xc, yc, _, _ = robust_circle_fit_2d(pf_xy, radius_prior_nm=prior)
        origin = anchor + xc * e1 + yc * e2

    # --- Group A & Group B: Per-PF SVD lines, cylindrical tilts, de-zig-zagged bending, 2D curvature ---
    pf_metrics: list[dict] = []
    pf_dir_map: dict[int, np.ndarray] = {}
    pf_rad_tilt_map: dict[int, float] = {}
    pf_tan_tilt_map: dict[int, float] = {}
    pf_kappas: dict[int, np.ndarray] = {}
    pf_rad_2d: dict[int, np.ndarray] = {}
    pf_az_rad: dict[int, float] = {}

    for pf in topology.protofilaments:
        m_pts = pts[pf.monomer_indices]
        c_mean = m_pts.mean(axis=0)
        centered = m_pts - c_mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        v_hat = vt[0]
        if np.dot(v_hat, m_pts[-1] - m_pts[0]) < 0:
            v_hat = -v_hat
        v_hat /= np.linalg.norm(v_hat)
        pf_dir_map[pf.pf_id] = v_hat

        # Linearity RMSE
        if len(m_pts) >= 3:
            proj_along = centered @ v_hat
            perp = centered - np.outer(proj_along, v_hat)
            rmse_line = float(np.sqrt(np.mean(np.sum(perp ** 2, axis=1))))
        else:
            rmse_line = float("nan")

        # Reference cylindrical frame for this PF (use reference centroid in anchored mode!)
        ref_pos = ref_pts[pf.monomer_indices].mean(axis=0) if axis_mode == "anchored" else c_mean
        r_perp = (ref_pos - origin) - np.dot(ref_pos - origin, axis_unit) * axis_unit
        r_norm = float(np.linalg.norm(r_perp))
        e_r = r_perp / (r_norm + 1e-12)
        e_phi = np.cross(axis_unit, e_r)
        e_phi /= np.linalg.norm(e_phi) + 1e-12

        vz = float(np.dot(v_hat, axis_unit))
        vr = float(np.dot(v_hat, e_r))
        vp = float(np.dot(v_hat, e_phi))
        theta_total = float(np.rad2deg(np.arccos(np.clip(vz, -1.0, 1.0))))
        theta_rad = float(np.rad2deg(np.arctan2(vr, vz)))
        theta_tan = float(np.rad2deg(np.arctan2(vp, vz)))
        pf_rad_tilt_map[pf.pf_id] = theta_rad
        pf_tan_tilt_map[pf.pf_id] = theta_tan

        # Group B: De-zig-zagged 2-monomer chord bending (deg/dimer) + tip angle + Menger curvature
        dimer_rad_bends: list[float] = []
        dimer_bend_z: list[float] = []
        dimer_tan_bends: list[float] = []
        menger_curvatures: list[float] = []
        seg_rad_angles: list[float] = []
        tip_rad_angle = float("nan")

        for seg in pf.contiguous_segments:
            s_pts = pts[seg]
            if len(s_pts) >= 2:
                vecs = np.diff(s_pts, axis=0)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
                for vk in vecs:
                    seg_rad_angles.append(float(np.rad2deg(np.arctan2(np.dot(vk, e_r), np.dot(vk, axis_unit)))))
            if len(s_pts) >= 3:
                for k in range(1, len(s_pts) - 1):
                    A_p, B_p, C_p = s_pts[k - 1], s_pts[k], s_pts[k + 1]
                    ab, bc, ca = np.linalg.norm(B_p - A_p), np.linalg.norm(C_p - B_p), np.linalg.norm(C_p - A_p)
                    denom = ab * bc * ca
                    if denom > 1e-9:
                        kappa = float(2.0 * np.linalg.norm(np.cross(B_p - A_p, C_p - B_p)) / denom)
                        menger_curvatures.append(kappa)
            # 2-monomer chord vectors c_{k+2} - c_k (eliminates alpha/beta zig-zag!)
            if len(s_pts) >= 5:
                for k in range(len(s_pts) - 4):
                    u1 = s_pts[k + 2] - s_pts[k]
                    u2 = s_pts[k + 4] - s_pts[k + 2]
                    u1 /= np.linalg.norm(u1) + 1e-12
                    u2 /= np.linalg.norm(u2) + 1e-12
                    r1 = float(np.rad2deg(np.arctan2(np.dot(u1, e_r), np.dot(u1, axis_unit))))
                    r2 = float(np.rad2deg(np.arctan2(np.dot(u2, e_r), np.dot(u2, axis_unit))))
                    t1 = float(np.rad2deg(np.arctan2(np.dot(u1, e_phi), np.dot(u1, axis_unit))))
                    t2 = float(np.rad2deg(np.arctan2(np.dot(u2, e_phi), np.dot(u2, axis_unit))))
                    dimer_rad_bends.append(wrap_angle_deg(r2 - r1))
                    dimer_bend_z.append(float((s_pts[k + 2] - origin) @ axis_unit))
                    dimer_tan_bends.append(wrap_angle_deg(t2 - t1))

        # Plus-end tip radial angle: prefer last 2-monomer chord if available, else last monomer step
        last_seg = pf.contiguous_segments[-1]
        if len(last_seg) >= 3:
            u_tip = pts[last_seg[-1]] - pts[last_seg[-3]]
            u_tip /= np.linalg.norm(u_tip) + 1e-12
            tip_rad_angle = float(np.rad2deg(np.arctan2(np.dot(u_tip, e_r), np.dot(u_tip, axis_unit))))
        elif seg_rad_angles:
            tip_rad_angle = seg_rad_angles[-1]

        # 2D quadratic curvature vector on longest contiguous segment (>= 5 monomers)
        longest_seg = max(pf.contiguous_segments, key=len)
        k2d = _pf_quadratic_curvature_2d(pts[longest_seg], origin, e1, e2, axis_unit)
        if k2d is not None:
            pf_kappas[pf.pf_id] = k2d
            er_2d = np.array([float(np.dot(e_r, e1)), float(np.dot(e_r, e2))], dtype=np.float64)
            er_2d /= np.linalg.norm(er_2d) + 1e-12
            pf_rad_2d[pf.pf_id] = er_2d
            pf_az_rad[pf.pf_id] = float(np.mod(np.arctan2(er_2d[1], er_2d[0]), 2.0 * np.pi))

        # Radial profile of this PF
        rel_m = m_pts - origin
        r_m = np.linalg.norm(rel_m - np.outer(rel_m @ axis_unit, axis_unit), axis=1)

        max_dimer_rad = float(np.max(dimer_rad_bends)) if dimer_rad_bends else float("nan")
        mean_dimer_rad = float(np.mean(dimer_rad_bends)) if dimer_rad_bends else float("nan")
        mean_dimer_tan = float(np.mean(dimer_tan_bends)) if dimer_tan_bends else float("nan")

        pf_metrics.append(
            {
                "pf_id": pf.pf_id,
                "slot_idx": pf.slot_idx,
                "n_monomers": len(pf.monomer_indices),
                "has_internal_vacancy": len(pf.internal_vacancies) > 0,
                "centroid_nm": [float(v) for v in c_mean],
                "plus_end_nm": m_pts[-1].tolist(),
                "line_start_nm": [float(v) for v in (c_mean + np.dot(m_pts[0] - c_mean, v_hat) * v_hat)],
                "line_end_nm": [float(v) for v in (c_mean + np.dot(m_pts[-1] - c_mean, v_hat) * v_hat)],
                "line_dir": [float(v) for v in v_hat],
                "line_rmse_nm": rmse_line,
                "theta_total_deg": theta_total,
                "theta_rad_deg": theta_rad,
                "theta_tan_deg": theta_tan,
                "theta_tip_deg": tip_rad_angle,
                "beta_dimer_rad_mean_deg": mean_dimer_rad,
                "beta_dimer_rad_max_deg": max_dimer_rad,
                "beta_dimer_tan_mean_deg": mean_dimer_tan,
                "dimer_rad_bends_deg": dimer_rad_bends,
                "dimer_bend_z_nm": dimer_bend_z,
                "menger_kappa_mean_nm_inv": float(np.mean(menger_curvatures)) if menger_curvatures else float("nan"),
                "radius_mean_nm": float(r_m.mean()),
                "radius_plus_end_nm": float(r_m[-1]),
                "kappa_2d_nm_inv": [float(k2d[0]), float(k2d[1])] if k2d is not None else None,
            }
        )

    # Global supertwist mean & per-PF tangential swing
    tan_vals = [pm["theta_tan_deg"] for pm in pf_metrics]
    supertwist_mean = float(np.mean(tan_vals)) if tan_vals else float("nan")
    for pm in pf_metrics:
        pm["delta_theta_tan_deg"] = float(pm["theta_tan_deg"] - supertwist_mean)

    # Opposite-PF curvature decomposition (v6 upgrade)
    curv_decomp = decompose_opposite_pf_curvature(pf_kappas, pf_rad_2d, pf_az_rad)

    # --- Group C & Group E (Lateral): Inter-PF distances, splay angles, Q_lat & Z_Q ---
    interface_metrics: list[dict] = []
    all_native_q: list[float] = []
    n_native_pairs_total = 0
    n_native_pairs_sep = 0
    prof = contact_profile or (contact_bank.profile if contact_bank is not None else None)

    ref_mon_rise_nm = float(user_baseline.monomer_rise_nm)
    lateral_trees = []
    if contact_bank is not None and full_coords_nm is not None:
        lateral_trees = [cKDTree(full_coords_nm[idx]) for idx in contact_bank.lateral_core_indices]
    # Project rigidly aligned reference midpoints into the displayed frame's axial coordinates.
    ref_projection = to_reference @ axis_unit
    ref_offset = (shift @ to_reference + origin) @ axis_unit
    for ifc in topology.interfaces:
        vi = pf_dir_map[ifc.pf_i]
        vj = pf_dir_map[ifc.pf_j]
        alpha_ij = float(np.rad2deg(np.arccos(np.clip(np.dot(vi, vj), -1.0, 1.0))))
        dtheta_tan = float(pf_tan_tilt_map[ifc.pf_j] - pf_tan_tilt_map[ifc.pf_i])
        dtheta_rad = float(abs(pf_rad_tilt_map[ifc.pf_j] - pf_rad_tilt_map[ifc.pf_i]))

        pair_rows: list[dict] = []
        ref_z_by_rank: dict[int, float] = {}
        contact_z_q_by_rank: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        ref_contact_z_q_by_rank: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for p in ifc.pairs:
            pa, pb = pts[p.monomer_i], pts[p.monomer_j]
            ref_mid = 0.5 * (ref_pts[p.monomer_i] + ref_pts[p.monomer_j])
            ref_z_by_rank[int(p.axial_rank)] = float((ref_mid - origin) @ axis_unit)
            dr = pb - pa
            dz = float(np.dot(dr, axis_unit))
            dr_perp = dr - dz * axis_unit
            d_perp = float(np.linalg.norm(dr_perp))
            d_3d = float(np.linalg.norm(dr))
            delta_d_perp = float(d_perp - p.ref_inplane_dist_nm)

            # Midpoint local cylindrical frame
            mid = 0.5 * (pa + pb)
            mid_perp = (mid - origin) - np.dot(mid - origin, axis_unit) * axis_unit
            er_mid = mid_perp / (np.linalg.norm(mid_perp) + 1e-12)
            ephi_mid = np.cross(axis_unit, er_mid)
            ephi_mid /= np.linalg.norm(ephi_mid) + 1e-12
            d_phi = float(abs(np.dot(dr, ephi_mid)))
            d_r = float(abs(np.dot(dr, er_mid)))

            q_val = float("nan")
            q_hard = float("nan")
            n_nat_c = 0
            delta_q = None
            z_q = None
            if (
                ifc.kind == "native_interface"
                and contact_bank is not None
                and full_coords_nm is not None
            ):
                key = (ifc.interface_id, p.axial_rank)
                if key in contact_bank.lateral_contacts:
                    ref_contacts = contact_bank.lateral_contacts[key]
                    n_nat_c = ref_contacts.n_within_cutoff
                    if ref_contacts.weight_sum > 1e-6:
                        c_mid, weights, n_current = _scan_lateral_contacts(
                            lateral_trees[p.monomer_i], lateral_trees[p.monomer_j],
                            contact_bank.profile.native_contact_cutoff,
                        )
                        q_val = min(1.0, float(weights.sum()) / ref_contacts.weight_sum)
                        if n_nat_c:
                            q_hard = min(1.0, n_current / n_nat_c)
                        rank = int(p.axial_rank)
                        contact_z_q_by_rank[rank] = ((c_mid - origin) @ axis_unit, weights)
                        ref_contact_z_q_by_rank[rank] = (
                            ref_contacts.midpoints_nm @ ref_projection - ref_offset, ref_contacts.weights,
                        )
                    if np.isfinite(q_val):
                        all_native_q.append(q_val)
                        if contact_bank.profile.reference_Q_mean is not None:
                            delta_q = float(q_val - contact_bank.profile.reference_Q_mean)
                        z_q = contact_bank.profile.standardize_q(q_val, kind="lateral")

            # Edge status determination (used for summary & dynamic graph)
            state: Literal["intact", "warning", "separated", "open_boundary"] = "open_boundary"
            if ifc.kind == "native_interface":
                n_native_pairs_total += 1
                sep_delta = prof.lateral_sep_delta_nm if prof else 1.0
                warn_delta = prof.lateral_warning_delta_nm if prof else 0.5
                q_sep = prof.lateral_Q_sep if prof else 0.10
                q_warn = prof.lateral_Q_warning if prof else 0.60

                if np.isfinite(q_val):
                    if delta_d_perp >= sep_delta and q_val < q_sep:
                        state = "separated"
                    elif delta_d_perp >= warn_delta or q_val < q_warn:
                        state = "warning"
                    else:
                        state = "intact"
                elif has_external_or_traj_ref:
                    if delta_d_perp >= sep_delta:
                        state = "separated"
                    elif delta_d_perp >= warn_delta:
                        state = "warning"
                    else:
                        state = "intact"
                else:
                    # Standalone single-frame without --ref: compare against self mean lateral spacing
                    ref_self_d = user_baseline.lateral_inplane_mean_nm
                    if np.isfinite(ref_self_d) and (d_perp - ref_self_d) >= sep_delta:
                        state = "separated"
                    elif np.isfinite(ref_self_d) and (d_perp - ref_self_d) >= warn_delta:
                        state = "warning"
                    else:
                        state = "intact"

                if state == "separated":
                    n_native_pairs_sep += 1

            pair_rows.append(
                {
                    "axial_rank": p.axial_rank,
                    "axial_position_nm": float((mid - origin) @ axis_unit),
                    "monomer_i": p.monomer_i,
                    "monomer_j": p.monomer_j,
                    "pair_type": p.pair_type,
                    "d_perp_nm": d_perp,
                    "d_3d_nm": d_3d,
                    "d_phi_nm": d_phi,
                    "d_r_nm": d_r,
                    "delta_d_perp_nm": delta_d_perp,
                    "Q_lat": q_val,
                    "Q_lat_hard": q_hard,
                    "delta_Q_lat": delta_q,
                    "Z_Q_lat": z_q,
                    "n_native_contacts": n_nat_c,
                    "state": state,
                    "pos_i_nm": [float(v) for v in pa],
                    "pos_j_nm": [float(v) for v in pb],
                }
            )

        d_perps = [r["d_perp_nm"] for r in pair_rows]
        dd_perps = [r["delta_d_perp_nm"] for r in pair_rows]
        qs = [r["Q_lat"] for r in pair_rows if np.isfinite(r["Q_lat"])]

        # Open boundary chord tracking if incomplete
        open_chord_nm = float(np.mean(d_perps)) if (ifc.kind == "open_boundary" and d_perps) else float("nan")
        open_delta_nm = float(np.mean(dd_perps)) if (ifc.kind == "open_boundary" and dd_perps) else float("nan")

        # Continuous bead-level axial Q_lat(z) & smooth d_perp(z) profiles (never bridging across gaps)
        if ifc.kind == "native_interface":
            axial_q_profile, axial_d_perp_profile = _build_interface_axial_profiles(
                pair_rows,
                ref_z_by_rank,
                contact_z_q_by_rank,
                ref_mon_rise_nm,
                ref_contact_z_q_by_rank=ref_contact_z_q_by_rank,
            )
        else:
            axial_q_profile, axial_d_perp_profile = [], []

        interface_metrics.append(
            {
                "interface_id": ifc.interface_id,
                "pf_i": ifc.pf_i,
                "pf_j": ifc.pf_j,
                "kind": ifc.kind,
                "lattice_kind": ifc.lattice_kind,
                "missing_slots": ifc.missing_slots,
                "alpha_ij_deg": alpha_ij,
                "delta_theta_tan_deg": dtheta_tan,
                "delta_theta_rad_deg": dtheta_rad,
                "d_perp_mean_nm": float(np.mean(d_perps)) if d_perps else float("nan"),
                "d_perp_max_nm": float(np.max(d_perps)) if d_perps else float("nan"),
                "delta_d_perp_max_nm": float(np.max(dd_perps)) if dd_perps else float("nan"),
                "Q_lat_mean": float(np.mean(qs)) if qs else float("nan"),
                "Q_lat_min": float(np.min(qs)) if qs else float("nan"),
                "open_chord_mean_nm": open_chord_nm,
                "open_chord_delta_nm": open_delta_nm,
                "n_pairs": len(pair_rows),
                "n_separated_pairs": sum(1 for r in pair_rows if r["state"] == "separated"),
                "pairs": pair_rows,
                "axial_q_profile": axial_q_profile,
                "axial_d_perp_profile": axial_d_perp_profile,
            }
        )

    # --- Group D (Longitudinal) & Group E (Longitudinal Q) ---
    longitudinal_metrics: list[dict] = []
    inter_dimer_qs: list[float] = []
    n_inter_total = 0
    n_inter_intact = 0
    for lp in topology.longitudinal_pairs:
        d_ax = float(np.linalg.norm(pts[lp.monomer_plus] - pts[lp.monomer_minus]))
        delta_d_ax = float(d_ax - lp.ref_dist_nm)
        q_val = float("nan")
        q_hard = float("nan")
        n_nat_c = 0
        z_q = None
        if contact_bank is not None and full_coords_nm is not None:
            key = (lp.monomer_minus, lp.monomer_plus)
            if key in contact_bank.longitudinal_contacts:
                q_val, q_hard, n_nat_c = evaluate_contact_q(
                    full_coords_nm, contact_bank.longitudinal_contacts[key], contact_bank.profile
                )
                if np.isfinite(q_val):
                    z_q = contact_bank.profile.standardize_q(q_val, kind="longitudinal")

        state_l: Literal["intact", "warning", "separated"] = "intact"
        if lp.kind in ("inter-dimer", "unknown"):
            sep_l = prof.long_sep_delta_nm if prof else 1.5
            warn_l = prof.long_warning_delta_nm if prof else 1.0
            q_sep_l = prof.long_Q_sep if prof else 0.30
            if np.isfinite(q_val):
                if delta_d_ax >= sep_l and q_val < q_sep_l:
                    state_l = "separated"
                elif delta_d_ax >= warn_l or q_val < 0.60:
                    state_l = "warning"
            else:
                if delta_d_ax >= sep_l:
                    state_l = "separated"
                elif delta_d_ax >= warn_l:
                    state_l = "warning"
            if lp.kind == "inter-dimer":
                n_inter_total += 1
                if state_l != "separated":
                    n_inter_intact += 1
                if np.isfinite(q_val):
                    inter_dimer_qs.append(q_val)
        else:
            # intra-dimer: only monitor extreme physical rupture (> 2.0 nm stretch)
            if delta_d_ax >= 2.0:
                state_l = "warning"

        longitudinal_metrics.append(
            {
                "pf_id": lp.pf_id,
                "monomer_minus": lp.monomer_minus,
                "monomer_plus": lp.monomer_plus,
                "kind": lp.kind,
                "d_ax_nm": d_ax,
                "delta_d_ax_nm": delta_d_ax,
                "Q_long": q_val,
                "Q_long_hard": q_hard,
                "Z_Q_long": z_q,
                "n_native_contacts": n_nat_c,
                "state": state_l,
            }
        )

    # Curves are constructed only after bond states are known, so ruptures are never bridged.
    d0 = calibrate_lattice_zigzag(topology, topology.ref_centroids_nm) if zigzag_offset_nm is None else np.asarray(zigzag_offset_nm, dtype=float)
    broken = {frozenset((r['monomer_minus'], r['monomer_plus'])) for r in longitudinal_metrics if r['state'] == 'separated'}
    curves = {}
    by_monomer = {}
    pf_by_id = {p.pf_id: p for p in topology.protofilaments}
    for row in pf_metrics:
        pf = pf_by_id[row['pf_id']]
        ref_pos = ref_pts[pf.monomer_indices].mean(axis=0) - origin
        radial = ref_pos - np.dot(ref_pos, axis_unit) * axis_unit
        radial /= max(np.linalg.norm(radial), 1e-12)
        segments = []
        for original in pf.contiguous_segments:
            current = []
            for mon in original:
                if current and frozenset((current[-1], mon)) in broken:
                    segments.append(current)
                    current = []
                current.append(mon)
            if current:
                segments.append(current)
        fitted = []
        for seg in segments:
            if len(seg) < 2:
                continue
            # Preserve the parity established by the full PF when a segment starts after a gap.
            parity = pf.monomer_indices.index(seg[0]) if isinstance(pf.monomer_indices, list) else list(pf.monomer_indices).index(seg[0])
            clean = dezigzag_segment(pts[seg], radial, d0 * (-1.0) ** parity)
            try:
                c = ProtofilamentCurve(clean, ref_mon_rise_nm, curve_cutoff_nm)
            except ValueError:
                continue
            fitted.append((seg, c))
            for j, mon in enumerate(seg):
                by_monomer[mon] = (c, c.s[j])
        curves[pf.pf_id] = fitted
        row['theta_tip_chord_deg'] = row['theta_tip_deg']
        row['curve_segments_nm'] = [c.sample().tolist() for _, c in fitted]
        primary = max(fitted, key=lambda item: len(item[0]), default=None)
        if primary:
            c = primary[1]
            row.update(curve_fit_rmse_nm=c.rmse_fit_nm, curve_edf=c.edf, curve_cutoff_nm=c.cutoff_nm, curve_kink_warning=c.kink_warning)
            kv = c.curvature(np.linspace(0, c.length, max(16, len(c.s) * 8)))
            if np.isfinite(kv).all():
                mean_k = np.mean(kv, axis=0)
                k2d = np.array([mean_k @ e1, mean_k @ e2])
                row['kappa_2d_nm_inv'] = k2d.tolist()
                pf_kappas[pf.pf_id] = k2d
                er2 = np.array([radial @ e1, radial @ e2])
                er2 /= max(np.linalg.norm(er2), 1e-12)
                pf_rad_2d[pf.pf_id] = er2
                pf_az_rad[pf.pf_id] = float(np.mod(np.arctan2(er2[1], er2[0]), 2 * np.pi))
                magnitudes = np.linalg.norm(kv, axis=1)
                row['kappa_mean_nm_inv'], row['kappa_max_nm_inv'] = float(np.mean(magnitudes)), float(np.max(magnitudes))
            else:
                row.update(kappa_2d_nm_inv=None, kappa_mean_nm_inv=None, kappa_max_nm_inv=None)
                pf_kappas.pop(pf.pf_id, None)
        else:
            row.update(curve_fit_rmse_nm=None, curve_edf=None, curve_cutoff_nm=None, curve_kink_warning=False, kappa_2d_nm_inv=None, kappa_mean_nm_inv=None, kappa_max_nm_inv=None)
            pf_kappas.pop(pf.pf_id, None)
    curv_decomp = decompose_opposite_pf_curvature(pf_kappas, pf_rad_2d, pf_az_rad)
    for interface in interface_metrics:
        angles = []
        for pair in interface['pairs']:
            a, b = by_monomer.get(pair['monomer_i']), by_monomer.get(pair['monomer_j'])
            if a is not None and b is not None:
                angle = float(np.degrees(np.arccos(np.clip(a[0].tangent(a[1]) @ b[0].tangent(b[1]), -1, 1))))
                angles.append((pair['axial_position_nm'], angle))
        interface['alpha_ij_plus_deg'] = max(angles, key=lambda v: v[0])[1] if angles else None
        interface['alpha_ij_max_deg'] = max((v[1] for v in angles), default=None)

    # --- Group D (Cross-sections via Local PTF or global_z) ---
    centerline = {}
    slice_metrics, slice_warnings = _compute_cross_sections(
        pts,
        topology,
        origin,
        axis_unit,
        e1,
        e2,
        ref_radius_nm=ref_radius_nm,
        slice_mode=slice_mode,
        curves=curves,
        interfaces=interface_metrics,
        centerline_out=centerline,
    )
    warnings_list.extend(slice_warnings)

    frame = centerline.get('frame', _StraightFrame(origin, axis_unit, e1, e2))
    for row in pf_metrics:
        pf = pf_by_id[row['pf_id']]
        tip_id = pf.monomer_indices[-1]
        tip = by_monomer.get(tip_id)
        if tip is None:
            row.update(theta_tip_tan_deg=None, s_phi_plus_end_nm=None, delta_s_phi_plus_nm=None)
            continue
        c, pos = tip
        p_tip, tangent = c.evaluate(pos), c.tangent(pos)
        center, tm, n, b = frame.at_point(p_tip)
        ref_position = ref_pts[pf.monomer_indices].mean(axis=0) - origin
        phi = np.arctan2(ref_position @ e2, ref_position @ e1)
        er = np.cos(phi) * n + np.sin(phi) * b
        ep = np.cross(tm, er)
        row['theta_tip_deg'] = float(np.degrees(np.arctan2(tangent @ er, tangent @ tm)))
        row['theta_tip_tan_deg'] = float(np.degrees(np.arctan2(tangent @ ep, tangent @ tm)))
        row['radius_plus_end_nm'] = float((p_tip - center) @ er)
        row['s_phi_plus_end_nm'] = float((p_tip - center) @ ep)
        ref_tip = ref_pts[tip_id]
        ref_center = origin + np.dot(ref_tip - origin, axis_unit) * axis_unit
        ref_ep = np.cross(axis_unit, np.cos(phi) * e1 + np.sin(phi) * e2)
        row['delta_s_phi_plus_nm'] = float(row['s_phi_plus_end_nm'] - (ref_tip - ref_center) @ ref_ep)

    valid_e = [s["e_memet"] for s in slice_metrics if s.get("valid_ellipse") and np.isfinite(s["e_memet"])]
    valid_eta = [s["eta"] for s in slice_metrics if s.get("valid_ellipse") and np.isfinite(s["eta"])]

    # --- Whole-MT Summary Card ---
    rel_all = pts - origin
    r_all = np.linalg.norm(rel_all - np.outer(rel_all @ axis_unit, axis_unit), axis=1)
    r_mean = float(r_all.mean())
    r_cv = float(r_all.std() / (r_mean + 1e-12))

    # Tip flaring summary
    tip_angles = [pm["theta_tip_deg"] for pm in pf_metrics if np.isfinite(pm["theta_tip_deg"])]
    flaring_count = sum(
        1
        for pm in pf_metrics
        if (
            (np.isfinite(pm["theta_tip_deg"]) and pm["theta_tip_deg"] >= 12.0)
            or (np.isfinite(pm["beta_dimer_rad_max_deg"]) and pm["beta_dimer_rad_max_deg"] >= 12.0)
        )
    )
    f_flare = float(flaring_count / max(1, len(pf_metrics)))

    q_lat_global = float(np.mean(all_native_q)) if all_native_q else float("nan")
    z_q_lat_global = prof.standardize_q(q_lat_global, kind="lateral") if (prof and np.isfinite(q_lat_global)) else None
    f_lat_sep = float(n_native_pairs_sep / max(1, n_native_pairs_total)) if n_native_pairs_total > 0 else float("nan")

    q_long_global = float(np.mean(inter_dimer_qs)) if inter_dimer_qs else float("nan")
    f_long_intact = float(n_inter_intact / max(1, n_inter_total)) if n_inter_total > 0 else float("nan")

    # --- Cross-gap de novo closure contacts across missing / truncated PF slots ---
    closure_metrics = _evaluate_cross_gap_closure(
        topology,
        pts,
        full_coords_nm,
        monomer_atom_indices,
        origin,
        axis_unit,
        rise_nm=ref_mon_rise_nm,
        contact_bank=contact_bank,
        contact_profile=prof,
    )

    est_n_pf = max(1, topology.integrity_report.estimated_lattice_pf_count)
    summary_card = {
        "frame_idx": frame_idx,
        "time_ns": float(time_ns),
        "reference_source": user_baseline.reference_source,
        "C_PF": float(len(topology.protofilaments) / float(est_n_pf)),
        "C_dimer": float(2.0 * topology.integrity_report.n_intact_dimers / max(1, topology.integrity_report.n_monomers_total)),
        "radius_mean_nm": r_mean,
        "radius_delta_from_ref_nm": float(r_mean - ref_radius_nm),
        "radius_cv": r_cv,
        "slice_coordinate_mode": slice_mode,
        "centerline_fallback_reason": centerline.get('reason'),
        "e_memet_max": float(np.max(valid_e)) if valid_e else float("nan"),
        "e_memet_mean": float(np.mean(valid_e)) if valid_e else float("nan"),
        "eta_max": float(np.max(valid_eta)) if valid_eta else float("nan"),
        "eta_mean": float(np.mean(valid_eta)) if valid_eta else float("nan"),
        "supertwist_mean_deg": supertwist_mean,
        "kappa_shaft_mag_nm_inv": curv_decomp["kappa_shaft_mag_nm_inv"],
        "bend_radius_nm": curv_decomp["bend_radius_nm"],
        "kappa_sym_nm_inv": curv_decomp["kappa_sym_nm_inv"],
        "rmsd_ref_nm": rmsd_ref,
        "f_flare": f_flare,
        "theta_tip_mean_deg": float(np.mean(tip_angles)) if tip_angles else float("nan"),
        "theta_tip_max_deg": float(np.max(tip_angles)) if tip_angles else float("nan"),
        "Q_lat_mean": q_lat_global,
        "Z_Q_lat_mean": z_q_lat_global,
        "F_lat_sep": f_lat_sep,
        "Q_long_inter_mean": q_long_global,
        "F_long_intact": f_long_intact,
        "n_closure_contacts": int(sum(cm["n_closure_contacts"] for cm in closure_metrics)),
        "C_new_max": float(max((cm["c_new_max"] for cm in closure_metrics), default=0.0)),
    }

    return FrameGeometryResult(
        frame_idx=frame_idx,
        time_ns=float(time_ns),
        axis_origin_nm=[float(v) for v in origin],
        axis_unit=[float(v) for v in axis_unit],
        pf_metrics=pf_metrics,
        interface_metrics=interface_metrics,
        longitudinal_metrics=longitudinal_metrics,
        slice_metrics=slice_metrics,
        curvature_decomposition=curv_decomp,
        summary_card=summary_card,
        warnings=warnings_list,
        basis_e1=e1.tolist(),
        basis_e2=e2.tolist(),
        monomer_centroids_nm=pts.copy(),
        closure_metrics=closure_metrics,
        centerline_points_nm=centerline.get('points', []),
        centerline_fallback_reason=centerline.get('reason'),
    )
