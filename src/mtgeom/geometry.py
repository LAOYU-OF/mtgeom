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
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate twist-free Parallel Transport Frame (N, B) along centerline tangents T."""
    K = len(centers_3d)
    N = np.zeros((K, 3), dtype=np.float64)
    B = np.zeros((K, 3), dtype=np.float64)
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
class NativeContactBank:
    """Precomputed native contact indices for all lateral and longitudinal inter-dimer pairs."""

    profile: ContactCalibrationProfile
    lateral_contacts: dict[tuple[str, int], PairNativeContacts]  # (interface_id, axial_rank) -> contacts
    longitudinal_contacts: dict[tuple[int, int], PairNativeContacts]  # (mon_minus, mon_plus) -> contacts


def build_native_contact_bank(
    structure: StructureTopology,
    topology: MicrotubuleTopology,
    profile: ContactCalibrationProfile,
    ref_coords_nm: Optional[np.ndarray] = None,
) -> NativeContactBank:
    """Extract reference native contacts (<= profile.native_contact_cutoff) via cKDTree."""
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

    lat_bank: dict[tuple[str, int], PairNativeContacts] = {}
    for ifc in topology.interfaces:
        if ifc.kind != "native_interface":
            continue
        for p in ifc.pairs:
            lat_bank[(ifc.interface_id, p.axial_rank)] = _pair_contacts(p.monomer_i, p.monomer_j)

    long_bank: dict[tuple[int, int], PairNativeContacts] = {}
    for lp in topology.longitudinal_pairs:
        long_bank[(lp.monomer_minus, lp.monomer_plus)] = _pair_contacts(lp.monomer_minus, lp.monomer_plus)

    return NativeContactBank(
        profile=profile,
        lateral_contacts=lat_bank,
        longitudinal_contacts=long_bank,
    )


def evaluate_contact_q(
    coords_nm: np.ndarray,
    contacts: PairNativeContacts,
    profile: ContactCalibrationProfile,
) -> tuple[float, float, int]:
    """Return (Q_smooth, Q_hard, n_native_contacts) via Best-Hummer-Eaton formula."""
    n_c = len(contacts.r0_nm)
    if n_c == 0:
        return float("nan"), float("nan"), 0
    r = np.linalg.norm(coords_nm[contacts.idx_b] - coords_nm[contacts.idx_a], axis=1)
    exponent = np.clip(profile.beta_Q * (r - profile.lambda_Q * contacts.r0_nm), -60.0, 60.0)
    q_smooth = float(np.mean(1.0 / (1.0 + np.exp(exponent))))
    q_hard = float(np.mean(r <= profile.lambda_Q * profile.native_contact_cutoff))
    return q_smooth, q_hard, n_c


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


def _slice_intersections(centroids_nm, topology, center, normal):
    points = {}
    for pf in topology.protofilaments:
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
) -> tuple[list[dict], list[str]]:
    """Compute cross-sectional flattening e_Memet & aspect ratio eta.

    Default `local_ptf` (v6.1 Revision 1): fits smooth centerline C(s), propagates a
    Parallel Transport Frame (T, N, B), and intersects each PF polyline with the true
    orthogonal plane Pi(s) = {x : (x - C(s)) . T(s) = 0} to eliminate bend-induced false ovalization.
    """
    warnings_list: list[str] = []
    z_all = (centroids_nm - origin) @ axis_unit

    # Determine valid overlapping axial range where >= 6 PFs exist
    pf_z_ranges = []
    for pf in topology.protofilaments:
        zs = z_all[pf.monomer_indices]
        if len(zs) >= 2:
            pf_z_ranges.append((float(zs.min()), float(zs.max())))
    if not pf_z_ranges:
        warnings_list.append("No protofilaments of length >= 2 available for cross-section slicing.")
        return [], warnings_list

    z_lo = float(np.percentile([r[0] for r in pf_z_ranges], 20))
    z_hi = float(np.percentile([r[1] for r in pf_z_ranges], 80))
    if z_hi - z_lo < 2.0:
        z_lo = min(r[0] for r in pf_z_ranges)
        z_hi = max(r[1] for r in pf_z_ranges)

    n_stations = max(3, int(round((z_hi - z_lo) / slice_step_nm)) + 1)
    z_stations = np.linspace(z_lo + 0.3, z_hi - 0.3, n_stations)

    # First collect preliminary centers at each z station on global planes
    raw_centers_3d: list[np.ndarray] = []
    raw_z_valid: list[float] = []
    for zq in z_stations:
        plane_o = origin + zq * axis_unit
        inter_pts = _slice_intersections(centroids_nm, topology, plane_o, axis_unit)
        if len(inter_pts) < 4:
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
            inter_pts = _slice_intersections(centroids_nm, topology, plane_o, axis_unit)
            slices_out.append(
                _evaluate_single_slice(
                    inter_pts,
                    plane_o,
                    axis_unit,
                    e1,
                    e2,
                    ref_radius_nm,
                    coord_s=float(zq),
                    slice_mode="global_z",
                )
            )
        return slices_out, warnings_list

    # slice_mode == "local_ptf"
    if len(raw_centers_3d) < 3:
        warnings_list.append(
            f"Insufficient valid axial stations ({len(raw_centers_3d)} < 3) for local_ptf centerline fit; "
            "cross-section flattening marked unavailable."
        )
        return [], warnings_list

    c_arr = np.asarray(raw_centers_3d, dtype=np.float64)
    # Arc-length parameter s along raw centerline points
    ds = np.linalg.norm(np.diff(c_arr, axis=0), axis=1)
    s_raw = np.concatenate([[0.0], np.cumsum(ds)])
    s_center = s_raw - s_raw.mean()

    # Smooth quadratic (or cubic for long tubes >= 8 stations) polynomial fit C(s)
    deg = 2 if len(s_raw) < 8 else 3
    poly_coeffs = [np.polyfit(s_center, c_arr[:, dim], deg=deg) for dim in range(3)]
    c_fit = np.column_stack([np.polyval(poly_coeffs[d], s_center) for d in range(3)])
    fit_rmse = float(np.sqrt(np.mean(np.sum((c_arr - c_fit) ** 2, axis=1))))
    if fit_rmse > 1.5:
        warnings_list.append(
            f"Centerline fit RMSE ({fit_rmse:.3f} nm > 1.5 nm) indicates severely degraded cylinder; "
            "local_ptf flattening results may be unreliable."
        )

    # Analytical tangent T(s) = dC/ds normalized
    d_coeffs = [np.polyder(pc) for pc in poly_coeffs]
    tangents = np.column_stack([np.polyval(d_coeffs[d], s_center) for d in range(3)])
    t_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / (t_norms + 1e-12)
    # Enforce orientation aligned with global axis_unit
    for m in range(len(tangents)):
        if np.dot(tangents[m], axis_unit) < 0:
            tangents[m] = -tangents[m]

    # Parallel Transport Frame (N, B)
    N_frames, B_frames = build_parallel_transport_frames(c_fit, tangents)

    for m in range(len(c_fit)):
        cm = c_fit[m]
        tm = tangents[m]
        nm = N_frames[m]
        bm = B_frames[m]
        inter_pts = _slice_intersections(centroids_nm, topology, cm, tm)
        slices_out.append(
            _evaluate_single_slice(
                inter_pts,
                cm,
                tm,
                nm,
                bm,
                ref_radius_nm,
                coord_s=float(s_raw[m]),
                slice_mode="local_ptf",
                centerline_fit_rmse_nm=fit_rmse,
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
    slice_mode: str,
    centerline_fit_rmse_nm: Optional[float] = None,
) -> dict:
    """Evaluate 2D ellipse or partial-arc radius ratio on a single cross-section plane."""
    offsets = np.asarray(list(inter_pts.values()), dtype=np.float64).reshape(-1, 3) - center_3d
    xy = np.column_stack((offsets @ n_vec, offsets @ b_vec))
    base = {
        "s_nm": round(coord_s, 4),
        "slice_coordinate_mode": slice_mode,
        "center_nm": [round(float(v), 4) for v in center_3d],
        "tangent_unit": [round(float(v), 5) for v in tangent_3d],
        "normal_unit": [round(float(v), 5) for v in tangent_3d],
        "n_points": len(inter_pts),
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
    axis_mode: Literal["anchored", "per_frame"] = "anchored",
    slice_mode: Literal["local_ptf", "global_z"] = "local_ptf",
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

    for ifc in topology.interfaces:
        vi = pf_dir_map[ifc.pf_i]
        vj = pf_dir_map[ifc.pf_j]
        alpha_ij = float(np.rad2deg(np.arccos(np.clip(np.dot(vi, vj), -1.0, 1.0))))
        dtheta_tan = float(pf_tan_tilt_map[ifc.pf_j] - pf_tan_tilt_map[ifc.pf_i])
        dtheta_rad = float(abs(pf_rad_tilt_map[ifc.pf_j] - pf_rad_tilt_map[ifc.pf_i]))

        pair_rows: list[dict] = []
        for p in ifc.pairs:
            pa, pb = pts[p.monomer_i], pts[p.monomer_j]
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
                    q_val, q_hard, n_nat_c = evaluate_contact_q(
                        full_coords_nm, contact_bank.lateral_contacts[key], contact_bank.profile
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
                q_sep = prof.lateral_Q_sep if prof else 0.30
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

    # --- Group D (Cross-sections via Local PTF or global_z) ---
    slice_metrics, slice_warnings = _compute_cross_sections(
        pts,
        topology,
        origin,
        axis_unit,
        e1,
        e2,
        ref_radius_nm=ref_radius_nm,
        slice_mode=slice_mode,
    )
    warnings_list.extend(slice_warnings)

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
    )
