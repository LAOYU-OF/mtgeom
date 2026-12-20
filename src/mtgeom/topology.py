"""Stage 0 Microtubule Integrity Audit & Dual-Branch Topology Engine.

Implements:
- Anti-PCA-flip consensus axis determination (immune to L < sqrt(6)*R short-tube flip)
- Robust 2D circle fitting (Taubin init + Huber nonlinear least-squares; soft radius prior ONLY for <180 deg arcs)
- Same-slot fragment bridging (merges protofilaments split by internal monomer vacancies within +/-0.5 nm)
- Stage 0 Integrity Report (dimer count, orphan monomers, missing PF slots, internal vacancies, Seam ID)
- 3-start helical mutual-nearest-neighbor lateral pairing separating `native_interface` vs `open_boundary`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Sequence
import numpy as np
from scipy.optimize import least_squares

from .io_readers import StructureTopology, _AA3_TO_1


@dataclass
class InternalVacancy:
    """Internal monomer/dimer vacancy detected inside a bridged protofilament."""

    pf_id: int
    slot_idx: int
    after_monomer_local_idx: int
    missing_monomers: int
    gap_nm: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProtofilamentRecord:
    """One identified protofilament (possibly containing internal vacancies)."""

    pf_id: int  # 1-based canonical PF label
    slot_idx: int  # 0-based lattice slot around the cylinder
    monomer_indices: list[int]  # ordered minus-end -> plus-end
    axial_indices: list[int]    # integer axial lattice rank (respecting internal vacancy skips)
    contiguous_segments: list[list[int]]  # list of contiguous monomer_index lists (broken at vacancies)
    internal_vacancies: list[InternalVacancy]
    azimuth_deg: float
    is_short_pf: bool  # True if len(monomer_indices) < 3

    def to_dict(self) -> dict:
        return {
            "pf_id": self.pf_id,
            "slot_idx": self.slot_idx,
            "monomer_indices": list(self.monomer_indices),
            "axial_indices": list(self.axial_indices),
            "n_monomers": len(self.monomer_indices),
            "contiguous_segments": [list(seg) for seg in self.contiguous_segments],
            "internal_vacancies": [v.to_dict() for v in self.internal_vacancies],
            "azimuth_deg": round(float(self.azimuth_deg), 3),
            "is_short_pf": self.is_short_pf,
        }


@dataclass
class LateralPairMatch:
    """One matched monomer-monomer lateral contact across adjacent protofilaments."""

    monomer_i: int
    monomer_j: int
    axial_rank: int  # 0-based from minus-end to plus-end along this interface
    ref_z_stagger_nm: float
    ref_inplane_dist_nm: float
    ref_3d_dist_nm: float
    pair_type: str  # e.g. "alpha-alpha", "beta-beta", "alpha-beta", "unknown"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InterfaceRecord:
    """Adjacent protofilament relationship (native lateral interface or topological open boundary)."""

    interface_id: str  # e.g. "PF01-PF02"
    pf_i: int  # 1-based PF ID
    pf_j: int  # 1-based PF ID (next counter-clockwise / +e_phi neighbor)
    slot_i: int
    slot_j: int
    kind: Literal["native_interface", "open_boundary"]
    lattice_kind: Literal["B-lattice", "Seam", "unknown", "open_boundary"]
    missing_slots: int
    pairs: list[LateralPairMatch] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "interface_id": self.interface_id,
            "pf_i": self.pf_i,
            "pf_j": self.pf_j,
            "slot_i": self.slot_i,
            "slot_j": self.slot_j,
            "kind": self.kind,
            "lattice_kind": self.lattice_kind,
            "missing_slots": self.missing_slots,
            "n_pairs": len(self.pairs),
            "pairs": [p.to_dict() for p in self.pairs],
        }


@dataclass
class LongitudinalPairRecord:
    """One longitudinal monomer-monomer link within a protofilament."""

    pf_id: int
    monomer_minus: int
    monomer_plus: int
    kind: Literal["intra-dimer", "inter-dimer", "unknown"]
    ref_dist_nm: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TruncatedProtofilament:
    """Protofilament missing >= 2 terminal monomers relative to full tube length."""

    pf_id: int
    slot_idx: int
    n_monomers: int
    expected_monomers: int
    missing_monomers: int
    missing_end: Literal["plus", "minus", "both"]
    present_z_range_nm: list[float]
    missing_z_range_nm: list[float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Stage0IntegrityReport:
    """Complete Stage 0 Microtubule Integrity Audit."""

    branch_mode: Literal["complete_13pf", "incomplete_or_defective"]
    topology_class: str  # e.g. "closed_cylinder(13)", "open_cylinder(12/13)", "sheet(110deg)"
    n_monomers_total: int
    n_intact_dimers: int
    n_orphan_monomers: int
    n_detached_initial_singletons: int
    n_protofilaments: int
    estimated_lattice_pf_count: int
    missing_pf_slots: list[int]
    internal_vacancies: list[dict]
    end_morphology: Literal["blunt", "tapered"]
    seam_interface_id: Optional[str]
    azimuthal_coverage_deg: float
    radius_prior_applied: bool
    ref_radius_nm: float
    ref_radius_std_nm: float
    ref_monomer_rise_nm: float
    ref_z_stagger_nm: float
    polarity_source: str
    warnings: list[str] = field(default_factory=list)
    missing_pf_ids: list[int] = field(default_factory=list)
    truncated_protofilaments: list[dict] = field(default_factory=list)
    pf_source_mapping: dict[str, str] = field(default_factory=dict)
    ring_direction: Literal["cw_from_plus", "ccw_from_plus"] = "cw_from_plus"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MicrotubuleTopology:
    """Locked reference-frame topology shared across all frames of a trajectory."""

    axis_origin_nm: np.ndarray  # (3,) point on central axis
    axis_unit: np.ndarray       # (3,) unit vector minus -> plus
    basis_e1: np.ndarray        # (3,) orthonormal x-axis in cross-section
    basis_e2: np.ndarray        # (3,) orthonormal y-axis in cross-section (e1 x e2 = axis_unit)
    ref_radius_nm: float
    protofilaments: list[ProtofilamentRecord]
    interfaces: list[InterfaceRecord]
    longitudinal_pairs: list[LongitudinalPairRecord]
    orphan_monomer_indices: list[int]
    monomer_to_pf: dict[int, int]
    monomer_to_slot: dict[int, int]
    monomer_to_axial: dict[int, int]
    stagger_sign: float  # +1.0 or -1.0 matching observed z_j - z_i along +slot_idx
    integrity_report: Stage0IntegrityReport
    ref_centroids_nm: np.ndarray  # (M, 3) reference centroids
    ref_slot_azimuth_rad: dict[int, float] = field(default_factory=dict)
    ref_seam_azimuth_rad: Optional[float] = None
    ring_direction: Literal["cw_from_plus", "ccw_from_plus"] = "cw_from_plus"


def compute_monomer_centroids(structure: StructureTopology, coords_nm: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute equal-weight backbone core centroids (M, 3) in nm for all monomers."""
    xyz = structure.coords_nm if coords_nm is None else coords_nm
    out = np.empty((len(structure.monomers), 3), dtype=np.float64)
    for idx, mon in enumerate(structure.monomers):
        sel = mon.atom_indices[mon.selected_mask]
        out[idx] = xyz[sel].mean(axis=0)
    return out


def compute_monomer_polarity_vectors(
    structure: StructureTopology, coords_nm: Optional[np.ndarray] = None
) -> np.ndarray:
    """Return T7/H8-to-T4 backbone centroid vectors (nm) in monomer order."""
    xyz = structure.coords_nm if coords_nm is None else coords_nm
    vectors = np.full((len(structure.monomers), 3), np.nan)
    for idx, mon in enumerate(structure.monomers):
        seq = "".join(_AA3_TO_1.get(name.upper(), "X") for name in mon.resnames)
        motif = "GGGTGSG" if "GGGTGSG" in seq else "GGTGSG"
        start = seq.find(motif)
        if start >= 0:
            if start + 118 > len(seq):
                continue
            t4 = mon.atom_indices[start:start + len(motif)]
            t7 = mon.atom_indices[start + 103:start + 118]
        else:
            if len(seq) < 300 or mon.subunit_type not in ("alpha", "beta"):
                continue
            t4_mask = (mon.resids >= 142) & (mon.resids <= 148)
            t7_mask = (mon.resids >= 245) & (mon.resids <= 259)
            if not (
                np.array_equal(np.sort(mon.resids[t4_mask]), np.arange(142, 149))
                and np.array_equal(np.sort(mon.resids[t7_mask]), np.arange(245, 260))
            ):
                continue
            # Some synthetic chains carry an alpha/beta label but use dummy core residues.
            if len(set(np.asarray(list(seq))[t7_mask]) - {"X"}) < 3:
                continue
            t4 = mon.atom_indices[t4_mask]
            t7 = mon.atom_indices[t7_mask]
        vectors[idx] = xyz[t4].mean(axis=0) - xyz[t7].mean(axis=0)
    return vectors


def make_orthonormal_basis(axis_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return right-handed (e1, e2) perpendicular to axis_unit so e1 x e2 = axis_unit."""
    a = axis_unit / np.linalg.norm(axis_unit)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = ref - np.dot(ref, a) * a
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def taubin_circle_fit(xy: np.ndarray) -> tuple[float, float, float]:
    """Algebraic Taubin 2D circle fit (fast, unbiased initial guess for nonlinear refinement)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 3:
        c = pts.mean(axis=0)
        return float(c[0]), float(c[1]), 11.13
    mean = pts.mean(axis=0)
    x = pts[:, 0] - mean[0]
    y = pts[:, 1] - mean[1]
    z = x * x + y * y
    z_mean = z.mean()
    z0 = (z - z_mean) / (2.0 * np.sqrt(z_mean) + 1e-12)
    Z = np.column_stack([z0, x, y])
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    A = vt[-1]
    a0 = A[0] / (2.0 * np.sqrt(z_mean) + 1e-12)
    if abs(a0) < 1e-10:
        return float(mean[0]), float(mean[1]), float(np.mean(np.hypot(x, y)) or 11.13)
    xc = -A[1] / (2.0 * a0)
    yc = -A[2] / (2.0 * a0)
    r = float(np.sqrt(max(1e-6, xc * xc + yc * yc + z_mean)))
    return float(xc + mean[0]), float(yc + mean[1]), r


def robust_circle_fit_2d(
    xy: np.ndarray,
    *,
    radius_prior_nm: Optional[tuple[float, float]] = None,
    huber_scale_nm: float = 0.5,
) -> tuple[float, float, float, float]:
    """Huber-robust 2D circle fit returning (xc, yc, R, rmse_nm)."""
    pts = np.asarray(xy, dtype=np.float64)
    if len(pts) < 3:
        c = pts.mean(axis=0)
        r0 = float(np.mean(np.linalg.norm(pts - c, axis=1))) if len(pts) >= 2 else 11.13
        return float(c[0]), float(c[1]), max(r0, 1.0), 0.0

    xc0, yc0, r0 = taubin_circle_fit(pts)
    if radius_prior_nm is not None:
        r_lo, r_hi = radius_prior_nm
        r0 = float(np.clip(r0, r_lo, r_hi))
        # Ensure initial center sits on the concave side at plausible distance
        if not np.isfinite(xc0) or not np.isfinite(yc0) or np.hypot(xc0 - pts[:, 0].mean(), yc0 - pts[:, 1].mean()) > 30.0:
            xc0, yc0 = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        bounds = ([-np.inf, -np.inf, r_lo], [np.inf, np.inf, r_hi])
    else:
        r0 = float(np.clip(r0, 2.0, 50.0))
        bounds = ([-np.inf, -np.inf, 2.0], [np.inf, np.inf, 60.0])

    def resid(params):
        xc, yc, r = params
        return np.hypot(pts[:, 0] - xc, pts[:, 1] - yc) - r

    res = least_squares(
        resid,
        x0=np.array([xc0, yc0, r0], dtype=np.float64),
        bounds=bounds,
        loss="huber",
        f_scale=huber_scale_nm,
        max_nfev=300,
    )
    xc, yc, r = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    radial_err = np.hypot(pts[:, 0] - xc, pts[:, 1] - yc) - r
    rmse = float(np.sqrt(np.mean(radial_err ** 2)))
    return xc, yc, r, rmse


def _angular_coverage_deg(angles_rad: np.ndarray) -> float:
    """Compute circular span covered by a set of azimuth angles in [0, 360]."""
    if len(angles_rad) <= 1:
        return 0.0
    ang = np.sort(np.mod(angles_rad, 2.0 * np.pi))
    gaps = np.diff(ang)
    wrap_gap = (ang[0] + 2.0 * np.pi) - ang[-1]
    max_gap = float(max(gaps.max(), wrap_gap))
    return float(np.rad2deg(2.0 * np.pi - max_gap))


def _chain_longitudinal_fragments(
    centroids_nm: np.ndarray,
    *,
    long_bond_range_nm: tuple[float, float] = (2.9, 5.1),
    max_bend_deg: float = 45.0,
) -> tuple[list[list[int]], list[int]]:
    """Chain monomers into contiguous longitudinal fragments using distance + collinearity."""
    n = len(centroids_nm)
    if n == 0:
        return [], []
    diff = centroids_nm[:, None, :] - centroids_nm[None, :, :]
    dmat = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dmat, np.inf)

    lo, hi = long_bond_range_nm
    min_opp_cos = -np.cos(np.deg2rad(max_bend_deg))  # opposite vectors => dot <= -cos(45 deg)

    directed_adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for i in range(n):
        cands = [int(j) for j in np.where((dmat[i] >= lo) & (dmat[i] <= hi))[0]]
        if not cands:
            continue
        cands.sort(key=lambda j: dmat[i, j])
        chosen = [cands[0]]
        v1 = centroids_nm[cands[0]] - centroids_nm[i]
        v1 /= np.linalg.norm(v1)
        for j in cands[1:]:
            v2 = centroids_nm[j] - centroids_nm[i]
            v2 /= np.linalg.norm(v2)
            if float(np.dot(v1, v2)) <= min_opp_cos:
                chosen.append(j)
                break
        directed_adj[i] = chosen

    # Keep mutual edges so every node has degree <= 2
    adj: dict[int, list[int]] = {i: [] for i in range(n)}
    for i in range(n):
        for j in directed_adj[i]:
            if i in directed_adj[j]:
                adj[i].append(j)

    visited = set()
    fragments: list[list[int]] = []
    singletons: list[int] = []

    # Start from endpoints (degree == 1)
    for i in range(n):
        if i in visited or len(adj[i]) != 1:
            continue
        chain = [i]
        visited.add(i)
        cur = i
        while True:
            nbs = [j for j in adj[cur] if j not in visited]
            if not nbs:
                break
            cur = nbs[0]
            chain.append(cur)
            visited.add(cur)
        fragments.append(chain)

    # Handle any isolated singletons or rare cycles
    for i in range(n):
        if i in visited:
            continue
        if len(adj[i]) == 0:
            visited.add(i)
            singletons.append(i)
        else:
            chain = [i]
            visited.add(i)
            cur = i
            while True:
                nbs = [j for j in adj[cur] if j not in visited]
                if not nbs:
                    break
                cur = nbs[0]
                chain.append(cur)
                visited.add(cur)
            fragments.append(chain)

    return fragments, singletons


def _consensus_axis_from_fragments(
    centroids_nm: np.ndarray,
    fragments: list[list[int]],
    huber_rad: float = 0.15,
) -> np.ndarray:
    """Compute Huber-reweighted consensus longitudinal axis from fragment directions."""
    dirs = []
    weights = []
    for frag in fragments:
        if len(frag) < 2:
            continue
        pts = centroids_nm[frag]
        # SVD principal direction of fragment, aligned with end-to-end vector
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        d = vt[0]
        if np.dot(d, pts[-1] - pts[0]) < 0:
            d = -d
        dirs.append(d / np.linalg.norm(d))
        weights.append(float(len(frag) - 1))

    if not dirs:
        # Fallback to global PCA only if zero fragments of length >= 2 exist
        centered = centroids_nm - centroids_nm.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        return vt[0] / np.linalg.norm(vt[0])

    dirs_arr = np.asarray(dirs, dtype=np.float64)
    w_base = np.asarray(weights, dtype=np.float64)
    # Seed hemisphere with the longest fragment
    seed = dirs_arr[int(np.argmax(w_base))].copy()
    for k in range(len(dirs_arr)):
        if np.dot(dirs_arr[k], seed) < 0:
            dirs_arr[k] = -dirs_arr[k]

    axis = np.sum(dirs_arr * w_base[:, None], axis=0)
    axis /= np.linalg.norm(axis)

    for _ in range(6):
        dots = np.clip(dirs_arr @ axis, -1.0, 1.0)
        angles = np.arccos(dots)
        h_w = np.where(angles <= huber_rad, 1.0, huber_rad / (angles + 1e-12))
        w = w_base * h_w
        new_axis = np.sum(dirs_arr * w[:, None], axis=0)
        norm = np.linalg.norm(new_axis)
        if norm < 1e-12:
            break
        axis = new_axis / norm
    return axis


def _determine_polarity(
    centroids_nm: np.ndarray,
    fragments: list[list[int]],
    subunit_types: Sequence[str],
    axis_unit: np.ndarray,
    monomer_polarity_vectors: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, str]:
    """Orient axis_unit from the biological minus end to the plus end."""
    # Vote 0: An internal monomer landmark is independent of where a PF was cut.
    if monomer_polarity_vectors is not None:
        vectors = np.asarray(monomer_polarity_vectors, dtype=np.float64)
        if vectors.shape != centroids_nm.shape:
            raise ValueError("Monomer polarity vectors must match the shape of the monomer centroids.")
        projections = vectors[np.isfinite(vectors).all(axis=1)] @ axis_unit
        if len(projections) >= 2:
            mean_proj = float(np.mean(projections))
            sign = np.sign(mean_proj)
            if abs(mean_proj) >= 0.5 and np.mean(sign * projections > 0) >= 0.8:
                return sign * axis_unit, "monomer_t7_t4_structure"

    # Orient every fragment along current axis_unit first
    ordered_frags: list[list[int]] = []
    for frag in fragments:
        if len(frag) < 2:
            continue
        if np.dot(centroids_nm[frag[-1]] - centroids_nm[frag[0]], axis_unit) < 0:
            ordered_frags.append(list(reversed(frag)))
        else:
            ordered_frags.append(list(frag))

    # Vote 1: Even-length alternating alpha/beta chains terminate with alpha at minus-end, beta at plus-end
    ab_end_votes = 0
    ba_end_votes = 0
    ab_dists: list[float] = []
    ba_dists: list[float] = []

    for frag in ordered_frags:
        types = [subunit_types[m] for m in frag]
        if all(t in ("alpha", "beta") for t in types):
            if len(frag) % 2 == 0:
                if types[0] == "alpha" and types[-1] == "beta":
                    ab_end_votes += 1
                elif types[0] == "beta" and types[-1] == "alpha":
                    ba_end_votes += 1
            for k in range(len(frag) - 1):
                d = float(np.linalg.norm(centroids_nm[frag[k + 1]] - centroids_nm[frag[k]]))
                if types[k] == "alpha" and types[k + 1] == "beta":
                    ab_dists.append(d)
                elif types[k] == "beta" and types[k + 1] == "alpha":
                    ba_dists.append(d)

    if ab_end_votes > ba_end_votes and ab_end_votes >= 2:
        return axis_unit, "sequence_dimer_ends"
    if ba_end_votes > ab_end_votes and ba_end_votes >= 2:
        return -axis_unit, "sequence_dimer_ends"

    # Vote 2: Intra-dimer (alpha->beta along - -> +) is shorter than inter-dimer (beta->alpha)
    if len(ab_dists) >= 3 and len(ba_dists) >= 3:
        mean_ab = float(np.mean(ab_dists))
        mean_ba = float(np.mean(ba_dists))
        if abs(mean_ab - mean_ba) > 0.02:
            if mean_ab < mean_ba:
                return axis_unit, "intra_vs_inter_dimer_spacing"
            return -axis_unit, "intra_vs_inter_dimer_spacing"

    # Vote 3: Geometric fallback (+z positive)
    if axis_unit[2] < 0:
        return -axis_unit, "geometric_fallback_pos_z"
    return axis_unit, "geometric_fallback_pos_z"


def _match_lateral_pair_lists(
    pts: np.ndarray,
    origin: np.ndarray,
    axis_unit: np.ndarray,
    mons_a: Sequence[int],
    mons_b: Sequence[int],
    subunit_types: Sequence[str],
    stagger_window_nm: float,
) -> list[LateralPairMatch]:
    """Mutual-nearest-neighbor lateral pairing along z between two adjacent protofilaments."""
    if not mons_a or not mons_b:
        return []
    za = (pts[list(mons_a)] - origin) @ axis_unit
    zb = (pts[list(mons_b)] - origin) @ axis_unit

    best_b_for_a: dict[int, int] = {}
    for ia, z_a in enumerate(za):
        diffs = np.abs(zb - z_a)
        ib = int(np.argmin(diffs))
        if diffs[ib] <= stagger_window_nm:
            best_b_for_a[ia] = ib

    best_a_for_b: dict[int, int] = {}
    for ib, z_b in enumerate(zb):
        diffs = np.abs(za - z_b)
        ia = int(np.argmin(diffs))
        if diffs[ia] <= stagger_window_nm:
            best_a_for_b[ib] = ia

    matched: list[LateralPairMatch] = []
    for ia, ib in sorted(best_b_for_a.items()):
        if best_a_for_b.get(ib) != ia:
            continue
        ma = int(mons_a[ia])
        mb = int(mons_b[ib])
        dr = pts[mb] - pts[ma]
        dz = float(np.dot(dr, axis_unit))
        d_inplane = float(np.linalg.norm(dr - dz * axis_unit))
        d_3d = float(np.linalg.norm(dr))
        ta, tb = subunit_types[ma], subunit_types[mb]
        if ta in ("alpha", "beta") and tb in ("alpha", "beta"):
            ptype = f"{ta}-{tb}"
        else:
            ptype = "unknown"
        matched.append(
            LateralPairMatch(
                monomer_i=ma,
                monomer_j=mb,
                axial_rank=len(matched),
                ref_z_stagger_nm=dz,
                ref_inplane_dist_nm=d_inplane,
                ref_3d_dist_nm=d_3d,
                pair_type=ptype,
            )
        )
    return matched


def analyze_stage0_topology(
    centroids_nm: np.ndarray,
    subunit_types: Sequence[Literal["alpha", "beta", "unknown"]],
    *,
    long_bond_range_nm: tuple[float, float] = (2.9, 5.1),
    stagger_window_nm: float = 2.0,
    bridge_tol_nm: float = 0.5,
    radius_prior_nm: tuple[float, float] = (8.0, 15.0),
    target_pf_count: int = 13,
    native_max_inplane_nm: float = 7.0,
    monomer_labels: Optional[Sequence[str]] = None,
    monomer_polarity_vectors: Optional[np.ndarray] = None,
) -> MicrotubuleTopology:
    """Execute Stage 0 Microtubule Integrity Audit and build locked reference topology."""
    pts = np.asarray(centroids_nm, dtype=np.float64)
    n_mon = len(pts)
    warnings_list: list[str] = []

    # 1. Longitudinal chaining
    fragments, singletons = _chain_longitudinal_fragments(pts, long_bond_range_nm=long_bond_range_nm)

    # Estimate observed longitudinal monomer spacing
    long_steps = []
    for frag in fragments:
        for k in range(len(frag) - 1):
            long_steps.append(float(np.linalg.norm(pts[frag[k + 1]] - pts[frag[k]])))
    obs_mon_rise = float(np.median(long_steps)) if long_steps else 4.07

    # 2. Consensus axis & polarity (- -> +)
    raw_axis = _consensus_axis_from_fragments(pts, fragments)
    axis_unit, polarity_source = _determine_polarity(
        pts, fragments, subunit_types, raw_axis, monomer_polarity_vectors
    )
    e1, e2 = make_orthonormal_basis(axis_unit)

    # Orient all fragments minus -> plus
    oriented_frags: list[list[int]] = []
    for frag in fragments:
        if len(frag) >= 2 and np.dot(pts[frag[-1]] - pts[frag[0]], axis_unit) < 0:
            oriented_frags.append(list(reversed(frag)))
        else:
            oriented_frags.append(list(frag))

    # 3. Initial cross-section circle fit using fragment centroids
    if oriented_frags:
        frag_pts_3d = np.array([pts[f].mean(axis=0) for f in oriented_frags], dtype=np.float64)
    else:
        frag_pts_3d = pts.copy()

    anchor = pts.mean(axis=0)
    frag_xy = np.column_stack([(frag_pts_3d - anchor) @ e1, (frag_pts_3d - anchor) @ e2])

    # Preliminary unconstrained fit to inspect angular coverage
    xc_u, yc_u, r_u, _ = robust_circle_fit_2d(frag_xy, radius_prior_nm=None)
    prelim_angles = np.arctan2(frag_xy[:, 1] - yc_u, frag_xy[:, 0] - xc_u)
    prelim_cov = _angular_coverage_deg(prelim_angles)

    radius_prior_applied = False
    if prelim_cov < 180.0 or len(frag_xy) < 6:
        xc, yc, r_fit, _ = robust_circle_fit_2d(frag_xy, radius_prior_nm=radius_prior_nm)
        radius_prior_applied = True
        if prelim_cov < 180.0:
            warnings_list.append(
                f"Small partial arc detected (coverage={prelim_cov:.1f} deg < 180 deg); "
                f"applied physical radius prior {radius_prior_nm} nm for stable 2D circle fit."
            )
    else:
        xc, yc, r_fit = xc_u, yc_u, r_u

    origin = anchor + xc * e1 + yc * e2

    # 4. Same-slot fragment bridging (merge protofilaments split by internal monomer vacancies)
    all_units: list[list[int]] = [list(f) for f in oriented_frags] + [[s] for s in singletons]
    unit_az: list[float] = []
    unit_zrange: list[tuple[float, float]] = []
    for u in all_units:
        c = pts[u].mean(axis=0) - origin
        az = float(np.mod(np.arctan2(np.dot(c, e2), np.dot(c, e1)), 2.0 * np.pi))
        zs = (pts[u] - origin) @ axis_unit
        unit_az.append(az)
        unit_zrange.append((float(zs.min()), float(zs.max())))

    # Estimate canonical angular step
    delta_phi_0 = 2.0 * np.pi / float(target_pf_count)
    slot_merge_tol = 0.35 * delta_phi_0  # ~9.69 deg for 13-PF

    # Greedy co-azimuthal grouping (sorted by fragment length descending so longer runs anchor slots)
    order_by_len = sorted(range(len(all_units)), key=lambda idx: len(all_units[idx]), reverse=True)
    slot_groups: list[list[int]] = []
    slot_group_az: list[float] = []
    for uid in order_by_len:
        az = unit_az[uid]
        z_lo, z_hi = unit_zrange[uid]
        placed = False
        for g_idx, g_az in enumerate(slot_group_az):
            dphi = abs(np.arctan2(np.sin(az - g_az), np.cos(az - g_az)))
            if dphi > slot_merge_tol:
                continue
            # Check non-overlapping axial ranges with all members of this group
            overlaps = False
            for existing_uid in slot_groups[g_idx]:
                ez_lo, ez_hi = unit_zrange[existing_uid]
                if not (z_hi < ez_lo - 1.5 or z_lo > ez_hi + 1.5):
                    overlaps = True
                    break
            if not overlaps:
                slot_groups[g_idx].append(uid)
                # Update circular mean azimuth weighted by monomer count
                all_m = [m for member in slot_groups[g_idx] for m in all_units[member]]
                c_all = pts[all_m].mean(axis=0) - origin
                slot_group_az[g_idx] = float(
                    np.mod(np.arctan2(np.dot(c_all, e2), np.dot(c_all, e1)), 2.0 * np.pi)
                )
                placed = True
                break
        if not placed:
            slot_groups.append([uid])
            slot_group_az.append(az)

    # For each azimuthal group, bridge consecutive fragments if gap matches (k+1)*L_mon within +/- bridge_tol_nm
    proto_raw: list[dict] = []
    orphan_singletons: list[int] = []
    for g_idx, group_uids in enumerate(slot_groups):
        # Sort fragments along minus -> plus (increasing z)
        group_uids.sort(key=lambda uid: unit_zrange[uid][0])
        merged_runs: list[dict] = []
        for uid in group_uids:
            seg = list(all_units[uid])
            if not merged_runs:
                merged_runs.append({"segments": [seg], "vacancies": []})
                continue
            prev_run = merged_runs[-1]
            prev_last = prev_run["segments"][-1][-1]
            next_first = seg[0]
            dz = float((pts[next_first] - pts[prev_last]) @ axis_unit)
            # Check integer multiple k >= 1 missing monomers
            k_float = dz / obs_mon_rise - 1.0
            k_int = int(round(k_float))
            if k_int >= 1 and abs(dz - (k_int + 1) * obs_mon_rise) <= bridge_tol_nm:
                prev_run["vacancies"].append(
                    {
                        "after_local_idx": sum(len(s) for s in prev_run["segments"]) - 1,
                        "missing_monomers": k_int,
                        "gap_nm": dz,
                    }
                )
                prev_run["segments"].append(seg)
            else:
                merged_runs.append({"segments": [seg], "vacancies": []})

        for run in merged_runs:
            mons = [m for s in run["segments"] for m in s]
            if len(mons) == 1:
                orphan_singletons.append(mons[0])
                continue
            c = pts[mons].mean(axis=0) - origin
            az = float(np.mod(np.arctan2(np.dot(c, e2), np.dot(c, e1)), 2.0 * np.pi))
            proto_raw.append(
                {
                    "monomers": mons,
                    "segments": run["segments"],
                    "vacancies": run["vacancies"],
                    "az": az,
                }
            )

    # Re-fit circle center cleanly using all final protofilaments
    if len(proto_raw) >= 3:
        pf_centers_3d = np.array([pts[p["monomers"]].mean(axis=0) for p in proto_raw], dtype=np.float64)
        pf_xy = np.column_stack([(pf_centers_3d - anchor) @ e1, (pf_centers_3d - anchor) @ e2])
        cov_deg = _angular_coverage_deg(np.array([p["az"] for p in proto_raw]))
        prior = radius_prior_nm if cov_deg < 180.0 else None
        xc, yc, r_fit, _ = robust_circle_fit_2d(pf_xy, radius_prior_nm=prior)
        radius_prior_applied = prior is not None
        origin = anchor + xc * e1 + yc * e2
        for p in proto_raw:
            c = pts[p["monomers"]].mean(axis=0) - origin
            p["az"] = float(np.mod(np.arctan2(np.dot(c, e2), np.dot(c, e1)), 2.0 * np.pi))
    else:
        cov_deg = _angular_coverage_deg(np.array([p["az"] for p in proto_raw])) if proto_raw else 0.0

    # Sort protofilaments around the cylinder (increasing azimuth = CCW viewed from +end)
    proto_raw.sort(key=lambda p: p["az"])
    n_pf = len(proto_raw)

    # Estimate canonical PF lattice count (locked at Stage 0!)
    if n_pf >= 3:
        azs = np.array([p["az"] for p in proto_raw])
        gaps = np.diff(np.append(azs, azs[0] + 2.0 * np.pi))
        # Use median small gap to infer lattice count, snapped near target_pf_count if close
        small_gaps = gaps[gaps < 1.5 * (2.0 * np.pi / target_pf_count)]
        if len(small_gaps) >= 2:
            med_gap = float(np.median(small_gaps))
            est_n = int(round(2.0 * np.pi / med_gap))
        else:
            est_n = int(round(2.0 * np.pi * r_fit / 5.33))
        if n_pf == target_pf_count and abs(est_n - target_pf_count) <= 1:
            est_n = target_pf_count
        est_n = max(est_n, n_pf)
    else:
        est_n = target_pf_count

    def _assign_slots(items: list[dict], *, cw: bool, est_n_in: int) -> tuple[list[int], int]:
        n_it = len(items)
        if n_it == 0:
            return [], est_n_in
        if n_it == 1:
            return [0], est_n_in
        s_rad = 2.0 * np.pi / float(est_n_in)
        slots = [0]
        cur = 0
        for i in range(1, n_it):
            if cw:
                dphi = float(np.mod(items[i - 1]["az"] - items[i]["az"], 2.0 * np.pi))
            else:
                dphi = float(np.mod(items[i]["az"] - items[i - 1]["az"], 2.0 * np.pi))
            cur += max(1, int(round(dphi / s_rad)))
            slots.append(cur)
        if cw:
            wrap_dphi = float(np.mod(items[-1]["az"] - items[0]["az"], 2.0 * np.pi))
        else:
            wrap_dphi = float(np.mod(items[0]["az"] - items[-1]["az"], 2.0 * np.pi))
        wrap_steps = max(1, int(round(wrap_dphi / s_rad)))
        total_s = cur + wrap_steps
        est_out = est_n_in
        if n_it == target_pf_count and total_s == target_pf_count:
            est_out = target_pf_count
        elif total_s >= n_it:
            est_out = total_s
        return slots, est_out

    # Determine canonical ring direction so PF_i -> PF_{i+1} follows positive axial stagger (dz > 0).
    # For standard 13_3 left-handed microtubules, positive stagger runs clockwise viewed from +end.
    prelim_slots_ccw, prelim_est_n = _assign_slots(proto_raw, cw=False, est_n_in=est_n)
    b_dz_ccw: list[float] = []
    all_dz_ccw: list[float] = []
    if n_pf >= 2:
        for idx in range(n_pf):
            if n_pf == 2 and idx == 1:
                continue
            nxt = (idx + 1) % n_pf
            s_diff = (prelim_slots_ccw[nxt] - prelim_slots_ccw[idx]) % prelim_est_n
            if s_diff == 0:
                s_diff = prelim_est_n
            if s_diff != 1:
                continue
            matched = _match_lateral_pair_lists(
                pts, origin, axis_unit,
                proto_raw[idx]["monomers"], proto_raw[nxt]["monomers"],
                subunit_types, stagger_window_nm,
            )
            if not matched:
                continue
            mean_ip = float(np.mean([m.ref_inplane_dist_nm for m in matched]))
            if mean_ip >= native_max_inplane_nm:
                continue
            homo = sum(1 for m in matched if m.pair_type in ("alpha-alpha", "beta-beta"))
            hetero = sum(1 for m in matched if m.pair_type in ("alpha-beta", "beta-alpha"))
            dz_vals = [m.ref_z_stagger_nm for m in matched]
            all_dz_ccw.extend(dz_vals)
            if homo > hetero and homo >= 1:
                b_dz_ccw.extend(dz_vals)

    dz_probe = b_dz_ccw if b_dz_ccw else all_dz_ccw
    med_dz_ccw = float(np.median(dz_probe)) if dz_probe else 0.0
    if med_dz_ccw > 0.15:
        traverse_cw = False
        ring_direction: Literal["cw_from_plus", "ccw_from_plus"] = "ccw_from_plus"
    else:
        traverse_cw = True
        ring_direction = "cw_from_plus"

    if traverse_cw and n_pf >= 2:
        proto_raw = list(reversed(proto_raw))

    slot_indices, est_n = _assign_slots(proto_raw, cw=traverse_cw, est_n_in=est_n)

    # Detect Seam in canonical ring order and rotate slots so Seam sits at PF{est_n:02d}-PF01
    seam_pair_idx: Optional[int] = None
    best_seam_score = 0
    if n_pf >= 2:
        for idx in range(n_pf):
            if n_pf == 2 and idx == 1:
                continue
            nxt = (idx + 1) % n_pf
            s_diff = (slot_indices[nxt] - slot_indices[idx]) % est_n
            if s_diff == 0:
                s_diff = est_n
            if s_diff != 1:
                continue
            matched = _match_lateral_pair_lists(
                pts, origin, axis_unit,
                proto_raw[idx]["monomers"], proto_raw[nxt]["monomers"],
                subunit_types, stagger_window_nm,
            )
            if not matched:
                continue
            mean_ip = float(np.mean([m.ref_inplane_dist_nm for m in matched]))
            if mean_ip >= native_max_inplane_nm:
                continue
            homo = sum(1 for m in matched if m.pair_type in ("alpha-alpha", "beta-beta"))
            hetero = sum(1 for m in matched if m.pair_type in ("alpha-beta", "beta-alpha"))
            if hetero > homo and hetero >= 1 and (hetero - homo) > best_seam_score:
                best_seam_score = hetero - homo
                seam_pair_idx = idx

    if seam_pair_idx is not None:
        start_idx = (seam_pair_idx + 1) % n_pf
        start_slot = slot_indices[start_idx]
        proto_raw = proto_raw[start_idx:] + proto_raw[:start_idx]
        slot_indices = [
            (s - start_slot) % est_n
            for s in (slot_indices[start_idx:] + slot_indices[:start_idx])
        ]

    # Build canonical PF records preserving missing slot IDs (pf_id = slot + 1)
    pfs: list[ProtofilamentRecord] = []
    all_vacancies: list[InternalVacancy] = []
    monomer_to_pf: dict[int, int] = {}
    monomer_to_slot: dict[int, int] = {}
    monomer_to_axial: dict[int, int] = {}

    for idx, p in enumerate(proto_raw):
        slot = slot_indices[idx]
        pf_id = slot + 1
        mons = p["monomers"]
        segs = p["segments"]
        # Assign axial integer indices respecting internal vacancies
        axial_ids: list[int] = []
        vacs: list[InternalVacancy] = []
        vac_by_after = {v["after_local_idx"]: v for v in p["vacancies"]}
        cur_ax = 0
        for local_k, m_idx in enumerate(mons):
            axial_ids.append(cur_ax)
            monomer_to_pf[m_idx] = pf_id
            monomer_to_slot[m_idx] = slot
            monomer_to_axial[m_idx] = cur_ax
            if local_k in vac_by_after:
                vinfo = vac_by_after[local_k]
                vac = InternalVacancy(
                    pf_id=pf_id,
                    slot_idx=slot,
                    after_monomer_local_idx=local_k,
                    missing_monomers=int(vinfo["missing_monomers"]),
                    gap_nm=float(vinfo["gap_nm"]),
                )
                vacs.append(vac)
                all_vacancies.append(vac)
                cur_ax += 1 + int(vinfo["missing_monomers"])
            else:
                cur_ax += 1

        pfs.append(
            ProtofilamentRecord(
                pf_id=pf_id,
                slot_idx=slot,
                monomer_indices=mons,
                axial_indices=axial_ids,
                contiguous_segments=segs,
                internal_vacancies=vacs,
                azimuth_deg=float(np.rad2deg(p["az"])),
                is_short_pf=(len(mons) < 3),
            )
        )

    # 5. Build adjacent interfaces & 3-start mutual-nearest-neighbor lateral pairing
    interfaces: list[InterfaceRecord] = []
    seam_interface_id: Optional[str] = None
    observed_staggers: list[float] = []
    observed_stagger_signed: list[float] = []

    for idx in range(n_pf):
        pf_a = pfs[idx]
        pf_b = pfs[(idx + 1) % n_pf] if n_pf >= 2 else None
        if pf_b is None or (n_pf == 2 and idx == 1):
            continue
        slot_diff = (pf_b.slot_idx - pf_a.slot_idx) % est_n
        if slot_diff == 0:
            slot_diff = est_n

        matched = _match_lateral_pair_lists(
            pts, origin, axis_unit,
            pf_a.monomer_indices, pf_b.monomer_indices,
            subunit_types, stagger_window_nm,
        )

        mean_inplane = float(np.mean([m.ref_inplane_dist_nm for m in matched])) if matched else np.inf
        is_native = (slot_diff == 1) and (mean_inplane < native_max_inplane_nm) and (len(matched) > 0)
        iface_id = f"PF{pf_a.pf_id:02d}-PF{pf_b.pf_id:02d}"

        if is_native:
            homo = sum(1 for m in matched if m.pair_type in ("alpha-alpha", "beta-beta"))
            hetero = sum(1 for m in matched if m.pair_type in ("alpha-beta", "beta-alpha"))
            if hetero > homo and hetero >= 1:
                lat_kind: Literal["B-lattice", "Seam", "unknown", "open_boundary"] = "Seam"
                if seam_interface_id is None:
                    seam_interface_id = iface_id
            elif homo > hetero and homo >= 1:
                lat_kind = "B-lattice"
            else:
                lat_kind = "unknown"
            for m in matched:
                observed_staggers.append(abs(m.ref_z_stagger_nm))
                observed_stagger_signed.append(m.ref_z_stagger_nm)
            interfaces.append(
                InterfaceRecord(
                    interface_id=iface_id,
                    pf_i=pf_a.pf_id,
                    pf_j=pf_b.pf_id,
                    slot_i=pf_a.slot_idx,
                    slot_j=pf_b.slot_idx,
                    kind="native_interface",
                    lattice_kind=lat_kind,
                    missing_slots=0,
                    pairs=matched,
                )
            )
        else:
            interfaces.append(
                InterfaceRecord(
                    interface_id=iface_id,
                    pf_i=pf_a.pf_id,
                    pf_j=pf_b.pf_id,
                    slot_i=pf_a.slot_idx,
                    slot_j=pf_b.slot_idx,
                    kind="open_boundary",
                    lattice_kind="open_boundary",
                    missing_slots=max(0, slot_diff - 1),
                    pairs=matched,  # kept for tracking open_boundary chord width!
                )
            )

    # 6. Reference slot azimuths (all 0..est_n-1, interpolating missing slots) & reference Seam azimuth
    dir_sign = -1.0 if traverse_cw else 1.0
    step_rad_final = 2.0 * np.pi / float(max(1, est_n))
    obs_slot_az: dict[int, float] = {pf.slot_idx: float(np.deg2rad(pf.azimuth_deg)) for pf in pfs}
    ref_slot_azimuth_rad: dict[int, float] = {}
    if obs_slot_az:
        occ_sorted = sorted(obs_slot_az.keys())
        for s in range(est_n):
            if s in obs_slot_az:
                ref_slot_azimuth_rad[s] = obs_slot_az[s]
            else:
                # Find nearest flanking occupied slots around the ring
                prev_cands = [o for o in occ_sorted if o < s]
                s_prev = prev_cands[-1] if prev_cands else occ_sorted[-1]
                next_cands = [o for o in occ_sorted if o > s]
                s_next = next_cands[0] if next_cands else occ_sorted[0]
                d_prev = (s - s_prev) % est_n
                d_total = (s_next - s_prev) % est_n
                if d_total == 0:
                    az_s = obs_slot_az[s_prev] + dir_sign * d_prev * step_rad_final
                else:
                    arc = dir_sign * float(
                        np.mod(dir_sign * (obs_slot_az[s_next] - obs_slot_az[s_prev]), 2.0 * np.pi)
                    )
                    if abs(arc) < 1e-9:
                        arc = dir_sign * 2.0 * np.pi
                    az_s = obs_slot_az[s_prev] + arc * (d_prev / float(d_total))
                ref_slot_azimuth_rad[s] = float(np.mod(az_s, 2.0 * np.pi))

    ref_seam_azimuth_rad: Optional[float] = None
    seam_ifc = next((ifc for ifc in interfaces if ifc.lattice_kind == "Seam"), None)
    if seam_ifc is not None and seam_ifc.slot_i in ref_slot_azimuth_rad and seam_ifc.slot_j in ref_slot_azimuth_rad:
        a_i = ref_slot_azimuth_rad[seam_ifc.slot_i]
        a_j = ref_slot_azimuth_rad[seam_ifc.slot_j]
        v_seam = np.array([np.cos(a_i) + np.cos(a_j), np.sin(a_i) + np.sin(a_j)], dtype=np.float64)
        if np.linalg.norm(v_seam) > 1e-9:
            ref_seam_azimuth_rad = float(np.mod(np.arctan2(v_seam[1], v_seam[0]), 2.0 * np.pi))

    # 7. Longitudinal pairs (intra-dimer vs inter-dimer, skipping internal vacancies)
    long_pairs: list[LongitudinalPairRecord] = []
    n_intact_dimers = 0
    paired_in_dimer = set()
    for pf in pfs:
        for seg in pf.contiguous_segments:
            for k in range(len(seg) - 1):
                m_lo, m_hi = seg[k], seg[k + 1]
                t_lo, t_hi = subunit_types[m_lo], subunit_types[m_hi]
                d = float(np.linalg.norm(pts[m_hi] - pts[m_lo]))
                if t_lo == "alpha" and t_hi == "beta":
                    lkind: Literal["intra-dimer", "inter-dimer", "unknown"] = "intra-dimer"
                    if m_lo not in paired_in_dimer and m_hi not in paired_in_dimer:
                        n_intact_dimers += 1
                        paired_in_dimer.add(m_lo)
                        paired_in_dimer.add(m_hi)
                elif t_lo == "beta" and t_hi == "alpha":
                    lkind = "inter-dimer"
                else:
                    lkind = "unknown"
                long_pairs.append(
                    LongitudinalPairRecord(
                        pf_id=pf.pf_id,
                        monomer_minus=m_lo,
                        monomer_plus=m_hi,
                        kind=lkind,
                        ref_dist_nm=d,
                    )
                )

    # If subunit_types were all unknown, estimate intact dimers as floor(len/2) per contiguous segment
    if all(t == "unknown" for t in subunit_types):
        n_intact_dimers = sum(len(seg) // 2 for pf in pfs for seg in pf.contiguous_segments)
        n_orphan_mon = n_mon - 2 * n_intact_dimers
    else:
        n_orphan_mon = n_mon - len(paired_in_dimer)

    # Radial stats
    rel = pts - origin
    r_vals = np.linalg.norm(rel - np.outer(rel @ axis_unit, axis_unit), axis=1)
    ref_r_mean = float(r_vals.mean())
    ref_r_std = float(r_vals.std())

    stagger_med = float(np.median(observed_staggers)) if observed_staggers else 0.938
    stagger_sign = 1.0 if (not observed_stagger_signed or np.median(observed_stagger_signed) >= 0) else -1.0

    # 8. Detect truncated / partially deleted protofilaments
    pf_lengths = [len(pf.monomer_indices) for pf in pfs]
    truncated_pfs: list[TruncatedProtofilament] = []
    if pfs and max(pf_lengths) >= 4:
        max_len = max(pf_lengths)
        full_lens = [L for L in pf_lengths if L >= 0.75 * max_len]
        expected_len = int(round(float(np.median(full_lens)))) if full_lens else max_len
        pf_z_bounds: dict[int, tuple[float, float]] = {}
        for pf in pfs:
            zs_pf = (pts[pf.monomer_indices] - origin) @ axis_unit
            pf_z_bounds[pf.pf_id] = (float(zs_pf.min()), float(zs_pf.max()))

        full_z_los = [pf_z_bounds[pf.pf_id][0] for pf in pfs if len(pf.monomer_indices) >= expected_len - 1]
        full_z_his = [pf_z_bounds[pf.pf_id][1] for pf in pfs if len(pf.monomer_indices) >= expected_len - 1]
        z_min_ref = float(np.median(full_z_los)) if full_z_los else float(np.min([b[0] for b in pf_z_bounds.values()]))
        z_max_ref = float(np.median(full_z_his)) if full_z_his else float(np.max([b[1] for b in pf_z_bounds.values()]))

        pf_by_slot = {pf.slot_idx: pf for pf in pfs}
        seam_slots = (seam_ifc.slot_i, seam_ifc.slot_j) if seam_ifc is not None else None

        for pf in pfs:
            n_int_vac = sum(v.missing_monomers for v in pf.internal_vacancies)
            end_missing = expected_len - len(pf.monomer_indices) - n_int_vac
            if expected_len >= 4 and end_missing >= 2:
                z_lo, z_hi = pf_z_bounds[pf.pf_id]
                # Estimate expected [z_lo_exp, z_hi_exp] using immediate full-length B-lattice neighbor(s)
                exp_los: list[float] = []
                exp_his: list[float] = []
                prev_slot = (pf.slot_idx - 1) % est_n
                next_slot = (pf.slot_idx + 1) % est_n
                if prev_slot in pf_by_slot and len(pf_by_slot[prev_slot].monomer_indices) >= expected_len - 1:
                    if seam_slots != (prev_slot, pf.slot_idx):
                        nb_lo, nb_hi = pf_z_bounds[pf_by_slot[prev_slot].pf_id]
                        exp_los.append(nb_lo + stagger_sign * stagger_med)
                        exp_his.append(nb_hi + stagger_sign * stagger_med)
                if next_slot in pf_by_slot and len(pf_by_slot[next_slot].monomer_indices) >= expected_len - 1:
                    if seam_slots != (pf.slot_idx, next_slot):
                        nb_lo, nb_hi = pf_z_bounds[pf_by_slot[next_slot].pf_id]
                        exp_los.append(nb_lo - stagger_sign * stagger_med)
                        exp_his.append(nb_hi - stagger_sign * stagger_med)
                z_lo_exp = float(np.mean(exp_los)) if exp_los else z_min_ref
                z_hi_exp = float(np.mean(exp_his)) if exp_his else z_max_ref

                gap_minus = max(0.0, z_lo - z_lo_exp)
                gap_plus = max(0.0, z_hi_exp - z_hi)
                gap_thresh = 1.2 * obs_mon_rise
                if gap_minus >= gap_thresh and gap_plus >= gap_thresh:
                    miss_end: Literal["plus", "minus", "both"] = "both"
                    miss_z_range = [round(z_lo_exp, 3), round(z_hi_exp, 3)]
                elif gap_plus >= gap_minus:
                    miss_end = "plus"
                    miss_z_range = [round(z_hi, 3), round(max(z_hi, z_hi_exp), 3)]
                else:
                    miss_end = "minus"
                    miss_z_range = [round(min(z_lo, z_lo_exp), 3), round(z_lo, 3)]

                truncated_pfs.append(
                    TruncatedProtofilament(
                        pf_id=pf.pf_id,
                        slot_idx=pf.slot_idx,
                        n_monomers=len(pf.monomer_indices),
                        expected_monomers=expected_len,
                        missing_monomers=int(end_missing),
                        missing_end=miss_end,
                        present_z_range_nm=[round(z_lo, 3), round(z_hi, 3)],
                        missing_z_range_nm=miss_z_range,
                    )
                )

    # 9. Source chain/segid mapping per canonical PF
    pf_source_mapping: dict[str, str] = {}
    if monomer_labels is not None and len(monomer_labels) == n_mon:
        for pf in pfs:
            lbls = [str(monomer_labels[m]).strip() for m in pf.monomer_indices if str(monomer_labels[m]).strip()]
            if not lbls:
                pf_source_mapping[f"PF{pf.pf_id:02d}"] = ""
            elif len(lbls) == 1:
                pf_source_mapping[f"PF{pf.pf_id:02d}"] = lbls[0]
            elif lbls[0] != lbls[-1]:
                pf_source_mapping[f"PF{pf.pf_id:02d}"] = f"{lbls[0]}..{lbls[-1]}"
            else:
                pf_source_mapping[f"PF{pf.pf_id:02d}"] = f"{lbls[0]} (x{len(lbls)})"

    occupied_slots = set(slot_indices)
    missing_slots = [s for s in range(est_n) if s not in occupied_slots]
    missing_pf_ids = [s + 1 for s in missing_slots]
    has_open_boundary = any(ifc.kind == "open_boundary" for ifc in interfaces)
    end_morph: Literal["blunt", "tapered"] = (
        "tapered" if (pf_lengths and (max(pf_lengths) - min(pf_lengths) >= 2)) else "blunt"
    )

    is_severe_trunc = any(
        (t.missing_monomers >= 4 or t.n_monomers <= 0.5 * t.expected_monomers) for t in truncated_pfs
    )
    is_complete_13 = (
        n_pf == 13
        and est_n == 13
        and not missing_slots
        and not all_vacancies
        and not has_open_boundary
        and not orphan_singletons
        and not truncated_pfs
    )
    branch_mode: Literal["complete_13pf", "incomplete_or_defective"] = (
        "complete_13pf" if is_complete_13 else "incomplete_or_defective"
    )
    if cov_deg < 210.0:
        topo_class = f"sheet({cov_deg:.0f}deg)"
    elif has_open_boundary or missing_slots:
        if truncated_pfs:
            topo_class = f"open_cylinder({n_pf}/{est_n}, {len(truncated_pfs)} truncated)"
        else:
            topo_class = f"open_cylinder({n_pf}/{est_n})"
    elif truncated_pfs:
        if is_severe_trunc:
            topo_class = f"partially_open_cylinder({n_pf}, {len(truncated_pfs)} truncated)"
        else:
            topo_class = f"closed_cylinder_tapered({n_pf})"
    else:
        topo_class = f"closed_cylinder({n_pf})"

    report = Stage0IntegrityReport(
        branch_mode=branch_mode,
        topology_class=topo_class,
        n_monomers_total=n_mon,
        n_intact_dimers=int(n_intact_dimers),
        n_orphan_monomers=int(n_orphan_mon),
        n_detached_initial_singletons=len(orphan_singletons),
        n_protofilaments=n_pf,
        estimated_lattice_pf_count=est_n,
        missing_pf_slots=missing_slots,
        missing_pf_ids=missing_pf_ids,
        internal_vacancies=[v.to_dict() for v in all_vacancies],
        truncated_protofilaments=[t.to_dict() for t in truncated_pfs],
        pf_source_mapping=pf_source_mapping,
        ring_direction=ring_direction,
        end_morphology=end_morph,
        seam_interface_id=seam_interface_id,
        azimuthal_coverage_deg=round(cov_deg, 2),
        radius_prior_applied=radius_prior_applied,
        ref_radius_nm=round(ref_r_mean, 4),
        ref_radius_std_nm=round(ref_r_std, 4),
        ref_monomer_rise_nm=round(obs_mon_rise, 4),
        ref_z_stagger_nm=round(stagger_med, 4),
        polarity_source=polarity_source,
        warnings=warnings_list,
    )

    return MicrotubuleTopology(
        axis_origin_nm=origin,
        axis_unit=axis_unit,
        basis_e1=e1,
        basis_e2=e2,
        ref_radius_nm=r_fit,
        protofilaments=pfs,
        interfaces=interfaces,
        longitudinal_pairs=long_pairs,
        orphan_monomer_indices=orphan_singletons,
        monomer_to_pf=monomer_to_pf,
        monomer_to_slot=monomer_to_slot,
        monomer_to_axial=monomer_to_axial,
        stagger_sign=stagger_sign,
        integrity_report=report,
        ref_centroids_nm=pts.copy(),
        ref_slot_azimuth_rad=ref_slot_azimuth_rad,
        ref_seam_azimuth_rad=ref_seam_azimuth_rad,
        ring_direction=ring_direction,
    )
