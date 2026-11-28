"""Synthetic 13-protofilament microtubule lattice & trajectory generators for v6.1 acceptance tests.

Supports generating controlled ground-truth structures:
- Straight circular 13_3 microtubule
- Globally banana-bent circular microtubule (true circular cross-section orthogonal to centerline)
- Globally bent + truly flattened (elliptical) microtubule
- Symmetric radial flaring microtubule
- Single-side (asymmetric) protofilament flaring microtubule
- Incomplete microtubules: missing whole PF, internal monomer vacancy, small partial arc (<180 deg)
- Lateral crack & longitudinal separation trajectories, plus PDB/GRO/DCD writers for unit consistency tests.
"""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Literal, Optional, Sequence
import numpy as np


def generate_synthetic_13pf_centroids(
    *,
    n_pf: int = 13,
    n_monomers_per_pf: int = 8,
    radius_nm: float = 11.13,
    monomer_rise_nm: float = 4.07,
    z_stagger_nm: float = 0.938,
    bend_curvature_nm_inv: float = 0.0,
    bend_plane_deg: float = 0.0,
    flattening_e: float = 0.0,
    ellipse_angle_deg: float = 0.0,
    symmetric_flare_kappa: float = 0.0,
    single_side_flare_slots: Sequence[int] = (),
    single_side_flare_kappa: float = 0.0,
    missing_slots: Sequence[int] = (),
    internal_vacancies: Sequence[tuple[int, int]] = (),  # (slot_idx, axial_idx)
    crack_slot_pair: Optional[tuple[int, int]] = None,
    crack_delta_nm: float = 0.0,
    noise_sigma_nm: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, list[Literal["alpha", "beta"]], list[tuple[int, int]]]:
    """Generate ground-truth 3D monomer centroids (nm) with exact controlled deformations.

    When `bend_curvature_nm_inv > 0`, cross-sections are placed STRICTLY orthogonal to the
    circular-arc centerline C(s) using a true parallel-transported local frame, so a
    `flattening_e = 0` bent tube has a mathematically exact circular cross-section everywhere!
    """
    rng = np.random.default_rng(seed)
    missing_set = set(missing_slots)
    vac_set = set(internal_vacancies)

    # Semi-axes for optional true cross-sectional flattening (perimeter-preserving approx)
    b_semi = radius_nm * (1.0 - flattening_e)
    a_semi = radius_nm * (1.0 + flattening_e) if flattening_e > 0 else radius_nm
    ell_rot = np.deg2rad(ellipse_angle_deg)
    bend_dir_ang = np.deg2rad(bend_plane_deg)
    bend_u = np.array([np.cos(bend_dir_ang), np.sin(bend_dir_ang), 0.0], dtype=np.float64)
    bend_v = np.array([-np.sin(bend_dir_ang), np.cos(bend_dir_ang), 0.0], dtype=np.float64)

    coords: list[np.ndarray] = []
    subtypes: list[Literal["alpha", "beta"]] = []
    meta_slot_ax: list[tuple[int, int]] = []

    z_mid = 0.5 * (n_monomers_per_pf - 1) * monomer_rise_nm

    for slot in range(n_pf):
        if slot in missing_set:
            continue
        phi = 2.0 * np.pi * slot / float(n_pf)
        # Optional lateral crack shift applied to slots >= second slot
        phi_shift = 0.0
        if crack_slot_pair is not None and slot == crack_slot_pair[1]:
            phi_shift = crack_delta_nm / radius_nm

        for ax in range(n_monomers_per_pf):
            if (slot, ax) in vac_set:
                continue
            s = ax * monomer_rise_nm + slot * z_stagger_nm - z_mid
            # Local 2D cross-section coordinates (u_loc along bend_u, v_loc along bend_v)
            phi_eff = phi + phi_shift
            # Ellipse in (x_e, y_e) rotated by ell_rot
            xe = a_semi * np.cos(phi_eff - ell_rot)
            ye = b_semi * np.sin(phi_eff - ell_rot)
            x_loc = xe * np.cos(ell_rot) - ye * np.sin(ell_rot)
            y_loc = xe * np.sin(ell_rot) + ye * np.cos(ell_rot)

            # Add radial symmetric or single-side quadratic flaring along s
            r_add = 0.0
            if symmetric_flare_kappa != 0.0:
                r_add += 0.5 * symmetric_flare_kappa * (s ** 2)
            if slot in single_side_flare_slots and single_side_flare_kappa != 0.0:
                r_add += 0.5 * single_side_flare_kappa * (s ** 2)
            if r_add != 0.0:
                r_cur = np.hypot(x_loc, y_loc) + 1e-12
                x_loc += r_add * (x_loc / r_cur)
                y_loc += r_add * (y_loc / r_cur)

            # Map (x_loc, y_loc, s) onto straight or banana-bent circular-arc centerline
            if abs(bend_curvature_nm_inv) < 1e-9:
                pt = np.array([x_loc, y_loc, s], dtype=np.float64)
            else:
                R_b = 1.0 / bend_curvature_nm_inv
                ang_s = s / R_b
                # Centerline curves toward +bend_u: C(s) = R_b*(1 - cos(ang_s))*bend_u + R_b*sin(ang_s)*z_hat
                # Local tangent T(s) = sin(ang_s)*bend_u + cos(ang_s)*z_hat
                # Local in-plane normal N_u(s) = cos(ang_s)*bend_u - sin(ang_s)*z_hat
                # Local out-of-plane normal N_v(s) = bend_v
                z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                c_s = R_b * (1.0 - np.cos(ang_s)) * bend_u + R_b * np.sin(ang_s) * z_hat
                n_u = np.cos(ang_s) * bend_u - np.sin(ang_s) * z_hat
                n_v = bend_v
                u_comp = x_loc * bend_u[0] + y_loc * bend_u[1]
                v_comp = x_loc * bend_v[0] + y_loc * bend_v[1]
                pt = c_s + u_comp * n_u + v_comp * n_v

            if noise_sigma_nm > 0.0:
                pt = pt + rng.normal(0.0, noise_sigma_nm, size=3)

            coords.append(pt)
            # Standard B-lattice with 1 Seam between slot 12 and slot 0:
            # Make slot 0..12 alternate alpha/beta; flip parity on slot 12 so slot 12-0 is alpha-beta Seam!
            # Wait: for 13_3 with z_stagger = +0.938 nm, slot 12 wraps to slot 0 with 12*0.938 = 11.26 nm ~ 3*4.07 - 0.94 nm,
            # so slot 12 ax=k pairs with slot 0 ax=k+3! Since 3 is odd, alternating alpha/beta automatically produces
            # alpha-beta at the 12-0 Seam and alpha-alpha / beta-beta at all B-lattice interfaces!
            sub_t: Literal["alpha", "beta"] = "alpha" if (ax % 2 == 0) else "beta"
            subtypes.append(sub_t)
            meta_slot_ax.append((slot, ax))

    return np.asarray(coords, dtype=np.float64), subtypes, meta_slot_ax


def write_synthetic_pdb(
    path: str | Path,
    monomer_centroids_nm: np.ndarray,
    subtypes: Sequence[Literal["alpha", "beta"]],
    *,
    atoms_per_monomer: int = 120,
    atom_name: Literal["CA", "BB"] = "CA",
    length_unit: Literal["A", "nm"] = "A",
) -> Path:
    """Write a lightweight synthetic PDB with realistic globular clouds around each monomer centroid."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    scale = 10.0 if length_unit == "A" else 1.0
    # Deterministic spherical shell offsets (radius ~2.2 nm) so adjacent monomers form genuine <=0.8 nm contacts
    rng = np.random.default_rng(12345)
    raw_offs = rng.normal(0.0, 1.0, size=(atoms_per_monomer, 3))
    raw_offs /= np.linalg.norm(raw_offs, axis=1, keepdims=True)
    radii = rng.uniform(1.0, 2.55, size=(atoms_per_monomer, 1))
    cloud = raw_offs * radii
    cloud -= cloud.mean(axis=0)

    alpha_head = ["MET", "ARG", "GLU", "CYS", "ILE", "SER", "ILE", "HIS", "VAL", "GLY"]
    beta_head = ["MET", "ARG", "GLU", "ILE", "VAL", "HIS", "ILE", "GLN", "ALA", "GLY"]

    lines: list[str] = []
    serial = 1
    for m_idx, (c_nm, st) in enumerate(zip(monomer_centroids_nm, subtypes)):
        segid = f"{'A' if st == 'alpha' else 'B'}{m_idx + 1:03d}"
        head = alpha_head if st == "alpha" else beta_head
        pts = (c_nm + cloud) * scale
        for r_idx, xyz in enumerate(pts):
            resn = head[r_idx] if r_idx < len(head) else "ALA"
            lines.append(
                f"ATOM  {serial:5d}  {atom_name:<3s} {resn:>3s} A{r_idx + 1:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00      {segid:<4s} C\n"
            )
            serial += 1
        lines.append("TER\n")
    lines.append("END\n")
    p.write_text("".join(lines), encoding="utf-8")
    return p


def write_synthetic_gro(
    path: str | Path,
    monomer_centroids_nm: np.ndarray,
    subtypes: Sequence[Literal["alpha", "beta"]],
    *,
    atoms_per_monomer: int = 120,
    atom_name: Literal["CA", "BB"] = "CA",
) -> Path:
    """Write identical synthetic cloud as GROMACS .gro (native nm)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)
    raw_offs = rng.normal(0.0, 1.0, size=(atoms_per_monomer, 3))
    raw_offs /= np.linalg.norm(raw_offs, axis=1, keepdims=True)
    cloud = raw_offs * rng.uniform(1.0, 2.55, size=(atoms_per_monomer, 1))
    cloud -= cloud.mean(axis=0)

    alpha_head = ["MET", "ARG", "GLU", "CYS", "ILE", "SER", "ILE", "HIS", "VAL", "GLY"]
    beta_head = ["MET", "ARG", "GLU", "ILE", "VAL", "HIS", "ILE", "GLN", "ALA", "GLY"]

    n_total = len(monomer_centroids_nm) * atoms_per_monomer
    lines = ["mtgeom synthetic gro\n", f"{n_total:5d}\n"]
    serial = 1
    for c_nm, st in zip(monomer_centroids_nm, subtypes):
        head = alpha_head if st == "alpha" else beta_head
        pts = c_nm + cloud
        for r_idx, xyz in enumerate(pts):
            resn = head[r_idx] if r_idx < len(head) else "ALA"
            lines.append(
                f"{r_idx + 1:5d}{resn:<5s}{atom_name:>5s}{serial % 100000:5d}"
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}\n"
            )
            serial += 1
    lines.append("  40.00000  40.00000  40.00000\n")
    p.write_text("".join(lines), encoding="utf-8")
    return p


def write_synthetic_dcd(
    path: str | Path,
    frames_coords: Sequence[np.ndarray],
) -> Path:
    """Write standard CHARMM binary DCD (without unit cell) in whatever coordinates are passed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n_frames = len(frames_coords)
    n_atoms = len(frames_coords[0])
    icntrl = [0] * 20
    icntrl[0] = n_frames
    icntrl[1] = 0
    icntrl[2] = 1
    icntrl[3] = n_frames
    hdr = b"CORD" + struct.pack("<20i", *icntrl)
    title = struct.pack("<i", 1) + b"mtgeom synthetic DCD".ljust(80, b" ")
    with p.open("wb") as fh:
        fh.write(struct.pack("<i", len(hdr)) + hdr + struct.pack("<i", len(hdr)))
        fh.write(struct.pack("<i", len(title)) + title + struct.pack("<i", len(title)))
        fh.write(struct.pack("<3i", 4, n_atoms, 4))
        rec_bytes = n_atoms * 4
        for coords in frames_coords:
            arr = np.asarray(coords, dtype="<f4")
            for ax in range(3):
                fh.write(struct.pack("<i", rec_bytes))
                fh.write(arr[:, ax].tobytes())
                fh.write(struct.pack("<i", rec_bytes))
    return p
