"""User Reference Baseline & Independent AA/CG Q Calibration Profiles (v6.1).

Strictly user-reference-driven:
- NO hardcoded personal 76-chain baseline.
- NO synthetic ideal-lattice baseline.
- Reference geometry and native contacts are ALWAYS derived from either:
  1. The user's explicit external reference structure (`--ref ref.pdb`), OR
  2. The trajectory's own reference frame / equilibrium reference window (`t0` / `ref_window`), OR
  3. For standalone single-frame analysis without `--ref`, self-contained pure geometry only
     (radius reference clearly marked `self_structure_mean`, with no fabricated external baselines).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional
import numpy as np


@dataclass
class BaselineMetadata:
    """11-field provenance metadata for the user reference baseline (unknowns never fabricated)."""

    species: str = "unknown"
    tubulin_type: str = "unknown"
    nucleotide_state: str = "unknown"
    protofilament_number: int | str = "unknown"
    lattice_type: str = "unknown"
    resolution: str = "unknown"
    selection_mode: str = "unknown"
    ctt_treatment: str = "unknown"
    reference_structure: str = "unknown"
    baseline_version: str = "v6.1"
    calibration_date: str = "unknown"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ContactCalibrationProfile:
    """Resolution-specific calibration profile for native contact fraction Q (v6.1 Rev 2)."""

    resolution_type: Literal["AA", "CG"]
    contact_definition: str
    native_contact_cutoff: float = 0.80  # nm
    beta_Q: float = 50.0                 # nm^-1 (Best-Hummer-Eaton steepness)
    lambda_Q: float = 1.20               # native distance tolerance factor
    reference_Q_mean: Optional[float] = None
    reference_Q_std: Optional[float] = None
    reference_Q_long_mean: Optional[float] = None
    reference_Q_long_std: Optional[float] = None
    calibration_profile: str = "uncalibrated_initial"
    # Separation thresholds (configurable; audited on equilibrium trajectories)
    lateral_warning_delta_nm: float = 0.50
    lateral_sep_delta_nm: float = 1.00
    lateral_Q_warning: float = 0.60
    lateral_Q_sep: float = 0.10
    long_warning_delta_nm: float = 1.00
    long_sep_delta_nm: float = 1.50
    long_Q_sep: float = 0.30

    def standardize_q(
        self,
        q_val: float,
        *,
        kind: Literal["lateral", "longitudinal"] = "lateral",
    ) -> Optional[float]:
        """Compute standardized Z_Q = (Q - mu_ref) / sigma_ref when equilibrium ref stats exist."""
        if not np.isfinite(q_val):
            return None
        mu = self.reference_Q_mean if kind == "lateral" else self.reference_Q_long_mean
        sd = self.reference_Q_std if kind == "lateral" else self.reference_Q_long_std
        if mu is None or sd is None or not np.isfinite(mu) or not np.isfinite(sd) or sd <= 1e-12:
            return None
        return float((q_val - mu) / sd)

    def to_dict(self) -> dict:
        return asdict(self)


def default_contact_profile(
    resolution: Literal["AA", "CG"],
    *,
    native_contact_cutoff: Optional[float] = None,
    beta_Q: Optional[float] = None,
    lambda_Q: Optional[float] = None,
    reference_Q_mean: Optional[float] = None,
    reference_Q_std: Optional[float] = None,
) -> ContactCalibrationProfile:
    """Return independent initial contact profile for AA_CA or CG_BB."""
    if resolution == "AA":
        return ContactCalibrationProfile(
            resolution_type="AA",
            contact_definition="AA_CA",
            native_contact_cutoff=0.80 if native_contact_cutoff is None else float(native_contact_cutoff),
            beta_Q=50.0 if beta_Q is None else float(beta_Q),
            lambda_Q=1.20 if lambda_Q is None else float(lambda_Q),
            reference_Q_mean=reference_Q_mean,
            reference_Q_std=reference_Q_std,
            calibration_profile="AA_CA_initial_v6.1",
        )
    if resolution == "CG":
        return ContactCalibrationProfile(
            resolution_type="CG",
            contact_definition="CG_BB",
            native_contact_cutoff=1.10 if native_contact_cutoff is None else float(native_contact_cutoff),
            beta_Q=50.0 if beta_Q is None else float(beta_Q),
            lambda_Q=1.20 if lambda_Q is None else float(lambda_Q),
            reference_Q_mean=reference_Q_mean,
            reference_Q_std=reference_Q_std,
            calibration_profile="CG_BB_1.10nm_v6.1",
            lateral_sep_delta_nm=1.10,
        )
    raise ValueError(f"Unsupported resolution '{resolution}'. Expected 'AA' or 'CG'.")


@dataclass
class UserReferenceBaseline:
    """User-derived reference baseline extracted directly from `--ref` or trajectory reference frame."""

    reference_source: Literal["external_user_ref", "trajectory_ref_frame", "self_structure_only"]
    reference_path: str
    radius_nm: float
    radius_std_nm: float
    lateral_inplane_mean_nm: float
    lateral_inplane_std_nm: float
    lateral_3d_mean_nm: float
    monomer_rise_nm: float
    z_stagger_nm: float
    protofilament_number: int
    estimated_lattice_pf_count: int
    metadata: BaselineMetadata = field(default_factory=BaselineMetadata)

    def to_dict(self) -> dict:
        return {
            "reference_source": self.reference_source,
            "reference_path": self.reference_path,
            "radius_nm": float(self.radius_nm),
            "radius_std_nm": float(self.radius_std_nm),
            "lateral_inplane_mean_nm": float(self.lateral_inplane_mean_nm),
            "lateral_inplane_std_nm": float(self.lateral_inplane_std_nm),
            "lateral_3d_mean_nm": float(self.lateral_3d_mean_nm),
            "monomer_rise_nm": float(self.monomer_rise_nm),
            "z_stagger_nm": float(self.z_stagger_nm),
            "protofilament_number": int(self.protofilament_number),
            "estimated_lattice_pf_count": int(self.estimated_lattice_pf_count),
            "metadata": self.metadata.to_dict(),
        }


def build_user_reference_baseline(
    topology,
    structure,
    *,
    reference_source: Literal["external_user_ref", "trajectory_ref_frame", "self_structure_only"],
    metadata_overrides: Optional[dict] = None,
) -> UserReferenceBaseline:
    """Automatically extract quantitative geometry baseline from the user's reference structure."""
    rep = topology.integrity_report
    inplane_vals = [
        p.ref_inplane_dist_nm
        for ifc in topology.interfaces
        if ifc.kind == "native_interface"
        for p in ifc.pairs
    ]
    d3d_vals = [
        p.ref_3d_dist_nm
        for ifc in topology.interfaces
        if ifc.kind == "native_interface"
        for p in ifc.pairs
    ]
    lat_ip_mean = float(np.mean(inplane_vals)) if inplane_vals else float("nan")
    lat_ip_std = float(np.std(inplane_vals)) if inplane_vals else float("nan")
    lat_3d_mean = float(np.mean(d3d_vals)) if d3d_vals else float("nan")

    ctt_treat = (
        "included_full_chain"
        if structure.selection_mode == "full"
        else f"trimmed:{structure.selection_mode}"
    )
    meta = BaselineMetadata(
        protofilament_number=rep.n_protofilaments,
        lattice_type=(
            f"{rep.estimated_lattice_pf_count}pf_with_seam"
            if rep.seam_interface_id
            else f"{rep.estimated_lattice_pf_count}pf_unknown_seam"
        ),
        resolution=structure.resolution,
        selection_mode=structure.selection_mode,
        ctt_treatment=ctt_treat,
        reference_structure=structure.source_path,
        baseline_version="v6.1",
    )
    if metadata_overrides:
        for k, v in metadata_overrides.items():
            if hasattr(meta, k):
                setattr(meta, k, v)

    return UserReferenceBaseline(
        reference_source=reference_source,
        reference_path=structure.source_path,
        radius_nm=float(rep.ref_radius_nm),
        radius_std_nm=float(rep.ref_radius_std_nm),
        lateral_inplane_mean_nm=lat_ip_mean,
        lateral_inplane_std_nm=lat_ip_std,
        lateral_3d_mean_nm=lat_3d_mean,
        monomer_rise_nm=float(rep.ref_monomer_rise_nm),
        z_stagger_nm=float(rep.ref_z_stagger_nm),
        protofilament_number=int(rep.n_protofilaments),
        estimated_lattice_pf_count=int(rep.estimated_lattice_pf_count),
        metadata=meta,
    )
