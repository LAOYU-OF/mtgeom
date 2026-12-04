"""mtgeom: Microtubule protofilament geometry and structural instability analysis."""

from __future__ import annotations

__version__ = "0.6.3"

from .units import UnitAmbiguityError, UnitProvenance, resolve_length_unit
from .baselines import (
    BaselineMetadata,
    ContactCalibrationProfile,
    UserReferenceBaseline,
    build_user_reference_baseline,
    default_contact_profile,
)

__all__ = [
    "__version__",
    "UnitAmbiguityError",
    "UnitProvenance",
    "resolve_length_unit",
    "BaselineMetadata",
    "ContactCalibrationProfile",
    "UserReferenceBaseline",
    "build_user_reference_baseline",
    "default_contact_profile",
]
