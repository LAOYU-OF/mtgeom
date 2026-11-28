"""Explicit length-unit management and provenance tracking (v6.1 Revision 3).

Internal calculation units are strictly fixed:
- length: nm
- angle: deg
- curvature: nm^-1

Crucial safety rule:
DCD files have NO guaranteed unit convention across MD engines/exporters.
When `length_unit="auto"`, DCD files MUST NOT be silently divided by 10 unless
explicit, trusted source metadata declares the unit; otherwise `UnitAmbiguityError`
is raised so the caller explicitly provides `--length-unit A` or `--length-unit nm`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

LengthUnitChoice = Literal["A", "nm", "auto"]
ConcreteLengthUnit = Literal["A", "nm"]


class UnitAmbiguityError(ValueError):
    """Raised when input coordinate length unit cannot be safely determined."""


@dataclass(frozen=True)
class UnitProvenance:
    """Complete audit record of input-to-internal length unit conversion."""

    input_format: str
    source_length_unit: ConcreteLengthUnit
    internal_length_unit: Literal["nm"] = "nm"
    unit_scale_factor: float = 1.0
    unit_source: str = "format_standard"
    auto_detected: bool = False

    def to_nm(self, coords):
        """Convert coordinate array from source units to internal nm."""
        return coords * self.unit_scale_factor

    def to_dict(self) -> dict:
        return asdict(self)


_FORMAT_DEFAULT_UNITS: dict[str, Optional[ConcreteLengthUnit]] = {
    "pdb": "A",
    "ent": "A",
    "cif": "A",
    "mmcif": "A",
    "gro": "nm",
    "xtc": "nm",
    "trr": "nm",
    "dcd": None,  # Explicitly no silent default for DCD!
}


def detect_file_format(path: str | Path) -> str:
    """Infer normalized lowercase format identifier from file suffix."""
    p = Path(path)
    suffix = p.suffix.lower().lstrip(".")
    if suffix == "gz" and len(p.suffixes) >= 2:
        suffix = p.suffixes[-2].lower().lstrip(".")
    if suffix in ("pdb1", "ent"):
        return "pdb"
    if suffix in ("mmcif", "cif"):
        return "mmcif"
    return suffix or "unknown"


def _normalize_unit_token(token: Optional[str]) -> Optional[str]:
    if token is None:
        return None
    cleaned = token.strip().lower()
    if cleaned in ("a", "angstrom", "angstroms", "å"):
        return "A"
    if cleaned in ("nm", "nanometer", "nanometers"):
        return "nm"
    if cleaned == "auto":
        return "auto"
    raise ValueError(
        f"Unsupported length_unit '{token}'. Expected one of: 'A', 'nm', 'auto'."
    )


def resolve_length_unit(
    file_format: str,
    length_unit: str = "auto",
    *,
    metadata_unit: Optional[str] = None,
    metadata_source: Optional[str] = None,
) -> UnitProvenance:
    """Resolve input length unit with full provenance and strict DCD guard.

    Parameters
    ----------
    file_format:
        Normalized file extension (e.g. 'pdb', 'mmcif', 'gro', 'xtc', 'dcd').
    length_unit:
        User-provided CLI/API option: 'A', 'nm', or 'auto'.
    metadata_unit:
        Optional unit declared by reliable sidecar/exporter metadata (e.g., 'A' or 'nm').
    metadata_source:
        Optional human-readable description of where `metadata_unit` came from.
    """
    fmt = file_format.strip().lower()
    if fmt == "cif":
        fmt = "mmcif"

    requested = _normalize_unit_token(length_unit) or "auto"
    meta_norm = _normalize_unit_token(metadata_unit) if metadata_unit else None
    if meta_norm == "auto":
        meta_norm = None

    if requested in ("A", "nm"):
        scale = 0.1 if requested == "A" else 1.0
        return UnitProvenance(
            input_format=fmt,
            source_length_unit=requested,  # type: ignore[arg-type]
            internal_length_unit="nm",
            unit_scale_factor=scale,
            unit_source="user_explicit",
            auto_detected=False,
        )

    # requested == "auto"
    if meta_norm in ("A", "nm"):
        scale = 0.1 if meta_norm == "A" else 1.0
        return UnitProvenance(
            input_format=fmt,
            source_length_unit=meta_norm,  # type: ignore[arg-type]
            internal_length_unit="nm",
            unit_scale_factor=scale,
            unit_source=metadata_source or "verified_metadata",
            auto_detected=True,
        )

    default_unit = _FORMAT_DEFAULT_UNITS.get(fmt)
    if default_unit is None:
        if fmt == "dcd":
            raise UnitAmbiguityError(
                "DCD length unit is ambiguous and will NOT be silently assumed as Angstrom. "
                "Please pass length_unit='A' or length_unit='nm' explicitly (CLI: --length-unit A|nm), "
                "or provide verified source metadata."
            )
        raise UnitAmbiguityError(
            f"Cannot automatically determine length unit for format '{fmt}'. "
            "Please pass length_unit='A' or length_unit='nm' explicitly."
        )

    scale = 0.1 if default_unit == "A" else 1.0
    return UnitProvenance(
        input_format=fmt,
        source_length_unit=default_unit,
        internal_length_unit="nm",
        unit_scale_factor=scale,
        unit_source=f"format_standard:{fmt}",
        auto_detected=True,
    )
