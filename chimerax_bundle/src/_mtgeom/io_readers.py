"""Zero-heavy-dependency structure & trajectory readers for PDB, mmCIF, GRO, DCD (+ optional XTC).

All returned coordinates are converted into internal nanometers (nm) strictly via
`mtgeom.units.resolve_length_unit`, carrying full `UnitProvenance`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
import gzip
from pathlib import Path
import struct
from typing import Iterator, Literal, Optional, Sequence
import numpy as np

from .units import UnitProvenance, detect_file_format, resolve_length_unit


# Standard 3-letter to 1-letter amino acid map for sequence-based alpha/beta tubulin detection
_AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T",
    "TRP": "W", "TYR": "Y", "VAL": "V",
}

# Highly conserved eukaryotic tubulin N-terminal / core sequence fingerprints
_ALPHA_MOTIFS = ("MRECIS", "RECISI", "VGINYQ", "YAPVIS", "GGGTGSG", "FSETGA")
_BETA_MOTIFS = ("MREIVH", "REIVHI", "REIVHL", "VSDTVV", "LHFFMP", "GNNWAK")


@dataclass
class MonomerRecord:
    """Represents one tubulin monomer extracted from a topology file."""

    monomer_idx: int
    label: str
    chain_id: str
    segid: str
    subunit_type: Literal["alpha", "beta", "unknown"]
    subunit_id_source: str
    atom_indices: np.ndarray  # indices into the full topology atom array (backbone atoms CA or BB)
    resids: np.ndarray        # residue sequence numbers for each backbone atom
    resnames: list[str]
    all_backbone_count: int
    selected_mask: np.ndarray  # boolean mask over atom_indices after core/CTT selection
    crr_indices: Optional[np.ndarray] = None


@dataclass
class StructureTopology:
    """Loaded topology + initial frame coordinates in internal nm."""

    n_atoms: int
    resolution: Literal["AA", "CG"]
    backbone_atom_name: Literal["CA", "BB"]
    coords_nm: np.ndarray  # shape (n_atoms, 3), float64, nm
    monomers: list[MonomerRecord]
    unit_provenance: UnitProvenance
    source_path: str
    box_nm: Optional[np.ndarray] = None  # optional orthorhombic box [Lx, Ly, Lz] in nm
    selection_mode: str = "full"
    selection_details: dict = field(default_factory=dict)


def reference_for_target(target: StructureTopology, reference: StructureTopology) -> StructureTopology:
    """Map reference backbone coordinates to target indices using stable monomer and residue IDs."""
    if reference.resolution != target.resolution or reference.backbone_atom_name != target.backbone_atom_name:
        raise ValueError("Reference and target must have the same backbone resolution.")
    if len(reference.monomers) != len(target.monomers):
        raise ValueError(
            f"Reference monomer count ({len(reference.monomers)}) does not match target ({len(target.monomers)})."
        )

    def residues(monomer):
        return list(zip(monomer.resids.tolist(), monomer.resnames))

    def identity(monomer, structure):
        label = monomer.chain_id if structure.unit_provenance.input_format == "gro" else monomer.segid or monomer.chain_id
        return label, tuple(sorted(residues(monomer)))

    source = Path(target.source_path)
    shared_file = source.is_file() and source.resolve() == Path(reference.source_path).resolve()
    target_keys = [identity(m, target) for m in target.monomers]
    ref_keys = [identity(m, reference) for m in reference.monomers]
    if shared_file and ref_keys == target_keys:
        ordered_ref = reference.monomers
    else:
        if len(set(target_keys)) != len(target_keys) or len(set(ref_keys)) != len(ref_keys):
            raise ValueError("Ambiguous reference monomer IDs. Assign unique chain/segment IDs to both structures.")
        by_id = dict(zip(ref_keys, reference.monomers))
        if set(target_keys) != set(by_id):
            raise ValueError("Reference and target monomer IDs or backbone residues do not match.")
        ordered_ref = [by_id[key] for key in target_keys]

    coords = np.zeros_like(target.coords_nm)
    monomers = []
    for target_m, ref_m in zip(target.monomers, ordered_ref):
        target_rows, ref_rows = residues(target_m), residues(ref_m)
        if shared_file and target_rows == ref_rows:
            order = np.arange(len(target_rows))
        else:
            by_residue = {residue: i for i, residue in enumerate(ref_rows)}
            if len(by_residue) != len(ref_rows) or len(set(target_rows)) != len(target_rows):
                raise ValueError(f"Ambiguous backbone residue IDs in reference monomer {ref_m.label}.")
            order = np.asarray([by_residue[row] for row in target_rows], dtype=np.int64)
        coords[target_m.atom_indices] = reference.coords_nm[ref_m.atom_indices[order]]
        monomers.append(replace(ref_m, monomer_idx=target_m.monomer_idx, atom_indices=target_m.atom_indices,
                                resids=target_m.resids, resnames=target_m.resnames,
                                selected_mask=ref_m.selected_mask[order]))
    return replace(reference, n_atoms=target.n_atoms, coords_nm=coords, monomers=monomers)


def _open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def infer_subunit_type(
    resnames: Sequence[str],
    segid: str,
    chain_id: str,
    n_res: int,
) -> tuple[Literal["alpha", "beta", "unknown"], str]:
    """Identify alpha vs beta tubulin using conserved sequence motifs first, then naming heuristics."""
    seq = "".join(_AA3_TO_1.get(r.upper(), "X") for r in resnames)
    a_hits = sum(1 for m in _ALPHA_MOTIFS[:4] if m in seq)
    b_hits = sum(1 for m in _BETA_MOTIFS[:4] if m in seq)
    if a_hits > b_hits and a_hits >= 1:
        return "alpha", "sequence_motif"
    if b_hits > a_hits and b_hits >= 1:
        return "beta", "sequence_motif"

    # Secondary sequence signature (residue 1-12 similarity)
    head = seq[:15]
    if "ECIS" in head or "VGQAG" in head:
        return "alpha", "sequence_nterm"
    if "EIVH" in head or "EIVC" in head or "QAGQC" in head:
        return "beta", "sequence_nterm"

    # Fallback: explicit segid / chain naming conventions (e.g. A001 / B001 or PF01_A)
    tag = (segid or "").strip().upper()
    if tag.startswith("A") and len(tag) >= 2 and tag[1:].isdigit():
        return "alpha", "segid_prefix"
    if tag.startswith("B") and len(tag) >= 2 and tag[1:].isdigit():
        return "beta", "segid_prefix"

    return "unknown", "unresolved"


def _parse_pdb_atoms(path: Path) -> tuple[list[dict], Optional[np.ndarray]]:
    """Parse ATOM records from PDB, keeping chain breaks via TER / segid / chain / resid reset."""
    atoms: list[dict] = []
    box_raw: Optional[np.ndarray] = None
    group_id = 0
    prev_key: Optional[tuple[str, str]] = None
    prev_resid: Optional[int] = None
    saw_ter = False

    with _open_text(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec == "CRYST1":
                try:
                    lx = float(line[6:15])
                    ly = float(line[15:24])
                    lz = float(line[24:33])
                    box_raw = np.array([lx, ly, lz], dtype=np.float64)
                except ValueError:
                    pass
                continue
            if rec.startswith("TER"):
                saw_ter = True
                continue
            if rec == "ENDMDL":
                break
            if rec != "ATOM  ":
                continue

            atom_name = line[12:16].strip()
            altloc = line[16:17].strip()
            if altloc not in ("", "A", "1"):
                continue
            resname = line[17:20].strip()
            chain_id = line[21:22].strip()
            try:
                resid = int(line[22:26].strip())
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            segid = line[72:76].strip() if len(line) > 72 else ""

            cur_key = (chain_id, segid)
            if atoms:
                if saw_ter or cur_key != prev_key or (prev_resid is not None and resid < prev_resid - 50):
                    group_id += 1
            saw_ter = False
            prev_key = cur_key
            prev_resid = resid

            atoms.append(
                {
                    "atom_idx": len(atoms),
                    "atom_name": atom_name,
                    "resname": resname,
                    "chain_id": chain_id,
                    "segid": segid,
                    "resid": resid,
                    "group_id": group_id,
                    "xyz": (x, y, z),
                }
            )
    return atoms, box_raw


def _tokenize_cif_line(line: str) -> list[str]:
    """Minimal mmCIF tokenizer handling single/double quoted strings."""
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        if line[i] in ("'", '"'):
            quote = line[i]
            i += 1
            start = i
            while i < n and not (line[i] == quote and (i + 1 == n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _parse_mmcif_atoms(path: Path) -> tuple[list[dict], Optional[np.ndarray]]:
    """Pure-Python mmCIF _atom_site parser."""
    atoms: list[dict] = []
    cols: list[str] = []
    in_atom_loop = False
    reading_headers = False
    col_idx: dict[str, int] = {}
    group_map: dict[tuple[str, str], int] = {}
    first_model: Optional[str] = None

    with _open_text(path) as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line == "loop_":
                cols = []
                in_atom_loop = False
                reading_headers = True
                continue
            if reading_headers and line.startswith("_"):
                cols.append(line.split()[0])
                if line.startswith("_atom_site."):
                    in_atom_loop = True
                continue
            if reading_headers:
                reading_headers = False
                if in_atom_loop:
                    col_idx = {name: idx for idx, name in enumerate(cols)}
            if not in_atom_loop:
                continue
            if line.startswith("_") or line.startswith("data_") or line == "#":
                in_atom_loop = False
                continue

            toks = _tokenize_cif_line(line)
            if len(toks) < len(cols):
                continue

            group_pdb = toks[col_idx["_atom_site.group_PDB"]] if "_atom_site.group_PDB" in col_idx else "ATOM"
            if group_pdb != "ATOM":
                continue
            if "_atom_site.pdbx_PDB_model_num" in col_idx:
                mnum = toks[col_idx["_atom_site.pdbx_PDB_model_num"]]
                if first_model is None:
                    first_model = mnum
                elif mnum != first_model:
                    break
            if "_atom_site.label_alt_id" in col_idx:
                alt = toks[col_idx["_atom_site.label_alt_id"]]
                if alt not in (".", "?", "A", "1"):
                    continue

            atom_name = toks[col_idx.get("_atom_site.label_atom_id", col_idx["_atom_site.auth_atom_id"])]
            resname = toks[col_idx.get("_atom_site.label_comp_id", col_idx["_atom_site.auth_comp_id"])]
            asym_col = "_atom_site.auth_asym_id" if "_atom_site.auth_asym_id" in col_idx else "_atom_site.label_asym_id"
            chain_id = toks[col_idx[asym_col]]
            label_asym = toks[col_idx["_atom_site.label_asym_id"]] if "_atom_site.label_asym_id" in col_idx else chain_id
            seq_col = "_atom_site.auth_seq_id" if "_atom_site.auth_seq_id" in col_idx else "_atom_site.label_seq_id"
            try:
                resid = int(toks[col_idx[seq_col]])
                x = float(toks[col_idx["_atom_site.Cartn_x"]])
                y = float(toks[col_idx["_atom_site.Cartn_y"]])
                z = float(toks[col_idx["_atom_site.Cartn_z"]])
            except (ValueError, KeyError):
                continue

            key = (chain_id, label_asym)
            if key not in group_map:
                group_map[key] = len(group_map)
            atoms.append(
                {
                    "atom_idx": len(atoms),
                    "atom_name": atom_name,
                    "resname": resname,
                    "chain_id": chain_id,
                    "segid": label_asym,
                    "resid": resid,
                    "group_id": group_map[key],
                    "xyz": (x, y, z),
                }
            )
    return atoms, None


def _parse_gro_atoms(path: Path) -> tuple[list[dict], Optional[np.ndarray]]:
    """Pure-Python GROMACS .gro parser (coordinates native nm)."""
    atoms: list[dict] = []
    box_nm: Optional[np.ndarray] = None
    group_id = 0
    prev_resid: Optional[int] = None

    with _open_text(path) as fh:
        _title = fh.readline()
        n_expected = int(fh.readline().strip())
        for _ in range(n_expected):
            line = fh.readline()
            if not line:
                break
            resid = int(line[0:5].strip())
            resname = line[5:10].strip()
            atom_name = line[10:15].strip()
            x = float(line[20:28])
            y = float(line[28:36])
            z = float(line[36:44])
            if prev_resid is not None and resid < prev_resid - 50:
                group_id += 1
            prev_resid = resid
            atoms.append(
                {
                    "atom_idx": len(atoms),
                    "atom_name": atom_name,
                    "resname": resname,
                    "chain_id": "",
                    "segid": f"M{group_id + 1:03d}",
                    "resid": resid,
                    "group_id": group_id,
                    "xyz": (x, y, z),
                }
            )
        box_line = fh.readline().strip()
        if box_line:
            parts = [float(v) for v in box_line.split()[:3]]
            if len(parts) == 3:
                box_nm = np.array(parts, dtype=np.float64)
    return atoms, box_nm


def _apply_core_selection(
    coords_nm: np.ndarray,
    atom_indices: np.ndarray,
    resids: np.ndarray,
    subunit_type: Literal["alpha", "beta", "unknown"],
    *,
    selection_mode: Literal["full", "core", "auto_trim_ctt"],
    core_alpha_range: tuple[int, int] = (1, 430),
    core_beta_range: tuple[int, int] = (1, 426),
    core_unknown_range: Optional[tuple[int, int]] = None,
    mad_k: float = 2.5,
) -> tuple[np.ndarray, dict]:
    """Build boolean mask over a monomer's backbone atoms according to selection policy."""
    n = len(atom_indices)
    if selection_mode == "full":
        return np.ones(n, dtype=bool), {"policy": "full_chain"}

    if selection_mode == "core":
        if subunit_type == "alpha":
            lo, hi = core_alpha_range
        elif subunit_type == "beta":
            lo, hi = core_beta_range
        elif core_unknown_range is not None:
            lo, hi = core_unknown_range
        else:
            return np.ones(n, dtype=bool), {"policy": "core_fallback_full_unknown_subunit"}
        mask = (resids >= lo) & (resids <= hi)
        if mask.sum() < 50:
            # Guard against non-standard residue numbering
            return np.ones(n, dtype=bool), {
                "policy": "core_fallback_full_nonstandard_resids",
                "requested_range": [lo, hi],
            }
        return mask, {"policy": "core_range", "range": [int(lo), int(hi)]}

    if selection_mode == "auto_trim_ctt":
        pts = coords_nm[atom_indices]
        center = pts.mean(axis=0)
        d = np.linalg.norm(pts - center, axis=1)
        med = float(np.median(d))
        mad = float(np.median(np.abs(d - med)))
        thresh = med + mad_k * (mad if mad > 1e-6 else float(np.std(d)))
        # Trim contiguous overhanging C-terminal tail residues only
        mask = np.ones(n, dtype=bool)
        idx = n - 1
        while idx >= max(50, n - 45) and d[idx] > thresh:
            mask[idx] = False
            idx -= 1
        return mask, {
            "policy": "auto_trim_ctt_mad",
            "trimmed_count": int(n - mask.sum()),
            "threshold_nm": round(thresh, 4),
        }

    raise ValueError(f"Unknown selection_mode '{selection_mode}'.")


def load_structure(
    path: str | Path,
    *,
    length_unit: str = "auto",
    metadata_unit: Optional[str] = None,
    selection_mode: Literal["full", "core", "auto_trim_ctt"] = "full",
    core_alpha_range: tuple[int, int] = (1, 430),
    core_beta_range: tuple[int, int] = (1, 426),
    core_unknown_range: Optional[tuple[int, int]] = None,
    min_monomer_residues: int = 100,
) -> StructureTopology:
    """Load PDB / mmCIF / GRO structure, detect AA (CA) or Martini CG (BB), and group monomers."""
    p = Path(path)
    fmt = detect_file_format(p)
    unit_prov = resolve_length_unit(fmt, length_unit=length_unit, metadata_unit=metadata_unit)

    if fmt == "pdb":
        atoms, box_raw = _parse_pdb_atoms(p)
    elif fmt == "mmcif":
        atoms, box_raw = _parse_mmcif_atoms(p)
    elif fmt == "gro":
        atoms, box_raw = _parse_gro_atoms(p)
    else:
        raise ValueError(f"Unsupported structure format '{fmt}' for file {p}.")

    if not atoms:
        raise ValueError(f"No ATOM records found in {p}.")

    coords_raw = np.array([a["xyz"] for a in atoms], dtype=np.float64)
    coords_nm = unit_prov.to_nm(coords_raw)
    box_nm = unit_prov.to_nm(box_raw) if box_raw is not None else None

    # Auto-detect AA (CA) vs Martini CG (BB)
    n_ca = sum(1 for a in atoms if a["atom_name"] == "CA")
    n_bb = sum(1 for a in atoms if a["atom_name"] == "BB")
    if n_bb > 0 and n_bb >= n_ca:
        resolution: Literal["AA", "CG"] = "CG"
        bb_name: Literal["CA", "BB"] = "BB"
    elif n_ca > 0:
        resolution = "AA"
        bb_name = "CA"
    else:
        raise ValueError(f"Neither 'CA' (all-atom) nor 'BB' (Martini CG) backbone atoms found in {p}.")

    # Group backbone atoms by monomer group_id
    by_group: dict[int, list[dict]] = {}
    core_groups = {}
    for a in atoms:
        if resolution == "CG" and (a["atom_name"] == "BB" or a["atom_name"].startswith("SC")):
            core_groups.setdefault(a["group_id"], []).append(a)
        if a["atom_name"] == bb_name:
            by_group.setdefault(a["group_id"], []).append(a)

    monomers: list[MonomerRecord] = []
    sel_summary: dict[str, int] = {}
    for gid in sorted(by_group):
        grp = by_group[gid]
        if len(grp) < min_monomer_residues:
            continue
        atom_indices = np.array([a["atom_idx"] for a in grp], dtype=np.int64)
        resids = np.array([a["resid"] for a in grp], dtype=np.int64)
        resnames = [a["resname"] for a in grp]
        chain_id = grp[0]["chain_id"]
        segid = grp[0]["segid"]
        label = segid or chain_id or f"M{len(monomers) + 1:03d}"
        sub_type, sub_src = infer_subunit_type(resnames, segid, chain_id, len(grp))
        mask, info = _apply_core_selection(
            coords_nm,
            atom_indices,
            resids,
            sub_type,
            selection_mode=selection_mode,
            core_alpha_range=core_alpha_range,
            core_beta_range=core_beta_range,
            core_unknown_range=core_unknown_range,
        )
        pol = info["policy"]
        sel_summary[pol] = sel_summary.get(pol, 0) + 1
        monomers.append(
            MonomerRecord(
                monomer_idx=len(monomers),
                label=label,
                chain_id=chain_id,
                segid=segid,
                subunit_type=sub_type,
                subunit_id_source=sub_src,
                atom_indices=atom_indices,
                resids=resids,
                resnames=resnames,
                all_backbone_count=len(grp),
                selected_mask=mask,
                crr_indices=np.asarray([a["atom_idx"] for a in core_groups.get(gid, [])
                    if 1 <= a["resid"] <= {"alpha":436,"beta":427}.get(sub_type,0)], dtype=int),
            )
        )

    if not monomers:
        raise ValueError(
            f"No tubulin monomers with >= {min_monomer_residues} '{bb_name}' atoms found in {p}."
        )

    return StructureTopology(
        n_atoms=len(atoms),
        resolution=resolution,
        backbone_atom_name=bb_name,
        coords_nm=coords_nm,
        monomers=monomers,
        unit_provenance=unit_prov,
        source_path=str(p),
        box_nm=box_nm,
        selection_mode=selection_mode,
        selection_details={
            "policy_counts": sel_summary,
            "core_alpha_range": list(core_alpha_range) if selection_mode == "core" else None,
            "core_beta_range": list(core_beta_range) if selection_mode == "core" else None,
        },
    )


class DCDTrajectoryReader:
    """Pure-Python random-access CHARMM/NAMD DCD trajectory reader with explicit unit enforcement."""

    def __init__(
        self,
        path: str | Path,
        *,
        length_unit: str = "auto",
        metadata_unit: Optional[str] = None,
        metadata_source: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        self.unit_provenance = resolve_length_unit(
            "dcd",
            length_unit=length_unit,
            metadata_unit=metadata_unit,
            metadata_source=metadata_source,
        )
        with self.path.open("rb") as fh:
            n1 = struct.unpack("<i", fh.read(4))[0]
            hdr = fh.read(n1)
            n2 = struct.unpack("<i", fh.read(4))[0]
            if n1 != n2 or hdr[:4] != b"CORD":
                raise ValueError(f"Unsupported or corrupted DCD header in {self.path}.")
            icntrl = struct.unpack("<20i", hdr[4:84])
            self.n_frames_header = int(icntrl[0])
            self.istart = int(icntrl[1])
            self.nsavc = int(icntrl[2]) or 1
            self.has_unit_cell = bool(icntrl[10])
            self.delta_raw = float(struct.unpack("<f", hdr[40:44])[0])

            t1 = struct.unpack("<i", fh.read(4))[0]
            fh.seek(t1, 1)
            t2 = struct.unpack("<i", fh.read(4))[0]
            if t1 != t2:
                raise ValueError(f"Corrupted DCD title block in {self.path}.")

            a1, natoms, a2 = struct.unpack("<3i", fh.read(12))
            if a1 != 4 or a2 != 4:
                raise ValueError(f"Corrupted DCD atom count block in {self.path}.")
            self.n_atoms = int(natoms)
            self.data_offset = fh.tell()

            # Compute exact byte stride per frame
            cell_bytes = (4 + 48 + 4) if self.has_unit_cell else 0
            coord_bytes = 3 * (4 + self.n_atoms * 4 + 4)
            self.frame_bytes = cell_bytes + coord_bytes

            fh.seek(0, 2)
            file_size = fh.tell()
            self.n_frames = (file_size - self.data_offset) // self.frame_bytes
            if self.n_frames <= 0:
                raise ValueError(f"DCD file {self.path} contains 0 readable frames.")

    def read_frame_nm(self, frame_idx: int) -> np.ndarray:
        """Read a single frame by 0-based index and return (n_atoms, 3) float64 in nm."""
        if frame_idx < 0:
            frame_idx += self.n_frames
        if not (0 <= frame_idx < self.n_frames):
            raise IndexError(f"Frame index {frame_idx} out of range [0, {self.n_frames}).")
        with self.path.open("rb") as fh:
            return self._read_frame(fh, frame_idx)

    def _read_frame(self, fh, frame_idx: int) -> np.ndarray:
        if not 0 <= frame_idx < self.n_frames:
            raise IndexError(f"Frame index {frame_idx} out of range [0, {self.n_frames}).")
        fh.seek(self.data_offset + frame_idx * self.frame_bytes)
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        if self.has_unit_cell:
            marker = struct.pack("<i", 48)
            start, raw_cell, end = fh.read(4), fh.read(48), fh.read(4)
            if start != marker or len(raw_cell) != 48 or end != marker:
                raise ValueError(f"Frame {frame_idx} has an invalid DCD unit-cell record.")
            cell = np.frombuffer(raw_cell, dtype="<f8")
            lengths, angles = cell[[0, 2, 5]], cell[[1, 3, 4]]
            self.box_nm = None
            if np.all(lengths > 0) and (np.allclose(angles, 0) or np.allclose(angles, 90)):
                self.box_nm = self.unit_provenance.to_nm(lengths)
        size = self.n_atoms * 4
        marker = struct.pack("<i", size)
        for axis in range(3):
            if fh.read(4) != marker:
                raise ValueError(f"Frame {frame_idx} axis {axis} byte count mismatch (expected {size}).")
            data = fh.read(size)
            if len(data) != size or fh.read(4) != marker:
                raise ValueError(f"Frame {frame_idx} axis {axis} incomplete or invalid DCD record.")
            out[:, axis] = np.frombuffer(data, dtype="<f4")
        return self.unit_provenance.to_nm(out)

    def iter_frames_nm(
        self,
        *,
        start: int = 0,
        stop: Optional[int] = None,
        stride: int = 1,
        frame_indices: Optional[Sequence[int]] = None,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Stream frames sequentially in nm."""
        if frame_indices is not None:
            indices = [i if i >= 0 else self.n_frames + i for i in frame_indices]
        else:
            end = self.n_frames if stop is None else min(stop, self.n_frames)
            indices = list(range(start, end, max(1, stride)))
        with self.path.open("rb") as fh:
            for fi in indices:
                yield fi, self._read_frame(fh, fi)


def load_timeline_ns(path: str | Path, n_frames: Optional[int] = None) -> np.ndarray:
    """Load a complete, ordered per-frame timeline in ns from a TSV/CSV."""
    p = Path(path)
    delim = "\t" if p.suffix.lower() == ".tsv" else ","
    times_ns: list[float] = []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames:
            raise ValueError(f"Timeline {p} has no header.")
        reader.fieldnames = fields = [f.strip() for f in reader.fieldnames]
        col = None
        scale = 1.0
        for candidate, sc in (
            ("total_time_ns", 1.0),
            ("time_ns", 1.0),
            ("time_ps", 1e-3),
            ("total_time_ps", 1e-3),
        ):
            if candidate in fields:
                col = candidate
                scale = sc
                break
        if col is None:
            raise ValueError(f"Timeline {p} needs a time_ns or time_ps column.")
        frame_col = next((key for key in ("frame", "frame_idx") if key in fields), None)
        start_frame = None
        for i, row in enumerate(reader):
            try:
                times_ns.append(float(row[col]) * scale)
                frame = int(row[frame_col]) if frame_col else None
            except (TypeError, ValueError):
                raise ValueError(f"Invalid timestamp or frame index in {p}, line {reader.line_num}.") from None
            if frame is not None:
                if start_frame is None:
                    start_frame = frame
                if start_frame not in (0, 1) or frame != start_frame + i:
                    raise ValueError(f"Timeline {p} must list consecutive frames starting at 0 or 1.")
    times = np.asarray(times_ns, dtype=np.float64)
    if n_frames is not None and len(times) != n_frames:
        raise ValueError(f"Timeline {p} has {len(times)} rows for {n_frames} trajectory frames.")
    if len(times) == 0 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Timeline {p} must contain finite, strictly increasing timestamps.")
    return times


def write_dcd(path: str | Path, frames_coords: Sequence[np.ndarray]) -> Path:
    """Write CHARMM DCD coordinates without a unit cell."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n_frames, n_atoms = len(frames_coords), len(frames_coords[0])
    hdr = b"CORD" + struct.pack("<20i", n_frames, 0, 1, n_frames, *([0] * 16))
    title = struct.pack("<i", 1) + b"mtgeom coordinates".ljust(80, b" ")
    marker = struct.pack("<i", n_atoms * 4)
    with p.open("wb") as fh:
        fh.write(struct.pack("<i", len(hdr)) + hdr + struct.pack("<i", len(hdr)))
        fh.write(struct.pack("<i", len(title)) + title + struct.pack("<i", len(title)))
        fh.write(struct.pack("<3i", 4, n_atoms, 4))
        for coords in frames_coords:
            for values in np.asarray(coords, dtype="<f4").T:
                fh.write(marker)
                fh.write(values.tobytes())
                fh.write(marker)
    return p


def open_trajectory(
    top_path: str | Path,
    traj_path: str | Path,
    *,
    length_unit: str = "auto",
    metadata_unit: Optional[str] = None,
    metadata_source: Optional[str] = None,
):
    """Open DCD (pure Python) or XTC/TRR (via optional MDAnalysis/mdtraj) trajectory."""
    fmt = detect_file_format(traj_path)
    if fmt == "dcd":
        return DCDTrajectoryReader(
            traj_path,
            length_unit=length_unit,
            metadata_unit=metadata_unit,
            metadata_source=metadata_source,
        )
    if fmt in ("xtc", "trr"):
        unit_prov = resolve_length_unit(fmt, length_unit=length_unit, metadata_unit=metadata_unit)
        try:
            import MDAnalysis as mda  # type: ignore
        except ImportError:
            try:
                import mdtraj as md  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    f"Reading '{fmt.upper()}' trajectories requires optional package 'MDAnalysis' or 'mdtraj'. "
                    "Install with `pip install mtgeom[xtc]` or convert to DCD."
                ) from exc
            return _MDTrajAdapter(top_path, traj_path, unit_prov, md)
        return _MDAnalysisAdapter(top_path, traj_path, unit_prov, mda)
    raise ValueError(f"Unsupported trajectory format '{fmt}' for {traj_path}.")


class _MDAnalysisAdapter:
    def __init__(self, top_path, traj_path, unit_prov: UnitProvenance, mda) -> None:
        self.u = mda.Universe(str(top_path), str(traj_path))
        self.unit_provenance = unit_prov
        self.n_frames = len(self.u.trajectory)
        self.n_atoms = len(self.u.atoms)

    def read_frame_nm(self, frame_idx: int) -> np.ndarray:
        self.u.trajectory[frame_idx]
        # MDAnalysis exposes coordinates in Angstroms internally regardless of XTC
        return self.u.atoms.positions.astype(np.float64) * 0.1

    def iter_frames_nm(self, *, start=0, stop=None, stride=1, frame_indices=None):
        if frame_indices is not None:
            indices = [i if i >= 0 else self.n_frames + i for i in frame_indices]
        else:
            end = self.n_frames if stop is None else min(stop, self.n_frames)
            indices = list(range(start, end, max(1, stride)))
        for fi in indices:
            self.u.trajectory[fi]
            dims = self.u.dimensions
            self.box_nm = dims[:3] * .1 if dims is not None and np.allclose(dims[3:],90) else None
            yield fi, self.u.atoms.positions.astype(np.float64) * 0.1


class _MDTrajAdapter:
    def __init__(self, top_path, traj_path, unit_prov: UnitProvenance, md) -> None:
        self.traj = md.load(str(traj_path), top=str(top_path))
        self.unit_provenance = unit_prov
        self.n_frames = self.traj.n_frames
        self.n_atoms = self.traj.n_atoms

    def read_frame_nm(self, frame_idx: int) -> np.ndarray:
        return self.traj.xyz[frame_idx].astype(np.float64)

    def iter_frames_nm(self, *, start=0, stop=None, stride=1, frame_indices=None):
        if frame_indices is not None:
            indices = [i if i >= 0 else self.n_frames + i for i in frame_indices]
        else:
            end = self.n_frames if stop is None else min(stop, self.n_frames)
            indices = list(range(start, end, max(1, stride)))
        for fi in indices:
            lengths = self.traj.unitcell_lengths
            self.box_nm = lengths[fi] if lengths is not None and np.allclose(self.traj.unitcell_angles[fi],90) else None
            yield fi, self.traj.xyz[fi].astype(np.float64)
