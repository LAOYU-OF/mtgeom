"""Martini lateral interface contact strength and interface loss rate (ILR). Distances in nm, strength in nm^-3."""
import numpy as np
from scipy.spatial import cKDTree


def weights(r):
    return np.maximum(np.maximum(r, .46)**-3 - 1.10**-3, 0.) / 3.


def percent(value, initial):
    return 100. * value / initial if initial > 0 else np.nan


def loss_percent(value, initial):
    return 100. * (1. - value / initial) if initial > 0 else np.nan


def core_limit(m):
    return {"alpha": 436, "beta": 427}.get(m.subunit_type)


def _gap_flanking_pairs(topo, groups) -> list[tuple[int, int]]:
    """Return unique cross-gap flanking PF pairs across missing or truncated protofilaments (Scheme A).

    Strictly excludes unrelated non-adjacent opposite-wall collisions; returns [] for intact rings.
    """
    if not groups:
        return []
    interfaces = list(getattr(topo, "interfaces", None) or [])
    native_set = {
        frozenset((int(ifc.pf_i), int(ifc.pf_j)))
        for ifc in interfaces
        if ifc.kind != "open_boundary"
    }
    seen = set(native_set)
    gap_pairs: list[tuple[int, int]] = []

    for ifc in interfaces:
        if ifc.kind != "open_boundary":
            continue
        a, b = int(ifc.pf_i), int(ifc.pf_j)
        key = frozenset((a, b))
        if a != b and a in groups and b in groups and key not in seen:
            gap_pairs.append((a, b))
            seen.add(key)

    rep = getattr(topo, "integrity_report", None)
    truncs = list(getattr(rep, "truncated_protofilaments", None) or [])
    if truncs:
        pfs = list(getattr(topo, "protofilaments", None) or [])
        slot_to_pf = {
            int(pf.slot_idx): int(pf.pf_id)
            for pf in pfs
            if hasattr(pf, "slot_idx") and hasattr(pf, "pf_id")
        }
        est_n = max(
            1,
            int(getattr(rep, "estimated_lattice_pf_count", len(slot_to_pf)) or len(slot_to_pf)),
        )
        for tr in truncs:
            slot = int(tr["slot_idx"])
            pid_tr = int(tr["pf_id"])
            pf_prev = None
            for step in range(1, est_n):
                cand = slot_to_pf.get((slot - step) % est_n)
                if cand is not None and cand != pid_tr:
                    pf_prev = cand
                    break
            pf_next = None
            for step in range(1, est_n):
                cand = slot_to_pf.get((slot + step) % est_n)
                if cand is not None and cand != pid_tr:
                    pf_next = cand
                    break
            if pf_prev is None or pf_next is None or pf_prev == pf_next:
                continue
            key = frozenset((pf_prev, pf_next))
            if pf_prev in groups and pf_next in groups and key not in seen:
                gap_pairs.append((pf_prev, pf_next))
                seen.add(key)

    return gap_pairs


class Retention:
    """Keep PF identities fixed; include native seams plus cross-gap flanking pairs (Scheme A)."""
    def __init__(self, struct, topo, groups=None, *, baseline=None):
        self.first = {} if baseline is None else {k: (v[0], v[1].copy()) for k, v in baseline.items()}
        self.groups = {}
        self.gap_pairs: list[tuple[int, int]] = []
        if struct.resolution != 'CG':
            return
        if groups is None:
            groups = [m.crr_indices for m in struct.monomers]
        if any(g is None or len(g) == 0 for g in groups):
            return
        for pf in topo.protofilaments:
            parts = [groups[i] for i in pf.monomer_indices]
            self.groups[pf.pf_id] = (np.concatenate(parts),
                np.repeat(pf.monomer_indices, [len(p) for p in parts]))
        self.n = len(groups)
        self.gap_pairs = _gap_flanking_pairs(topo, self.groups)

    def _interface_contacts(self, trees, a, b):
        hits = trees[a].sparse_distance_matrix(trees[b], 1.10, output_type="ndarray")
        w = weights(hits["v"])
        # Half to each endpoint. All local contributions together recover S_e.
        local = sum(np.bincount(self.groups[k][1][hits[field]], weights=w,
                                minlength=self.n) for k, field in ((a, "i"), (b, "j"))) * .5
        return float(w.sum()), local

    def _build_trees(self, xyz, box=None):
        trees = {}
        for k, (ids, _) in self.groups.items():
            pts = xyz[ids].astype(float)
            if box is not None:
                pts = np.mod(pts, box)
                pts[pts >= box] = 0.
            trees[k] = cKDTree(pts, boxsize=box, balanced_tree=False, compact_nodes=False)
        return trees

    def compute_baseline(self, topo, xyz, box=None):
        """Compute immutable baseline `(S_e0, local0)` per native seam and gap-flanking pair."""
        if not self.groups:
            return {}
        trees = self._build_trees(xyz, box)
        first = {}
        for ifc in topo.interfaces:
            if ifc.kind == "open_boundary":
                continue
            a, b = ifc.pf_i, ifc.pf_j
            first[(a, b)] = self._interface_contacts(trees, a, b)
        for a, b in self.gap_pairs:
            first[(a, b)] = self._interface_contacts(trees, a, b)
        return first

    def add(self, fr, xyz, box=None):
        if not self.groups:
            fr.warnings.append("ILR unavailable: requires Martini core bead assignments.")
            return
        trees = self._build_trees(xyz, box)
        total_native = initial_native = 0.
        open_by_pair = {}
        for im in fr.interface_metrics:
            if im["kind"] == "open_boundary":
                open_by_pair[frozenset((int(im["pf_i"]), int(im["pf_j"])))] = im
                continue
            a, b = im["pf_i"], im["pf_j"]
            s, local = self._interface_contacts(trees, a, b)
            s0, base = self.first.setdefault((a, b), (s, local))
            im.update(S_e_nm_inv3=s, ILR_pct=loss_percent(s, s0))
            for p in im["pairs"]:
                i, j = p["monomer_i"], p["monomer_j"]
                p["local_ILR_pct"] = loss_percent(local[i] + local[j], base[i] + base[j])
            total_native += s
            initial_native += s0

        total_gap = initial_gap = 0.
        for a, b in self.gap_pairs:
            s_g, local_g = self._interface_contacts(trees, a, b)
            s0_g, _ = self.first.setdefault((a, b), (s_g, local_g))
            total_gap += s_g
            initial_gap += s0_g
            im_open = open_by_pair.get(frozenset((a, b)))
            if im_open is not None:
                im_open.update(S_e_nm_inv3=s_g, ILR_pct=loss_percent(s_g, s0_g))

        total = total_native + total_gap
        initial = initial_native + initial_gap
        fr.summary_card.update(
            T_nm_inv3=total,
            T_gap_nm_inv3=total_gap,
            ILR_pct=loss_percent(total, initial),
        )
