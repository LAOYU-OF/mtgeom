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


class Retention:
    """Keep PF identities fixed, allowing all current cross-PF bead pairs."""
    def __init__(self, struct, topo, groups=None, *, baseline=None):
        self.first = {} if baseline is None else {k: (v[0], v[1].copy()) for k, v in baseline.items()}
        self.groups = {}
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
        """Compute immutable baseline `(S_e0, local0)` per native interface from a reference frame."""
        if not self.groups:
            return {}
        trees = self._build_trees(xyz, box)
        first = {}
        for ifc in topo.interfaces:
            if ifc.kind == "open_boundary":
                continue
            a, b = ifc.pf_i, ifc.pf_j
            first[(a, b)] = self._interface_contacts(trees, a, b)
        return first

    def add(self, fr, xyz, box=None):
        if not self.groups:
            fr.warnings.append("ILR unavailable: requires Martini core bead assignments.")
            return
        trees = self._build_trees(xyz, box)
        total = initial = 0.
        for im in fr.interface_metrics:
            if im["kind"] == "open_boundary":
                continue
            a, b = im["pf_i"], im["pf_j"]
            s, local = self._interface_contacts(trees, a, b)
            s0, base = self.first.setdefault((a, b), (s, local))
            im.update(S_e_nm_inv3=s, ILR_pct=loss_percent(s, s0))
            for p in im["pairs"]:
                i, j = p["monomer_i"], p["monomer_j"]
                p["local_ILR_pct"] = loss_percent(local[i] + local[j], base[i] + base[j])
            total += s
            initial += s0
        fr.summary_card.update(T_nm_inv3=total, ILR_pct=loss_percent(total, initial))

