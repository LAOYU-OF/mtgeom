"""Dynamic Monomer-Interface Connectivity Graph G(t) = (V, E(t)) (v6.1 Revision 4).

Separates local interface separation from true lattice detachment:
- Nodes V: all native tubulin monomers.
- Edges E(t): typed into `lateral`, `intra-dimer`, `inter-dimer`, each with state
  `intact`, `warning`, or `separated`.
- Main Lattice continuity: anchored to reference core nodes + previous-frame main
  component identity (never blindly switches identity to an arbitrary fragment).
- Distinguishes:
  - `N_detached` (total detached monomers disconnected from main lattice)
  - `N_detached_monomer` (isolated size-1 monomers)
  - `N_detached_dimer` (isolated size-2 intact alpha-beta dimers)
  - `N_detached_oligomer` (isolated size >= 3 or non-dimer size-2 fragments)
  - `N_detached_components` (total disconnected components)
  - `N_lattice_attached_abnormal` (still connected to main lattice, >= 1 separated edge)
  - `N_longitudinally_separated` (separated longitudinal inter-dimer edges)
  - `N_laterally_disconnected` (monomers whose all native lateral edges are separated)
- Tracks fragment lifecycle (formation, growth, merge, reversible re-attachment) across frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Sequence
import numpy as np

from .geometry import FrameGeometryResult
from .topology import MicrotubuleTopology

EdgeKind = Literal["lateral", "intra-dimer", "inter-dimer"]
EdgeState = Literal["intact", "warning", "separated"]


@dataclass
class GraphEdge:
    node_u: int
    node_v: int
    kind: EdgeKind
    state: EdgeState
    interface_id: Optional[str] = None


@dataclass
class ComponentRecord:
    component_id: str
    nodes: list[int]
    size: int
    kind: Literal["main_lattice", "detached_monomer", "detached_dimer", "detached_oligomer"]
    is_persistent_detached: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameGraphResult:
    frame_idx: int
    time_ns: float
    main_lattice_nodes: list[int]
    components: list[ComponentRecord]
    N_detached: int
    N_detached_monomer: int
    N_detached_dimer: int
    N_detached_oligomer: int
    N_detached_components: int
    N_lattice_attached_abnormal: int
    N_longitudinally_separated: int
    N_laterally_disconnected: int
    lifecycle_events: list[dict] = field(default_factory=list)

    def counts_dict(self) -> dict:
        return {
            "N_detached": self.N_detached,
            "N_detached_monomer": self.N_detached_monomer,
            "N_detached_dimer": self.N_detached_dimer,
            "N_detached_oligomer": self.N_detached_oligomer,
            "N_detached_components": self.N_detached_components,
            "N_lattice_attached_abnormal": self.N_lattice_attached_abnormal,
            "N_longitudinally_separated": self.N_longitudinally_separated,
            "N_laterally_disconnected": self.N_laterally_disconnected,
        }


def _connected_components(n_nodes: int, active_edges: Sequence[GraphEdge]) -> list[set[int]]:
    adj: dict[int, list[int]] = {i: [] for i in range(n_nodes)}
    for e in active_edges:
        adj[e.node_u].append(e.node_v)
        adj[e.node_v].append(e.node_u)
    visited = set()
    comps: list[set[int]] = []
    for start in range(n_nodes):
        if start in visited:
            continue
        comp = set()
        q = deque([start])
        visited.add(start)
        while q:
            u = q.popleft()
            comp.add(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comps.append(comp)
    return comps


def build_edges_from_frame(frame_geom: FrameGeometryResult) -> list[GraphEdge]:
    """Extract typed monomer-interface graph edges for one frame."""
    edges: list[GraphEdge] = []
    for ifc in frame_geom.interface_metrics:
        if ifc["kind"] != "native_interface":
            continue
        for p in ifc["pairs"]:
            st = p["state"]
            if st not in ("intact", "warning", "separated"):
                continue
            edges.append(
                GraphEdge(
                    node_u=int(p["monomer_i"]),
                    node_v=int(p["monomer_j"]),
                    kind="lateral",
                    state=st,  # type: ignore[arg-type]
                    interface_id=ifc["interface_id"],
                )
            )
    for lp in frame_geom.longitudinal_metrics:
        lkind = lp["kind"]
        ekind: EdgeKind = "intra-dimer" if lkind == "intra-dimer" else "inter-dimer"
        st = lp["state"]
        edges.append(
            GraphEdge(
                node_u=int(lp["monomer_minus"]),
                node_v=int(lp["monomer_plus"]),
                kind=ekind,
                state=st,  # type: ignore[arg-type]
                interface_id=f"PF{int(lp['pf_id']):02d}",
            )
        )
    return edges


class DynamicConnectivityAnalyzer:
    """Tracks G(t) = (V, E(t)) across frames with anchored main-lattice identity & lifecycle."""

    def __init__(
        self,
        n_monomers: int,
        subunit_types: Sequence[str],
        *,
        core_anchor_nodes: Optional[set[int]] = None,
        min_persistence_frames: int = 1,
    ) -> None:
        self.n_monomers = int(n_monomers)
        self.subunit_types = list(subunit_types)
        self.core_anchor_nodes = set(core_anchor_nodes) if core_anchor_nodes else set(range(self.n_monomers))
        self.min_persistence_frames = max(1, int(min_persistence_frames))
        self._prev_main: Optional[set[int]] = None
        self._prev_detached_sets: dict[str, set[int]] = {}
        self._next_frag_num = 1
        self._detached_streak: dict[int, int] = {i: 0 for i in range(self.n_monomers)}

    def _select_main_lattice(self, comps: list[set[int]]) -> set[int]:
        """Select main lattice using continuity with previous main component & reference core anchor."""
        if not comps:
            return set()
        if self._prev_main is None:
            # First frame: component with greatest overlap with reference core anchor (tiebreak: size)
            return max(comps, key=lambda c: (len(c & self.core_anchor_nodes), len(c)))
        return max(
            comps,
            key=lambda c: (
                len(c & self._prev_main),
                len(c & self.core_anchor_nodes),
                len(c),
            ),
        )

    def _classify_detached_component(
        self,
        nodes: set[int],
        all_edges: Sequence[GraphEdge],
    ) -> Literal["detached_monomer", "detached_dimer", "detached_oligomer"]:
        if len(nodes) == 1:
            return "detached_monomer"
        if len(nodes) == 2:
            u, v = tuple(sorted(nodes))
            has_intra = any(
                e.kind == "intra-dimer"
                and e.state != "separated"
                and {e.node_u, e.node_v} == {u, v}
                for e in all_edges
            )
            types = {self.subunit_types[u], self.subunit_types[v]}
            if has_intra or types == {"alpha", "beta"}:
                return "detached_dimer"
            return "detached_oligomer"
        return "detached_oligomer"

    def evaluate_edges(
        self,
        frame_idx: int,
        time_ns: float,
        edges: Sequence[GraphEdge],
        *,
        apply_persistence: bool = True,
    ) -> FrameGraphResult:
        """Evaluate one frame's connectivity graph from explicit typed edges."""
        active_edges = [e for e in edges if e.state != "separated"]
        comps = _connected_components(self.n_monomers, active_edges)
        main_set = self._select_main_lattice(comps)

        # Update per-monomer detachment persistence streak
        raw_detached_nodes = set(range(self.n_monomers)) - main_set
        for m in range(self.n_monomers):
            if m in raw_detached_nodes:
                self._detached_streak[m] += 1
            else:
                self._detached_streak[m] = 0

        # Track per-node native edges to compute abnormal attachment & lateral/longitudinal separation
        node_lat_edges: dict[int, list[GraphEdge]] = {i: [] for i in range(self.n_monomers)}
        node_sep_any: set[int] = set()
        n_long_sep = 0
        for e in edges:
            if e.kind == "lateral":
                node_lat_edges[e.node_u].append(e)
                node_lat_edges[e.node_v].append(e)
            if e.state == "separated":
                node_sep_any.add(e.node_u)
                node_sep_any.add(e.node_v)
                if e.kind == "inter-dimer":
                    n_long_sep += 1

        n_lat_disconn = sum(
            1
            for m, le in node_lat_edges.items()
            if len(le) > 0 and all(e.state == "separated" for e in le)
        )
        n_attached_abn = len(main_set & node_sep_any)

        # Build component records & lifecycle events
        comp_records: list[ComponentRecord] = [
            ComponentRecord(
                component_id="MAIN",
                nodes=sorted(main_set),
                size=len(main_set),
                kind="main_lattice",
                is_persistent_detached=False,
            )
        ]

        current_detached_map: dict[str, set[int]] = {}
        lifecycle_events: list[dict] = []
        n_det_mon = 0
        n_det_dim = 0
        n_det_oli = 0
        n_det_total = 0
        n_det_comps = 0

        for comp in comps:
            if comp is main_set:
                continue
            # Persistence filter: component counts as persistently detached if all/majority reached streak
            is_pers = (
                not apply_persistence
                or min(self._detached_streak[m] for m in comp) >= self.min_persistence_frames
            )
            ckind = self._classify_detached_component(comp, edges)

            # Match against previous frame's detached components to track lifecycle
            matched_prev_ids = [
                pid for pid, pnodes in self._prev_detached_sets.items() if len(pnodes & comp) > 0
            ]
            if not matched_prev_ids:
                cid = f"FRAG_{self._next_frag_num:03d}"
                self._next_frag_num += 1
                lifecycle_events.append(
                    {
                        "frame_idx": frame_idx,
                        "time_ns": float(time_ns),
                        "event": "detached_formed",
                        "component_id": cid,
                        "kind": ckind,
                        "size": len(comp),
                        "nodes": sorted(comp),
                    }
                )
            elif len(matched_prev_ids) == 1:
                cid = matched_prev_ids[0]
                prev_nodes = self._prev_detached_sets[cid]
                if comp != prev_nodes:
                    ev = "fragment_grew" if len(comp) > len(prev_nodes) else "fragment_shrank"
                    lifecycle_events.append(
                        {
                            "frame_idx": frame_idx,
                            "time_ns": float(time_ns),
                            "event": ev,
                            "component_id": cid,
                            "kind": ckind,
                            "size": len(comp),
                            "nodes": sorted(comp),
                        }
                    )
            else:
                cid = matched_prev_ids[0]
                lifecycle_events.append(
                    {
                        "frame_idx": frame_idx,
                        "time_ns": float(time_ns),
                        "event": "fragments_merged",
                        "component_id": cid,
                        "merged_from": matched_prev_ids,
                        "kind": ckind,
                        "size": len(comp),
                        "nodes": sorted(comp),
                    }
                )

            current_detached_map[cid] = set(comp)
            comp_records.append(
                ComponentRecord(
                    component_id=cid,
                    nodes=sorted(comp),
                    size=len(comp),
                    kind=ckind,
                    is_persistent_detached=is_pers,
                )
            )
            if is_pers:
                n_det_comps += 1
                n_det_total += len(comp)
                if ckind == "detached_monomer":
                    n_det_mon += 1
                elif ckind == "detached_dimer":
                    n_det_dim += 1
                else:
                    n_det_oli += 1

        # Detect reversible re-attachment: previously detached fragments now back inside main_set
        for pid, pnodes in self._prev_detached_sets.items():
            if pnodes.issubset(main_set):
                lifecycle_events.append(
                    {
                        "frame_idx": frame_idx,
                        "time_ns": float(time_ns),
                        "event": "fragment_reattached",
                        "component_id": pid,
                        "size": len(pnodes),
                        "nodes": sorted(pnodes),
                    }
                )

        self._prev_main = set(main_set)
        self._prev_detached_sets = current_detached_map

        return FrameGraphResult(
            frame_idx=frame_idx,
            time_ns=float(time_ns),
            main_lattice_nodes=sorted(main_set),
            components=comp_records,
            N_detached=n_det_total,
            N_detached_monomer=n_det_mon,
            N_detached_dimer=n_det_dim,
            N_detached_oligomer=n_det_oli,
            N_detached_components=n_det_comps,
            N_lattice_attached_abnormal=n_attached_abn,
            N_longitudinally_separated=n_long_sep,
            N_laterally_disconnected=n_lat_disconn,
            lifecycle_events=lifecycle_events,
        )

    def evaluate_frame(
        self,
        frame_geom: FrameGeometryResult,
        *,
        apply_persistence: bool = True,
    ) -> FrameGraphResult:
        edges = build_edges_from_frame(frame_geom)
        return self.evaluate_edges(
            frame_geom.frame_idx,
            frame_geom.time_ns,
            edges,
            apply_persistence=apply_persistence,
        )


def core_anchor_from_topology(topology: MicrotubuleTopology) -> set[int]:
    """Identify reference minus-end / core lattice monomer indices for main-lattice continuity."""
    anchor: set[int] = set()
    for pf in topology.protofilaments:
        half = max(1, len(pf.monomer_indices) // 2)
        anchor.update(pf.monomer_indices[:half])
    if not anchor:
        anchor = set(range(len(topology.ref_centroids_nm)))
    return anchor
