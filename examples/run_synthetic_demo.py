"""Self-contained synthetic demo for `mtgeom` v6.1 (zero external data required).

Generates:
1. A synthetic 13_3 coarse-grained (BB) microtubule trajectory with a lateral crack opening on slots (6, 7).
2. Full `mtgeom` trajectory analysis (PTF cross-sections, CG_BB 1.10 nm Q, dynamic connectivity graph,
   autocorrelation-aware BH-FDR/BY event detection).
3. All 2D publication figures (S1, S2, T1, T2, T3) and 4-layer ChimeraX 3D overlay (.bild + .cxc).

Run:
    python examples/run_synthetic_demo.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from mtgeom.io_readers import load_structure
from mtgeom.pipeline import analyze_trajectory
from mtgeom.synthetic import (
    generate_synthetic_13pf_centroids,
    write_synthetic_dcd,
    write_synthetic_pdb,
)


def main() -> None:
    out_dir = Path("demo_output")
    data_dir = out_dir / "synthetic_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build initial intact synthetic 13-PF microtubule (6 monomers per PF = 78 monomers)
    c0, subtypes, _meta = generate_synthetic_13pf_centroids(
        n_pf=13, n_monomers_per_pf=6, noise_sigma_nm=0.0, seed=7
    )
    pdb_path = data_dir / "synthetic_mt.pdb"
    write_synthetic_pdb(pdb_path, c0, subtypes, atoms_per_monomer=120, atom_name="BB", length_unit="A")
    base_struct = load_structure(pdb_path, selection_mode="full")

    # 2. Build a 36-frame trajectory (frames 0..14 equilibrium; frames 15..35 lateral crack + gentle bending)
    n_frames = 36
    dt_ns = 0.5
    frames_angstrom: list[np.ndarray] = []
    for f in range(n_frames):
        crack_nm = 0.0 if f < 15 else min(2.8, (f - 14) * 0.25)
        bend_k = 0.0 if f < 15 else min(0.004, (f - 14) * 0.0002)
        cf, _, _ = generate_synthetic_13pf_centroids(
            n_pf=13,
            n_monomers_per_pf=6,
            crack_slot_pair=(6, 7),
            crack_delta_nm=crack_nm,
            bend_curvature_nm_inv=bend_k,
            noise_sigma_nm=0.02,
            seed=100 + f,
        )
        # Rigidly translate each monomer's atom cloud by (cf - c0), then convert nm -> Å
        coords_nm = base_struct.coords_nm.copy()
        for m, shift in zip(base_struct.monomers, cf - c0):
            coords_nm[m.atom_indices] += shift
        frames_angstrom.append(coords_nm * 10.0)

    dcd_path = data_dir / "synthetic_mt.dcd"
    write_synthetic_dcd(dcd_path, frames_angstrom)

    # 3. Run full mtgeom v6.1 trajectory pipeline
    res = analyze_trajectory(
        pdb_path,
        dcd_path,
        traj_length_unit="A",  # Explicit length unit required for DCD
        dt_ns_fallback=dt_ns,
        ref_window=(0.0, 6.0),
        selection_mode="full",
        slice_mode="local_ptf",
        out_dir=out_dir / "analysis",
        make_plots=True,
        export_chimerax=True,
    )
    sc = res.summary_dict["summary_card_final"]
    print("Demo analysis complete!")
    print(f"  Topology : {res.topology.integrity_report.topology_class}, Seam={res.topology.integrity_report.seam_interface_id}")
    print(
        f"  Final    : R={sc['radius_mean_nm']:.2f} nm, e_max={sc['e_memet_max']:.3f}, "
        f"Q_lat={sc['Q_lat_mean']:.3f}, F_sep={sc['F_lat_sep']*100:.1f}%"
    )
    print(f"  Events   : {len(res.lateral_events)} statistically significant lateral separation event(s)")
    print(f"  Outputs  : {(out_dir / 'analysis').resolve()}")


if __name__ == "__main__":
    main()
