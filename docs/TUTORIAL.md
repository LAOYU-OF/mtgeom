# `mtgeom` v6.1 Complete User Tutorial

This tutorial walks through every core workflow in `mtgeom`: single static structures, `--ref` endpoint comparisons, MD trajectories (`DCD`/`XTC`), incomplete microtubules, multi-run comparisons, output table schemas, figure interpretation, and troubleshooting.

---

## Table of Contents
1. [Installation & Verification](#1-installation--verification)
2. [Scenario 1: Single Static Microtubule (`PDB` / `mmCIF` / `GRO`)](#2-scenario-1-single-static-microtubule)
3. [Scenario 2: Comparing Two Structures (`--ref`)](#3-scenario-2-comparing-two-structures---ref)
4. [Scenario 3: Analyzing an MD Trajectory (`PDB + DCD` or `GRO + XTC`)](#4-scenario-3-analyzing-an-md-trajectory)
5. [Scenario 4: Incomplete Microtubules (Missing PFs, Vacancies, Partial Arcs)](#5-scenario-4-incomplete-microtubules)
6. [Scenario 5: Multi-Run Comparison (`Figure C1`)](#6-scenario-5-multi-run-comparison-figure-c1)
7. [Output Directory & Three-Layer Data Schema](#7-output-directory--three-layer-data-schema)
8. [Reading the 6 Publication Figures (`S1–C1`)](#8-reading-the-6-publication-figures-s1c1)
9. [Complete CLI Reference](#9-complete-cli-reference)
10. [Troubleshooting & FAQ](#10-troubleshooting--faq)

---

## 1. Installation & Verification

```bash
git clone https://github.com/LAOYU-OF/mtgeom.git
cd mtgeom
pip install -e .
pytest -v tests/test_v61_acceptance.py
```
You should see `7 passed`. To run a self-contained demo with synthetic data:
```bash
python examples/run_synthetic_demo.py
```

---

## 2. Scenario 1: Single Static Microtubule

When you only have one structure (`PDB`, `mmCIF`, or `GRO`) and no external reference:

```bash
mtgeom analyze microtubule.cif \
    --selection core \
    --slice-mode local_ptf \
    --out results_static \
    --plots \
    --chimerax
```

### What happens internally
- **Automatic resolution detection**: detects `CA` (all-atom, `AA`) or `BB` (Martini coarse-grained, `CG`).
- **Atom selection (`--selection`)**:
  - `full` (default in CLI): keeps all backbone atoms (never silently drops residues).
  - `core`: uses structured tubulin core residues ($\alpha$ 1–430, $\beta$ 1–426), excluding flexible C-terminal tails (CTTs).
  - `auto_trim_ctt`: MAD-based outlier trimming of overhanging C-terminal tails (locked across trajectory frames).
- **Pure geometry baseline (`self_structure_only`)**: because no `--ref` was provided, `mtgeom` reports intrinsic geometry ($R$, $e_{\text{Memet}}$, $\eta$, $\theta_{\text{rad}}$, $\theta_{\text{tan}}$, $\theta_{\text{tip}}$, $d_\perp$, curvature decoupling, `Seam`) and honestly marks `Q_lat_mean = null` and `delta_d_perp = 0.0` rather than fabricating an artificial ideal-lattice baseline.
- **Generated plots**: `S1` (End-on Ring & Flaring Map) and `S2` (Axial PF Bending & Interface Heatmaps).

---

## 3. Scenario 2: Comparing Two Structures (`--ref`)

If you want to quantify deformation, lateral gap opening $\Delta d_\perp$, native contact retention $Q$, and rigid-body $\mathrm{RMSD}_{\text{ref}}$ of a deformed/final PDB relative to an initial/reference PDB:

```bash
mtgeom analyze final_frame.pdb \
    --ref initial_frame.pdb \
    --selection core \
    --slice-mode local_ptf \
    --out results_vs_ref \
    --plots \
    --chimerax
```

### Notes
- `mtgeom` extracts the Stage 0 topology, reference radius $R_0$, reference lateral spacings, and native contact bank $\mathcal{C}_0$ directly from `initial_frame.pdb`.
- Default native contact cutoffs are resolution-specific: **`0.80 nm` for `AA_CA`** and **`1.10 nm` for `CG_BB`** (customizable via Python API `default_contact_profile(..., native_contact_cutoff=...)` or directly in the ChimeraX GUI spinboxes).
- You can pass custom provenance metadata (`baseline_metadata_overrides`) in Python API; unspecified fields remain `"unknown"` and are never fabricated.

---

## 4. Scenario 3: Analyzing an MD Trajectory

### Explicit Length Units for `DCD` (Important!)
`PDB` and `mmCIF` default to `Å`, and `GRO`/`XTC` default to `nm`. Because `DCD` files from different MD packages and converters do not guarantee a single physical length unit, **`mtgeom` refuses to guess DCD units silently**. Always pass `--traj-length-unit A` (standard NAMD/CHARMM/MDAnalysis/GROMACS-converted Å DCDs) or `--traj-length-unit nm`:

```bash
mtgeom analyze continuous_view.pdb \
    --traj continuous_view.dcd \
    --traj-length-unit A \
    --timeline continuous_timeline.tsv \
    --ref-window 0:5 \
    --stride 10 \
    --selection core \
    --slice-mode local_ptf \
    --out results_md \
    --plots \
    --chimerax
```

### Key Trajectory Options
- Use `--timeline continuous_timeline.tsv` for physical frame times. Supply one finite, increasing timestamp per source frame, including skipped frames. TSV and CSV support `time_ns` and `time_ps`. Without a timeline, `--dt-ns` sets a constant interval (default `0.1 ns`).
- `--ref-window START:END`: equilibrium reference time window in `ns` (e.g., `0:5`). Used to:
  1. Calibrate the system's equilibrium native contact distribution ($\mu_{Q,\text{ref}}, \sigma_{Q,\text{ref}}$) for standardized $Z_Q(t)$;
  2. Check stationarity/drift (warns automatically if cracking already occurred inside the reference window);
  3. Estimate integrated autocorrelation time $\tau_{\text{corr}}$ and block-averaging block size for statistically valid BH-FDR/BY event detection.
- The default `--axis-mode anchored` follows the best-fit rigid motion of the matched monomer centroids. Tilt and spacing are measured in the carried reference axes while overlays stay in the current structure's coordinates.
- `--min-persistence-ns 1.0`: minimum physical duration for a persistent separation event; effective gate is $\max(\text{min\_persistence\_ns}, 3\tau_{\text{corr}})$.

---

## 5. Scenario 4: Incomplete Microtubules

`mtgeom` handles incomplete structures automatically in **Stage 0**:
- **Missing entire protofilament(s)**: detected as missing azimuthal slots; the gap across the missing PF is labeled `open_boundary` (not `native_interface`), so its chord width $W_{\text{open}}(t)$ is tracked separately without triggering false lateral crack alerts.
- **Internal monomer vacancies** (e.g., a missing monomer inside PF7): upper and lower fragments occupying the same azimuthal slot (`< 9.7°`) with an integer-multiple axial gap (`±0.5 nm`) are automatically bridged into a single protofilament with recorded `internal_vacancies`. Local bending and longitudinal bond calculations automatically skip over vacancies.
- **Small partial arcs (`< 180°` azimuthal coverage, e.g., 4–5 PFs)**: Stage 0 activates a soft radius prior (`[8.0, 15.0] nm`) to prevent unconstrained circle fits from diverging, flags `radius_prior_applied = true`, and reports `N/A` for opposite-PF curvature decoupling (since no opposite protofilaments exist).
- **Tapered ends**: automatically classified as `end_morphology = "tapered"` when PF lengths differ.

---

## 6. Scenario 5: Multi-Run Comparison (`Figure C1`)

To compare multiple simulation conditions side-by-side (e.g., stable control vs. seam crack vs. B-lattice crack vs. truncated MT):

```python
from mtgeom.pipeline import analyze_trajectory
from mtgeom.plotting import plot_c1_multi_run_comparison

runs = []
for label, pdb, dcd, ref_win in [
    ("Control", "ctrl/top.pdb", "ctrl/traj.dcd", (0.0, 2.0)),
    ("Crack_PF7_8", "crack/top.pdb", "crack/traj.dcd", (0.0, 0.03)),
    ("Truncated", "trunc/top.pdb", "trunc/traj.dcd", (0.0, 15.0)),
]:
    res = analyze_trajectory(
        pdb, dcd,
        traj_length_unit="A",
        ref_window=ref_win,
        stride=10,
        selection_mode="core",
        out_dir=f"out/{label}",
        make_plots=True,
    )
    runs.append((label, res))

# Generates out/fig_C1_comparison.png and .pdf
plot_c1_multi_run_comparison(runs, "out/fig_C1_comparison")
```

---

## 7. Output Directory & Three-Layer Data Schema

Every run creates a clean three-layer hierarchy in `--out`:

### Layer 1 — Executive Summary & Events
- `summary.json`: full provenance (`unit_provenance`, `user_baseline` with 11 metadata fields, `contact_calibration` with cutoff/$\beta_Q$/$\lambda_Q$/$\mu_Q$/$\sigma_Q$, `ref_window_diagnostics`, `testing_family_provenance`) plus `summary_card_initial`, `summary_card_final`, and `summary_card_peak`.
- `integrity_report.json`: Stage 0 audit (`branch_mode`, `topology_class`, `n_monomers_total`, `n_intact_dimers`, `n_protofilaments`, `missing_pf_slots`, `internal_vacancies`, `seam_interface_id`, `end_morphology`, `warnings`).
- `events.csv`: statistically significant persistent separation events (`event_id`, `family`, `entity_id`, `lattice_kind`, `t_onset_ns`, `t_onset_ci_low_ns`, `t_onset_ci_high_ns`, `duration_ns`, `peak_delta_nm`, `min_Q`, `p_value`, `q_bh`, `q_by`, `rebound_detected`, `propagated_to_neighbor`, `testing_family_size`).

### Layer 2 — Whole-MT Time Series
- `timeseries.csv`: one row per analyzed frame containing `radius_mean_nm`, `e_memet_max`, `eta_max`, `kappa_shaft_mag_nm_inv`, `bend_radius_nm`, `kappa_sym_nm_inv`, `rmsd_ref_nm`, `theta_tip_max_deg`, `Q_lat_mean`, `Z_Q_lat_mean`, `F_lat_sep`, `Q_long_inter_mean`, `F_long_intact`, `N_detached`, `N_detached_monomer`, `N_detached_dimer`, `N_detached_oligomer`, `N_detached_components`, `N_lattice_attached_abnormal`, `N_longitudinally_separated`, `N_laterally_disconnected`.

### Layer 3 — Local Detail Tables
- `per_pf.csv`: per-frame, per-protofilament tilt angles (`theta_rad_deg`, `theta_tan_deg`, `delta_theta_tan_deg`), tip flaring (`theta_tip_deg`), de-zig-zagged dimer bending (`beta_dimer_rad_mean_deg`, `beta_dimer_rad_max_deg`), curvature, and line RMSE.
- `per_interface.csv` records the current axial position (`axial_position_nm`), lateral distances, contact metrics, state, and calibration provenance for every measured monomer pair.
- `per_slice.csv`: per-frame, per-slice cross-sectional ellipse fits with `slice_coordinate_mode` (`local_ptf` or `global_z`), slice center, local tangent vector $\mathbf{T}(s)$, `a_nm`, `b_nm`, `e_memet`, `eta`.
- `graph_components.csv`: detached fragment lifecycle history (component ID, onset/reattachment frames, size, monomer indices, classification as `monomer`/`dimer`/`oligomer`).

### Optional Visual Outputs
- `figures/`: `PNG` (`300 DPI`) + editable vector `PDF` for `S1`, `S2`, `T1`, `T2`, `T3`.
- `chimerax/` contains four `.bild` files and `visualize.cxc` with 3D PF labels. A trajectory export also includes `overlay_frame.dcd`, which supplies the last analyzed coordinates to the scene.

---

## 8. Reading the 6 Publication Figures (`S1–C1`)

All figures follow strict visual conventions: white background, no top/right spines, colorblind-safe palettes (`RdBu_r` for signed angles, `YlOrRd` for gap/deformation, `magma` for $Q$), gray hatching for missing PFs/vacancies, and **`★ Seam` always fixed at 12 o'clock (ring map) or Row 1 (heatmaps)** for instant cross-run comparison.

- **`S1` (Ring & Flaring Map)**: Top-down plus-end view showing PF1–PF13 positions, outward/inward tilt vectors, warning/separated interface links, fitted local PTF ellipse vs. user reference circle, optional golden bend arrow, and summary card.
- **`S2` (Axial Dual Heatmaps)**: Left panel = `PF × Axial Rank` de-zig-zagged dimer bending angle; Right panel = `Interface × Axial Rank` lateral distance / $\Delta d_\perp$ (separated cells framed in bold black).
- **`T1` (4-Panel Global Dynamics)**: Raw translucent per-frame trace + bold moving average across 4 shared-time panels: (1) $\bar{Q}_{\text{lat}}$ & $F_{\text{lat,sep}}$; (2) $\mathrm{RMSD}_{\text{ref}}$ & decoupled curvature; (3) PTF flattening $e_{\text{Memet}}$ (with `0.15` & `0.222` Brazier reference lines) & $\eta$; (4) Tip flaring $\theta_{\text{tip}}$ (with `12°` & `20°` reference lines).
- **`T2` (Interface × Time Kymograph)**: Left = max $\Delta d_\perp(t)$, Right = min $Q_{\text{lat}}(t)$, plus a peak-gap sidebar bar chart — immediately pinpoints *which* interface cracked and *when*.
- **`T3` (PF × Time Flaring Kymograph)**: Time-aligned with `T2` so you can see whether lateral cracking preceded or followed protofilament flaring.
- **`C1` (Multi-Run Comparison)**: Overlaid global $Q_{\text{lat}}(t)$ and $\mathrm{RMSD}_{\text{ref}}(t)$ traces + final-window bar charts (`Sep. Pairs %`, `RMSD_ref`, `e_max`, `θ_tip max`).

T2 and T3 use the physical timestamps supplied by the trajectory timeline. T2 reports the maximum distance change and minimum contact retention independently for each interface, so the extrema may refer to different axial pairs. S2 places each measurement along a shared axial coordinate and preserves missing sections. C1 uses the last 20% of the common physical time span by default. The Python API accepts `time_window_ns=(start, end)` to choose another common window. Bars show time-weighted means and within-run standard deviations. Unavailable values appear as `N/A`.

---

## 9. Complete CLI Reference

```text
mtgeom analyze TOPOLOGY --out DIR [options]

Positional:
  TOPOLOGY                    Input PDB, mmCIF, or GRO structure/topology file

Reference & Trajectory:
  --ref PATH                  External user reference structure (PDB/mmCIF/GRO)
  --traj PATH                 MD trajectory file (DCD, XTC)
  --length-unit {A,nm,auto}   Structure/trajectory coordinate unit (default: auto)
  --traj-length-unit {A,nm,auto}
                              Trajectory coordinate unit (REQUIRED for DCD: A or nm)
  --timeline PATH             Frame timestamp TSV/CSV file
  --dt-ns DT_NS               Frame interval in ns without a timeline
  --ref-frame INT             0-based reference frame index (default: 0)
  --ref-window START:END      Equilibrium reference window in ns (e.g., 0:5)
  --start INT                 Start frame index (default: 0)
  --stop INT                  Stop frame index, exclusive (default: all)
  --stride INT                Analyze every N-th trajectory frame (default: 1)

Geometry & Statistics:
  --selection {full,core,auto_trim_ctt}
                              Backbone atom selection policy (default: full)
  --core-alpha START-END      Alpha-tubulin core range (default: 1-430)
  --core-beta START-END       Beta-tubulin core range (default: 1-426)
  --slice-mode {local_ptf,global_z}
                              Cross-section coordinate frame (default: local_ptf)
  --axis-mode {anchored,per_frame}
                              Trajectory cylinder axis mode (default: anchored)
  --min-persistence-ns FLOAT  Minimum event persistence in ns (default: 1.0)
  --fdr-alpha FLOAT           BH-FDR significance threshold (default: 0.05)

Output:
  --out DIR                   Output directory (required)
  --plots                     Generate publication PNG + vector figures
  --chimerax                  Export ChimeraX geometry and PF labels (BILD + CXC)
  --lang {en,zh}              Figure label language (default: en)
  --vector {pdf,svg}          Vector figure format (default: pdf)
```

---

## 10. Troubleshooting & FAQ

**Q1: `UnitAmbiguityError: DCD file '...' does not carry verified length unit metadata`**
- **Fix**: Pass `--traj-length-unit A` (most common for NAMD, CHARMM, VMD, MDAnalysis, and GROMACS-to-DCD conversions) or `--traj-length-unit nm` if your exporter wrote nanometers.

**Q2: `Reference window shows non-stationary drift`**
- **Meaning**: One or more interfaces already began cracking or relaxing significantly inside your chosen `--ref-window`.
- **Fix**: Choose an earlier pre-crack window (e.g., `--ref-window 0:0.03` for rapid strong-force pulls) or a well-equilibrated window before destabilization begins.

**Q3: Can I directly compare raw $Q_{\text{lat}}$ between an all-atom simulation and a Martini CG simulation?**
- **No — not using raw $Q$ alone.** All-atom `CA` (`0.80 nm`) and Martini `BB` (`1.10 nm`) have different spatial resolutions and equilibrium contact fluctuations. Compare raw $Q$ strictly within the same resolution, and use standardized $Z_Q(t) = (Q(t) - \mu_{Q,\text{ref}})/\sigma_{Q,\text{ref}}$ alongside physical gap distances $\Delta d_\perp$ for cross-resolution trend comparisons.

**Q4: My microtubule is broken across periodic boundary conditions (PBC).**
- Make the microtubule whole/unwrapped before running `mtgeom` (e.g., GROMACS `gmx trjconv -pbc whole -pbc nojump`). `mtgeom` explicitly records this expectation in output metadata (`pbc_note`).
