# `mtgeom` v0.6.3 Complete User Tutorial

This tutorial walks through every core workflow in `mtgeom`: single static structures, `--ref` endpoint comparisons, MD trajectories (`DCD`/`XTC`), incomplete microtubules & de novo cross-gap closure, output table schemas, figure interpretation, and troubleshooting.

---

## Table of Contents
1. [Installation & Verification](#1-installation--verification)
2. [Scenario 1: Single Static Microtubule (`PDB` / `mmCIF` / `GRO`)](#2-scenario-1-single-static-microtubule)
3. [Scenario 2: Comparing Two Structures (`--ref`)](#3-scenario-2-comparing-two-structures---ref)
4. [Scenario 3: Analyzing an MD Trajectory (`PDB + DCD` or `GRO + XTC`)](#4-scenario-3-analyzing-an-md-trajectory)
5. [Scenario 4: Incomplete Microtubules (Missing PFs, Truncated PFs, Vacancies, Partial Arcs)](#5-scenario-4-incomplete-microtubules)
6. [Output Directory & Three-Layer Data Schema](#6-output-directory--three-layer-data-schema)
7. [Reading the five figures](#7-reading-the-five-figures)
8. [Complete CLI Reference](#8-complete-cli-reference)
9. [Troubleshooting & FAQ](#9-troubleshooting--faq)

---

## 1. Installation & Verification

```bash
git clone https://github.com/LAOYU-OF/mtgeom.git
cd mtgeom
pip install -e .
pytest -v tests
```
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
- **Generated plots**: `S1` (3-Slice Cross-Section Ring Map) and `S2` (Orthogonal 3D Views & Continuous Axial Profile).

---

## 3. Scenario 2: Comparing Two Structures (`--ref`)

If you want to quantify deformation, lateral gap opening $\Delta d_\perp$, native contact retention $Q$, de novo cross-gap closure $C_{\text{new}}$, and rigid-body $\mathrm{RMSD}_{\text{ref}}$ of a deformed/final PDB relative to an initial/reference PDB:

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
- Default resolution-specific profiles:
  - **`AA_CA`**: `native_contact_cutoff = 0.80 nm`, lateral separation `Δd_perp >= 1.00 nm` & `Q_lat < 0.10` (`> 90%` contact loss).
  - **`CG_BB`**: `native_contact_cutoff = 1.10 nm`, lateral separation `Δd_perp >= 1.10 nm` & `Q_lat < 0.10`.
  - Longitudinal inter-dimer separation: `Δd_ax >= 1.50 nm` & `Q_long < 0.30`.
  (All thresholds remain configurable via Python API `ContactCalibrationProfile` / `default_contact_profile(...)` or in the ChimeraX GUI.)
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
    --stride 10 \
    --selection core \
    --slice-mode local_ptf \
    --out results_md \
    --plots \
    --chimerax
```

### Key Trajectory Options
- Use `--timeline continuous_timeline.tsv` for physical frame times. Supply one finite, increasing timestamp per source frame, including skipped frames. TSV and CSV support `time_ns` and `time_ps`. Without a timeline, `--dt-ns` sets a constant interval (default `0.1 ns`).
- **Event detection & optional `--ref-window START:END`**:
  - **Default (`ref_window=None`, omit `--ref-window`)**: uses **pure physical dual-threshold + persistence gating** (`Δd_perp >= 1.00 nm [AA] / 1.10 nm [CG]` AND `Q_lat < 0.10`, sustained `>= min_persistence_ns`, default `1.0 ns`). This is recommended for trajectories that start directly from a crystal/cryo-EM build or include position-restrained NVT/NPT equilibration phases, avoiding artificially narrow variance estimates from restrained frames.
  - **Explicit `--ref-window START:END`** (only when you have an **unrestrained equilibrated** reference segment, e.g., `--ref-window 0:5`): additionally calibrates equilibrium contact statistics ($\mu_{Q,\text{ref}}, \sigma_{Q,\text{ref}}$) for standardized $Z_Q(t)$, checks window stationarity/drift, estimates integrated autocorrelation time $\tau_{\text{corr}}$, and applies block-averaged Benjamini–Hochberg FDR ($q < 0.05$) / Benjamini–Yekutieli ($q_{\text{BY}}$) testing with $t_{\text{onset}}$ confidence intervals.
- The default `--axis-mode anchored` follows the best-fit rigid motion of the matched monomer centroids. Tilt and spacing are measured in the carried reference axes while overlays stay in the current structure's coordinates.
- `--min-persistence-ns 1.0`: minimum physical duration for a persistent separation event (when `--ref-window` is supplied, the effective gate is $\max(\text{min\_persistence\_ns}, 3\tau_{\text{corr}})$).

---

## 5. Scenario 4: Incomplete Microtubules

`mtgeom` handles incomplete and defective structures automatically in **Stage 0**:
- **Canonical ring direction & missing-slot preservation (`missing_pf_ids`)**: locks left-handed $13_3$ numbering with the Seam pinned at `PF13-PF01` (`ring_direction = "cw_from_plus"` when viewing from the plus end) and preserves canonical PF numbering across deleted slots.
- **Missing entire protofilament(s)**: detected as missing azimuthal slots (`missing_pf_ids`); the gap across the missing PF is labeled `open_boundary` (not `native_interface`), so its chord width $W_{\text{open}}(t)$ and any de novo cross-gap closure $C_{\text{new}}$ are tracked separately without triggering false native crack alerts.
- **Truncated protofilaments (`truncated_protofilaments`)**: protofilaments missing $\ge 2$ terminal monomers at the `+end`, `-end`, or both ends are explicitly detected with their present and missing axial spans. Flanking protofilaments across the missing span are automatically monitored for **de novo cross-gap closure** ($C_{\text{new}}(z)$, $C_{\text{new}}(t)$, and cross-gap width $W_{\text{open}}$).
- **Internal monomer vacancies** (e.g., a missing monomer inside PF7): upper and lower fragments occupying the same azimuthal slot (`< 9.7°`) with an integer-multiple axial gap (`±0.5 nm`) are automatically bridged into a single protofilament with recorded `internal_vacancies`. Local bending and longitudinal bond calculations automatically skip over vacancies.
- **Small partial arcs (`< 180°` azimuthal coverage, e.g., 4–5 PFs)**: Stage 0 activates a soft radius prior (`[8.0, 15.0] nm`) to prevent unconstrained circle fits from diverging, flags `radius_prior_applied = true`, and reports `N/A` for opposite-PF curvature decoupling (since no opposite protofilaments exist).
- **Tapered ends**: automatically classified as `end_morphology = "tapered"` when PF lengths differ.

---

## 6. Output Directory & Three-Layer Data Schema

Every run creates a clean three-layer hierarchy in `--out`:

### Layer 1 — Executive Summary & Events
- `summary.json`: full provenance (`unit_provenance`, `user_baseline` with 11 metadata fields, `contact_calibration` with cutoff/$\beta_Q$/$\lambda_Q$/thresholds/$\mu_Q$/$\sigma_Q$, `ref_window_diagnostics` [or `null` when `ref_window=None`], `testing_family_provenance`) plus `summary_card_initial`, `summary_card_final`, and `summary_card_peak`.
- `integrity_report.json`: Stage 0 audit (`branch_mode`, `topology_class`, `n_monomers_total`, `n_intact_dimers`, `n_protofilaments`, `missing_pf_slots`, `missing_pf_ids`, `truncated_protofilaments`, `internal_vacancies`, `seam_interface_id`, `end_morphology`, `pf_source_mapping`, `ring_direction`, `warnings`).
- `events.csv`: persistent separation events (`event_id`, `family`, `entity_id`, `lattice_kind`, `t_onset_ns`, `t_onset_ci_low_ns`, `t_onset_ci_high_ns`, `duration_ns`, `peak_delta_nm`, `min_Q`, `p_value`, `q_bh`, `q_by`, `rebound_detected`, `propagated_to_neighbor`, `testing_family_size`).

### Layer 2 — Whole-MT Time Series
- `timeseries.csv`: one row per analyzed frame containing `radius_mean_nm`, `e_memet_max`, `eta_max`, `kappa_shaft_mag_nm_inv`, `bend_radius_nm`, `kappa_sym_nm_inv`, `rmsd_ref_nm`, `theta_tip_max_deg`, `Q_lat_mean`, `Z_Q_lat_mean`, `F_lat_sep`, `Q_long_inter_mean`, `F_long_intact`, `n_closure_contacts`, `C_new_max`, `N_detached`, `N_detached_monomer`, `N_detached_dimer`, `N_detached_oligomer`, `N_detached_components`, `N_lattice_attached_abnormal`, `N_longitudinally_separated`, `N_laterally_disconnected`.

### Layer 3 — Local Detail Tables
- `per_pf.csv`: per-frame, per-protofilament tilt angles (`theta_rad_deg`, `theta_tan_deg`, `delta_theta_tan_deg`), tip flaring (`theta_tip_deg`), de-zig-zagged dimer bending (`beta_dimer_rad_mean_deg`, `beta_dimer_rad_max_deg`), curvature, `radius_mean_nm`, `radius_plus_end_nm`, and line RMSE.
- `per_interface.csv` records the current axial position (`axial_position_nm`), lateral distances, contact metrics, state, and calibration provenance for every measured monomer pair.
- `per_slice.csv`: per-frame, per-slice cross-sectional ellipse fits with `slice_coordinate_mode` (`local_ptf` or `global_z`), slice center, local tangent vector $\mathbf{T}(s)$, `a_nm`, `b_nm`, `e_memet`, `eta`.
- `graph_components.csv`: detached fragment lifecycle history (component ID, onset/reattachment frames, size, monomer indices, classification as `monomer`/`dimer`/`oligomer`).

### Optional Visual Outputs
- `figures/`: `PNG` (`300 DPI`) + editable vector `PDF` (or `SVG`) for `S1`, `S2`, `T1`, `T2`, `T3`.
- `chimerax/` contains four `.bild` files and `visualize.cxc` with 3D PF labels. A trajectory export also includes `overlay_frame.dcd`, which supplies the last analyzed coordinates to the scene.

---

## 7. Reading the five figures

- S1 shows radial tilt and local interface loss rate on three sections.
- S2 retains axial Q and the two projections, without cyan boxes.
- T1 shows raw interface loss rate with synced total contact strength `T`, shaft curvature, flattening and tip angles.
- T2 is one interface-by-time ILR heatmap (`0%` centered, red = loss / blue = gain) with the seam first.
- T3 shows tip flaring, radial displacement and final flaring angles.

See [interface loss rate definitions](CONTACT_RETENTION.md) for the first-frame denominator and bead selection.

## 8. Complete CLI Reference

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
  --ref-window START:END      Optional unrestrained equilibrium reference window in ns
                              (omit for default pure physical dual-threshold + persistence gating)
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
  --fdr-alpha FLOAT           BH-FDR significance threshold when --ref-window is set (default: 0.05)

Output:
  --out DIR                   Output directory (required)
  --plots                     Generate publication PNG + vector figures
  --chimerax                  Export ChimeraX geometry and PF labels (BILD + CXC)
  --lang {en,zh}              Figure label language (default: en)
  --vector {pdf,svg}          Vector figure format (default: pdf)
```

---

## 9. Troubleshooting & FAQ

**Q1: `UnitAmbiguityError: DCD file '...' does not carry verified length unit metadata`**
- **Fix**: Pass `--traj-length-unit A` (most common for NAMD, CHARMM, VMD, MDAnalysis, and GROMACS-to-DCD conversions) or `--traj-length-unit nm` if your exporter wrote nanometers.

**Q2: Should I always pass `--ref-window`?**
- **No.** Omit `--ref-window` (`ref_window=None`, the default) unless your trajectory contains a genuine **unrestrained** equilibrated baseline segment. Pointing `--ref-window` at a position-restrained NVT/NPT equilibration phase artificially shrinks $\sigma_{\text{ref}}$ and biases FDR statistics. If you see `Reference window shows non-stationary drift`, either omit `--ref-window` to use pure physical gating (`Δd_perp >= 1.00 nm [AA] / 1.10 nm [CG]` & `Q_lat < 0.10`, sustained `>= 1.0 ns`) or pick an earlier pre-crack unrestrained window.

**Q3: Can I directly compare raw $Q_{\text{lat}}$ between an all-atom simulation and a Martini CG simulation?**
- **No — not using raw $Q$ alone.** All-atom `CA` (`0.80 nm`, `Δd_perp >= 1.00 nm`) and Martini `BB` (`1.10 nm`, `Δd_perp >= 1.10 nm`) have different spatial resolutions and equilibrium contact fluctuations. Compare raw $Q$ strictly within the same resolution, and use standardized $Z_Q(t) = (Q(t) - \mu_{Q,\text{ref}})/\sigma_{Q,\text{ref}}$ alongside physical gap distances $\Delta d_\perp$ for cross-resolution trend comparisons.

**Q4: My microtubule is broken across periodic boundary conditions (PBC).**
- Make the microtubule whole/unwrapped before running `mtgeom` (e.g., GROMACS `gmx trjconv -pbc whole -pbc nojump`). `mtgeom` explicitly records this expectation in output metadata (`pbc_note`).
