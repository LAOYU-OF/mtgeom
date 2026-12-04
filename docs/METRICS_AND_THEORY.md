# `mtgeom` v6.1 Mathematical Formulation & Parameter Provenance

This document specifies the mathematical definitions, algorithmic safeguards, baseline policy, and biophysical parameter provenance implemented in `mtgeom` v6.1.

---

## 1. Units, Coordinates & User-Reference-Only Baseline Policy

### 1.1 Internal Physical Units
- **Length**: `nm`
- **Angles**: `deg`
- **Curvature**: `nm⁻¹`
- **Input unit resolution (`units.py`)**:
  - `PDB` / `mmCIF` → default `Å` ($\times 0.1$)
  - `GRO` / `XTC` → default `nm` ($\times 1.0$)
  - **`DCD` → NO silent default.** Raises `UnitAmbiguityError` unless explicitly specified (`--traj-length-unit A|nm`) or accompanied by verified source metadata. Every output file records `input_format`, `source_length_unit`, `internal_length_unit`, `unit_scale_factor`, `unit_source`, and `auto_detected`.

### 1.2 User-Reference-Only Baseline Policy
`mtgeom` **never** imposes hardcoded personal structures or synthetic ideal-lattice baselines. Reference geometry ($R_0$, lateral spacing, native contacts $\mathcal{C}_0$) is derived exclusively from:
1. **`external_user_ref`**: an explicit user reference structure (`--ref ref.pdb`);
2. **`trajectory_ref_frame`**: the trajectory's reference frame ($t_0$) and equilibrium reference window (`--ref-window`);
3. **`self_structure_only`**: pure geometry of the input structure alone when analyzing a standalone static frame without `--ref`.

Every baseline carries an 11-field metadata block (`species`, `tubulin_type`, `nucleotide_state`, `protofilament_number`, `lattice_type`, `resolution`, `selection_mode`, `ctt_treatment`, `reference_structure`, `baseline_version`, `calibration_date`); unknown fields remain `"unknown"`.

---

## 2. Stage 0: Topology Reconstruction & Integrity Audit

1. **Anti-PCA-Flip Axis Determination**:
   For short microtubule segments ($L < \sqrt{6}R \approx 27.2\text{ nm}$), global point-cloud PCA flips the principal axis by $90^\circ$ into the cross-sectional plane. `mtgeom` first chains longitudinal neighbors within `long_bond_range = [3.3, 4.6] nm` and turning angle $< 45^\circ$, computes an iteratively Huber-weighted consensus direction $\hat{a}$ across segments of length $\ge 2$, and fits the cross-sectional center $\mathbf{o}_0$ via Taubin initialization + Huber 2D circle fitting.
   - Azimuthal coverage $\ge 180^\circ$: unconstrained circle fit.
   - Partial arcs $< 180^\circ$: soft radius prior $R \in [8.0, 15.0]\text{ nm}$ prevents divergence and sets `radius_prior_applied = true`.
2. **Internal-Vacancy Fragment Bridging**:
   Non-overlapping segments sharing an azimuthal slot ($|\Delta\phi| < 0.35\,\Delta\phi_0 \approx 9.7^\circ$) with an integer-multiple axial gap $|\Delta z - (k+1)L_{\text{mon}}| \le 0.5\text{ nm}$ ($k \ge 1$) are merged into one protofilament with explicit `internal_vacancies`.
3. **3-Start Lateral Pairing & Seam Classification**:
   Adjacent protofilaments are paired by mutual nearest neighbors within axial stagger $|\Delta z| \le 2.0\text{ nm}$. Heterotypic ($\alpha\text{–}\beta$) interfaces are classified as **`Seam` (A-lattice)**; homotypic ($\alpha\text{–}\alpha$, $\beta\text{–}\beta$) as **`B-lattice`**; gaps across missing PF slots as **`open_boundary`**.

---

## 3. Local Geometry Metrics (Groups A–E)

### Group A — Protofilament Global Line Fit & Cylindrical Tilt
SVD line fit on protofilament monomer centroids gives unit direction $\hat{v}_i$ (oriented $-\to+$) and residual $\mathrm{RMSE}_i$. Projected onto the local cylindrical frame $(\hat{e}_z, \hat{e}_{r,i}, \hat{e}_{\phi,i})$:
$$\theta_{\text{rad},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{r,i},\; \hat{v}_i\cdot\hat{e}_z), \qquad \theta_{\text{tan},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{\phi,i},\; \hat{v}_i\cdot\hat{e}_z)$$
Global mean $\bar{\theta}_{\text{tan}}$ reports supertwist; individual deviation $\delta\theta_{\text{tan},i} = \theta_{\text{tan},i} - \bar{\theta}_{\text{tan}}$ measures tangential swing.

### Group B — De-Zig-Zagged Local Bending & Tip Flaring
Consecutive monomer steps contain an intrinsic $\sim 3^\circ$ $\alpha/\beta$ alternating zig-zag even in straight lattices. Using 2-monomer chords $\hat{u}_{i,k} = (\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k})/\|\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k}\|$ reduces the straight-MT baseline to $\approx 0.12^\circ$, yielding clean dimer bending angles $\beta^{\text{dimer}}_{\text{rad}}, \beta^{\text{dimer}}_{\text{tan}}$ (`deg/dimer`), plus-end tip flaring $\theta_{\text{tip},i}$, and 3-point Menger curvature $\kappa_{i,k}$.

### Group C — Inter-Protofilament Gaps & Relative Angles
For each paired lateral couple $(m,n)$ with displacement $\Delta\mathbf{r} = \mathbf{c}_n - \mathbf{c}_m$:
$$d_\perp = \|\Delta\mathbf{r} - (\Delta\mathbf{r}\cdot\hat{a})\hat{a}\|, \qquad \Delta d_\perp(t) = d_\perp(t) - d_\perp(t_0)$$
decomposed into circumferential opening $d_\phi$ and radial step $d_r$, together with inter-line splay $\alpha_{ij}$ and tangential divergence $\Delta\theta_{\text{tan},ij}$.

### Group D — Local Parallel Transport Frame (PTF) Cross-Section Flattening
To eliminate false ovalization caused by slicing a bent circular tube with fixed global $z$-planes:
1. Fit a smooth arc-length-parameterized centerline $\mathbf{C}(s)$ through cross-sectional ring centers, with unit tangent $\mathbf{T}(s) = d\mathbf{C}/ds$.
2. Propagate a twist-free **Parallel Transport Frame** $(\mathbf{N}(s), \mathbf{B}(s))$ along $\mathbf{C}(s)$ via minimal rotations $\mathbf{N}_{m+1} = \mathbf{R}(\mathbf{T}_m \to \mathbf{T}_{m+1})\mathbf{N}_m$, $\mathbf{B}_{m+1} = \mathbf{T}_{m+1}\times\mathbf{N}_{m+1}$.
3. Intersect protofilament polylines with the orthogonal plane $\Pi(s_m) = \{\mathbf{x}: (\mathbf{x}-\mathbf{C}(s_m))\cdot\mathbf{T}(s_m)=0\}$, project into $(\mathbf{N}, \mathbf{B})$, and fit an ellipse (Fitzgibbon direct fit) with semi-axes $a \ge b$:
$$e_{\text{Memet}} = 1 - \frac{b}{R_0}, \qquad \eta = \frac{a}{b}$$
Reference morphological markers (joint criterion): significant flattening ($e \ge 0.15$ & $\eta \ge 1.10$), Brazier buckling ($e \ge 2/9 \approx 0.222$ & $\eta \ge 1.20$), uniform radial compression ($e \ge 0.15$ & $\eta < 1.10$). `global_z` mode is retained for fast straight-tube checks.

Longitudinal subunit spacing $d_{\text{ax}}$ distinguishes `intra-dimer` vs. `inter-dimer` interfaces; longitudinal rupture monitoring applies strictly to `inter-dimer` bonds.

### Group E — Resolution-Independent Best–Hummer–Eaton Native Contact Retention $Q$
$$Q(t) = \frac{1}{|\mathcal{C}_0|}\sum_{(a,b)\in\mathcal{C}_0}\frac{1}{1+\exp\!\big[\beta_Q(r_{ab}(t)-\lambda_Q r_{ab}(t_0))\big]}$$
with $\beta_Q = 50\text{ nm}^{-1}$, $\lambda_Q = 1.2$, and **independent resolution profiles**:
- **`AA_CA`**: default `native_contact_cutoff = 0.80 nm`
- **`CG_BB`**: default `native_contact_cutoff = 1.10 nm`

Outputs raw $Q(t)$, equilibrium shift $\Delta Q(t) = Q(t) - \mu_{Q,\text{ref}}$, and standardized score $Z_Q(t) = (Q(t)-\mu_{Q,\text{ref}})/\sigma_{Q,\text{ref}}$.

---

## 4. Whole-MT Summary, Dynamic Connectivity Graph & Event Statistics

### 4.1 Opposite-PF Curvature Vector Decoupling
Fitting 2D quadratic curves to each protofilament yields curvature vectors $\vec{\kappa}_i \in \mathbb{R}^2$, decomposed via Huber regression:
$$\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$$
- $\vec{\kappa}_{\text{shaft}}$: coherent whole-tube banana bending ($R_{\text{bend}} = 1/\|\vec{\kappa}_{\text{shaft}}\|$);
- $\kappa_{\text{sym}}$: symmetric radial splay/flaring;
- $\vec{\varepsilon}_i$: unilateral local bending residual.
(Outputs `N/A` when azimuthal coverage $\le 180^\circ$.)

### 4.2 Dynamic Connectivity Graph $G(t) = (V, E(t))$
Nodes $V$ are monomers; edges are `lateral`, `intra-dimer`, and `inter-dimer` bonds (`intact` and `warning` remain connected; `separated` breaks the edge). The main lattice component $C_{\text{main}}(t)$ is tracked continuously by maximum overlap with the previous main lattice and core anchor set $V_{\text{core}}$, preventing identity swaps during severe disassembly. Outputs:
- `N_detached` (total monomers disconnected from $C_{\text{main}}(t)$), broken down into `N_detached_monomer`, `N_detached_dimer`, `N_detached_oligomer`, and `N_detached_components` (with fragment formation/growth/reattachment tracking);
- `N_lattice_attached_abnormal` (monomers still connected to $C_{\text{main}}(t)$ but carrying $\ge 1$ `separated` edge), `N_longitudinally_separated`, and `N_laterally_disconnected`.

### 4.3 Autocorrelation-Aware Event Detection
1. **Reference-window stationarity check** (global mean drift $|z| < 2.5$ and max single-entity drift $< 0.5\text{ nm}$);
2. **Integrated autocorrelation time $\tau_{\text{corr}}$** via Geyer's initial positive sequence using the reference window's own physical step `dt_ref`, setting block size $B = \max(1, \lceil 2\tau_{\text{corr}}/\Delta t_{\text{ref}}\rceil)$;
3. **Explicit testing family**: `single_trajectory × metric_family × N_entities × N_post_ref_blocks`, corrected via **Benjamini–Hochberg FDR ($q < 0.05$)** with conservative **Benjamini–Yekutieli ($q_{\text{BY}}$)** cross-check;
4. **Joint physical + persistence gate**: lateral ($\Delta d_\perp \ge 1.0\text{ nm}$ [AA] / $1.1\text{ nm}$ [CG] and $Q_{\text{lat}} < 0.10$) or longitudinal `inter-dimer` ($\Delta d_{\text{ax}} \ge 1.5\text{ nm}$ and $Q_{\text{long}} < 0.30$) sustained for at least $\max(1.0\text{ ns}, 3\tau_{\text{corr}})$, outputting $t_{\text{onset}}$ with confidence interval `[t_onset_ci_low, t_onset_ci_high]`, rebound flag, and neighbor-propagation flag.

---

## 5. Parameter Provenance Table

| Tier | Parameters | Biophysical Basis / Source |
|---|---|---|
| **T1 (Measured / Theoretical Physical Constants)** | $13_3$ helical twist $-27.69^\circ$, $Z$-rise $0.938\text{ nm}$; dimer repeat GDP $\sim 8.16\text{ nm}$ vs. GMPCPP $\sim 8.32\text{–}8.40\text{ nm}$; tip flaring $\sim 12^\circ\pm 7^\circ/\text{dimer}$; curved crystal $12^\circ\text{–}14^\circ/\text{monomer}$; elastic flattening $\sim 15\%$, Brazier critical $e_c = 2/9 \approx 0.222$ | Sui & Downing (2010); Zhang et al. (2015, 2018); Igaev & Grubmüller (2020); McIntosh et al. (2018); Ravelli et al. (2004); Kononova et al. (2014); Memet et al. (2018) |
| **T2 (Model-Transferred / Geometric / User-Derived)** | User reference baseline $R_0, d_{\perp,0}$ (extracted strictly from `--ref` or trajectory $t_0$); lateral separation thresholds $\Delta d_\perp \ge 0.5 / 1.0\text{ nm}$ (AA) or $1.10\text{ nm}$ (CG); longitudinal `inter-dimer` separation $\Delta d_{\text{ax}} \ge 1.0 / 1.5\text{ nm}$; topology windows `long_bond=[3.3, 4.6] nm`, `stagger=2.0 nm`, `bridge_tol=±0.5 nm`, small-arc `radius_prior=[8.0, 15.0] nm` | Zakharov et al. (2015); Tong & Voth (2020); Grafmüller et al. (2013); microtubule lattice geometry |
| **T3 (Statistical & Operational)** | `AA_CA` cutoff `0.80 nm`, `CG_BB` cutoff `1.10 nm`, $\beta_Q = 50\text{ nm}^{-1}$, $\lambda_Q = 1.2$, $Q_{\text{warn}} = 0.60$, $Q_{\text{lat,sep}} = 0.10$, $Q_{\text{long,sep}} = 0.30$, BH-FDR / BY $\alpha = 0.05$, persistence gate $\max(1.0\text{ ns}, 3\tau_{\text{corr}})$ | Best, Hummer & Eaton (2013); Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001); empirical AA/Martini sensitivity calibration |
