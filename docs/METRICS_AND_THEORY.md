# `mtgeom` v0.6.3 Mathematical Formulation & Parameter Provenance

This document specifies the mathematical definitions, algorithmic safeguards, baseline policy, and biophysical parameter provenance implemented in `mtgeom` v0.6.3.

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
2. **`trajectory_ref_frame`**: the trajectory's reference frame ($t_0$) and optional equilibrium reference window (`--ref-window`);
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
3. **Canonical Left-Handed $13_3$ Ring Direction, Seam Lock & Missing-Slot Preservation**:
   Protofilaments are ordered in the canonical left-handed $13_3$ clockwise ring direction when viewed from the plus end (`ring_direction = "cw_from_plus"`), with the heterotypic ($\alpha\text{–}\beta$) **`Seam` (A-lattice)** locked at **`PF13-PF01`** (and homotypic $\alpha\text{–}\alpha$, $\beta\text{–}\beta$ interfaces classified as **`B-lattice`**). Deleted protofilament slots preserve their canonical numbering (`missing_pf_ids`) and their flanking gaps are tracked as **`open_boundary`** rather than native interfaces.
4. **Truncated Protofilament Detection (`truncated_protofilaments`)**:
   Protofilaments missing $\ge 2$ terminal monomers relative to the full tube length at the `+end`, `-end`, or both ends are automatically identified, recording `pf_id`, `n_monomers`, `expected_monomers`, `missing_end`, `present_z_range_nm`, and `missing_z_range_nm`.
5. **3-Start Lateral Pairing**:
   Adjacent protofilaments are paired by mutual nearest neighbors within axial stagger $|\Delta z| \le 2.0\text{ nm}$.

---

## 3. Local Geometry Metrics (Groups A–E & Cross-Gap Closure)

### Group A — Protofilament Global Line Fit & Cylindrical Tilt
SVD line fit on protofilament monomer centroids gives unit direction $\hat{v}_i$ (oriented $-\to+$) and residual $\mathrm{RMSE}_i$. Projected onto the local cylindrical frame $(\hat{e}_z, \hat{e}_{r,i}, \hat{e}_{\phi,i})$:
$$\theta_{\text{rad},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{r,i},\; \hat{v}_i\cdot\hat{e}_z), \qquad \theta_{\text{tan},i} = \operatorname{atan2}(\hat{v}_i\cdot\hat{e}_{\phi,i},\; \hat{v}_i\cdot\hat{e}_z)$$
Global mean $\bar{\theta}_{\text{tan}}$ reports supertwist; individual deviation $\delta\theta_{\text{tan},i} = \theta_{\text{tan},i} - \bar{\theta}_{\text{tan}}$ measures tangential swing.

### Group B — De-Zig-Zagged Local Bending & Tip Flaring
Consecutive monomer steps contain an intrinsic $\sim 3^\circ$ $\alpha/\beta$ alternating zig-zag even in straight lattices. Using 2-monomer chords $\hat{u}_{i,k} = (\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k})/\|\mathbf{c}_{i,k+2}-\mathbf{c}_{i,k}\|$ reduces the straight-MT baseline to $\approx 0.12^\circ$, yielding clean dimer bending angles $\beta^{\text{dimer}}_{\text{rad}}, \beta^{\text{dimer}}_{\text{tan}}$ (`deg/dimer`), plus-end tip flaring $\theta_{\text{tip},i}$, and 3-point Menger curvature $\kappa_{i,k}$.


**3D arc-length third-derivative penalized cubic B-spline.** Each contiguous PF segment is parameterized by cumulative 3D chord length and fit in all three coordinates by minimizing squared residuals plus $\lambda\int\|\mathbf{C}'''(s)\|^2\,ds$. The default cutoff is $\Lambda_c=c_0 L_{\rm mon}$ with $c_0=4.5$, and $\lambda=(\Lambda_c/(2\pi))^6/L_{\rm mon}$. The reference-calibrated alternating $\alpha/\beta$ displacement is subtracted in a minimally rotating local frame; all $N$ monomers are retained. Longitudinally separated segments are fit independently. Guardrails use a line for $N=2$ (curvature unavailable), a quadratic fit for $N=3\ldots4$, and the penalized cubic spline for $N\ge5$. `curve_fit_rmse_nm` is the 3D fit residual diagnostic; values above `0.25 nm` set `curve_kink_warning`, indicating a possible unresolved kink rather than proving one. `curve_edf` is the effective degrees of freedom (the smoother-matrix trace for the spline, polynomial degree plus one for short fits).

At the plus end, `theta_tip_deg` is the radial angle of the local curve tangent relative to the local centerline tangent, and `radius_plus_end_nm` is its radial position in the local frame; `theta_tip_chord_deg` retains the earlier chord estimate. `theta_tip_tan_deg` is the corresponding tangential angle, while `delta_s_phi_plus_nm` is tangential tip displacement relative to the reference. These provide directional closure measures alongside gap widths.

### Group C — Inter-Protofilament Gaps & Relative Angles
For each paired lateral couple $(m,n)$ with displacement $\Delta\mathbf{r} = \mathbf{c}_n - \mathbf{c}_m$:
$$d_\perp = \|\Delta\mathbf{r} - (\Delta\mathbf{r}\cdot\hat{a})\hat{a}\|, \qquad \Delta d_\perp(t) = d_\perp(t) - d_\perp(t_0)$$
decomposed into circumferential opening $d_\phi$ and radial step $d_r$, together with inter-line splay $\alpha_{ij}$ and tangential divergence $\Delta\theta_{\text{tan},ij}$.

Local tangent angles `alpha_ij_plus_deg` and `alpha_ij_max_deg` report, respectively, the angle at the most plus-end paired monomers and the maximum angle over paired monomers; `alpha_ij` remains the global-line angle.

### Group D — Local Parallel Transport Frame (PTF) Cross-Section Flattening
To eliminate false ovalization caused by slicing a bent circular tube with fixed global $z$-planes:
1. Fit a smooth arc-length-parameterized centerline $\mathbf{C}(s)$ through cross-sectional ring centers, with unit tangent $\mathbf{T}(s) = d\mathbf{C}/ds$.
2. Propagate a twist-free **Parallel Transport Frame** $(\mathbf{N}(s), \mathbf{B}(s))$ along $\mathbf{C}(s)$ via minimal rotations $\mathbf{N}_{m+1} = \mathbf{R}(\mathbf{T}_m \to \mathbf{T}_{m+1})\mathbf{N}_m$, $\mathbf{B}_{m+1} = \mathbf{T}_{m+1}\times\mathbf{N}_{m+1}$.
3. Intersect protofilament polylines with the orthogonal plane $\Pi(s_m) = \{\mathbf{x}: (\mathbf{x}-\mathbf{C}(s_m))\cdot\mathbf{T}(s_m)=0\}$, project into $(\mathbf{N}, \mathbf{B})$, and fit an ellipse (Fitzgibbon direct fit) with semi-axes $a \ge b$:
$$e_{\text{Memet}} = 1 - \frac{b}{R_0}, \qquad \eta = \frac{a}{b}$$
Reference morphological markers (joint criterion): significant flattening ($e \ge 0.15$ & $\eta \ge 1.10$), Brazier buckling ($e \ge 2/9 \approx 0.222$ & $\eta \ge 1.20$), uniform radial compression ($e \ge 0.15$ & $\eta < 1.10$). `global_z` mode is retained for fast straight-tube checks.

**Guard-railed local PTF centerline.** At each station, laterally separated PFs are excluded by selecting the largest intact arc, and a Huber-robust circle fit estimates the center. For a defective ring, a long tube requires intact angular coverage greater than $180^\circ$; otherwise the method falls back to a straight frame. A short defective tube (median PF length $L\le2.2R_0$) also falls back when coverage is below $280^\circ$. Fewer than three valid centerline stations likewise trigger fallback; `centerline_fallback_reason` records the cause. Beyond the fitted centerline endpoints, tangent-linear extension prevents uncontrolled polynomial extrapolation.

Longitudinal subunit spacing $d_{\text{ax}}$ distinguishes `intra-dimer` vs. `inter-dimer` interfaces; longitudinal rupture monitoring applies strictly to `inter-dimer` bonds.

### Group E — Resolution-Independent Best–Hummer–Eaton Native Contact Retention $Q$
$$Q(t) = \frac{1}{|\mathcal{C}_0|}\sum_{(a,b)\in\mathcal{C}_0}\frac{1}{1+\exp\!\big[\beta_Q(r_{ab}(t)-\lambda_Q r_{ab}(t_0))\big]}$$
with $\beta_Q = 50\text{ nm}^{-1}$, $\lambda_Q = 1.2$, and **independent resolution profiles**:
- **`AA_CA`**: default `native_contact_cutoff = 0.80 nm`, lateral separation $\Delta d_\perp \ge 1.00\text{ nm}$ & $Q_{\text{lat}} < 0.10$
- **`CG_BB`**: default `native_contact_cutoff = 1.10 nm`, lateral separation $\Delta d_\perp \ge 1.10\text{ nm}$ & $Q_{\text{lat}} < 0.10$

Outputs raw $Q(t)$, equilibrium shift $\Delta Q(t) = Q(t) - \mu_{Q,\text{ref}}$, and standardized score $Z_Q(t) = (Q(t)-\mu_{Q,\text{ref}})/\sigma_{Q,\text{ref}}$.

### Group F — De Novo Cross-Gap Closure Metrics ($W_{\text{open}}$ & $C_{\text{new}}$)
For any defective lattice carrying deleted PF (`open_boundary`) or truncated PF (`truncated_protofilaments`) gaps, `mtgeom` automatically pairs the two flanking protofilaments $(A, B)$ across the missing axial span and evaluates two complementary closure metrics at every frame:
1. **Minimum Cross-Gap Opening Width $W_{\text{open}}(t)$ (`min_gap_d_perp_nm`)**:
   $$W_{\text{open}}(t) = \min_{\substack{m_a \in A_{\text{gap}},\; m_b \in B_{\text{gap}} \\ |z_b - z_a| \le 1.25\,L_{\text{mon}}}} \big\|(\mathbf{c}_{m_b} - \mathbf{c}_{m_a}) - \big((\mathbf{c}_{m_b} - \mathbf{c}_{m_a})\cdot\hat{a}\big)\hat{a}\big\|$$
   evaluated prior to any contact-distance pre-filter so it continuously tracks closure from wide-open initial gaps ($\sim 10\text{–}11\text{ nm}$) down to native single-interface contact spacing ($\sim 5.0\text{–}5.5\text{ nm}$).
2. **Gaussian-Kernel Normalized De Novo Closure Density $C_{\text{new}}(z)$**:
   Every non-native backbone atom/bead contact $(a, b)$ across the gap within the resolution-specific cutoff ($r_{ab} \le r_{\text{cut}}$) contributes a Gaussian kernel centered at its axial midpoint $z_{ab}$ with bandwidth $\sigma_z = 0.45\,L_{\text{mon}}$, yielding the linear contact density $\rho_{\text{new}}(z)$ (`contacts / nm`). Normalizing by the system's own $t_0$ reference native lateral contact linear density $\rho_{\text{native,ref}} = \bar{N}_{\text{native}} / L_{\text{mon}}$ gives the dimensionless closure profile:
   $$C_{\text{new}}(z) = \frac{\rho_{\text{new}}(z)}{\rho_{\text{native,ref}}}, \qquad C_{\text{new,max}}(t) = \max_z C_{\text{new}}(z, t)$$
   where $C_{\text{new}} = 0$ indicates an open gap and $C_{\text{new}} \approx 1$ indicates native-like lateral contact packing across the healed defect.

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

### 4.3 Event Detection & Optional Autocorrelation-Aware Reference-Window Testing
`mtgeom` supports two explicit, transparent event-detection modes recorded in `testing_family_provenance`:

- **Default Operational Mode (`ref_window=None` — Pure Physical Persistence Gating)**:
  Applies the joint physical separation criterion — lateral ($\Delta d_\perp \ge 1.00\text{ nm}$ [AA] / $1.10\text{ nm}$ [CG] and $Q_{\text{lat}} < 0.10$) or longitudinal `inter-dimer` ($\Delta d_{\text{ax}} \ge 1.50\text{ nm}$ and $Q_{\text{long}} < 0.30$) — gated by minimum sustained physical duration (`>= min_persistence_ns`, default `1.0 ns`). This default avoids false variance shrinkage when trajectories begin with position-restrained NVT/NPT equilibration phases.
- **Optional Reference-Window Mode (explicit `--ref-window START:END`, unrestrained equilibrium only)**:
  1. **Reference-window stationarity check** (global mean drift $|z| < 2.5$ and max single-entity drift $< 0.5\text{ nm}$);
  2. **Integrated autocorrelation time $\tau_{\text{corr}}$** via Geyer's initial positive sequence using the reference window's own physical step `dt_ref`, setting block size $B = \max(1, \lceil 2\tau_{\text{corr}}/\Delta t_{\text{ref}}\rceil)$;
  3. **Explicit testing family**: `single_trajectory × metric_family × N_entities × N_post_ref_blocks`, corrected via **Benjamini–Hochberg FDR ($q < 0.05$)** with conservative **Benjamini–Yekutieli ($q_{\text{BY}}$)** cross-check;
  4. **Joint physical + persistence gate**: sustained for at least $\max(1.0\text{ ns}, 3\tau_{\text{corr}})$, outputting $t_{\text{onset}}$ with confidence interval `[t_onset_ci_low, t_onset_ci_high]`, rebound flag, and neighbor-propagation flag.

---

## 5. Parameter Provenance Table

| Tier | Parameters | Biophysical Basis / Source |
|---|---|---|
| **T1 (Measured / Theoretical Physical Constants)** | $13_3$ helical twist $-27.69^\circ$, $Z$-rise $0.938\text{ nm}$; dimer repeat GDP $\sim 8.16\text{ nm}$ vs. GMPCPP $\sim 8.32\text{–}8.40\text{ nm}$; tip flaring $\sim 12^\circ\pm 7^\circ/\text{dimer}$; curved crystal $12^\circ\text{–}14^\circ/\text{monomer}$; elastic flattening $\sim 15\%$, Brazier critical $e_c = 2/9 \approx 0.222$ | Sui & Downing (2010); Zhang et al. (2015, 2018); Igaev & Grubmüller (2020); McIntosh et al. (2018); Ravelli et al. (2004); Kononova et al. (2014); Memet et al. (2018) |
| **T2 (Model-Transferred / Geometric / User-Derived)** | User reference baseline $R_0, d_{\perp,0}, \rho_{\text{native,ref}}$ (extracted strictly from `--ref` or trajectory $t_0$); lateral separation thresholds $\Delta d_\perp \ge 0.5 / 1.00\text{ nm}$ (AA) or $1.10\text{ nm}$ (CG); longitudinal `inter-dimer` separation $\Delta d_{\text{ax}} \ge 1.0 / 1.50\text{ nm}$; topology windows `long_bond=[3.3, 4.6] nm`, `stagger=2.0 nm`, `bridge_tol=±0.5 nm`, small-arc `radius_prior=[8.0, 15.0] nm` | Zakharov et al. (2015); Tong & Voth (2020); Grafmüller et al. (2013); microtubule lattice geometry |
| **T3 (Statistical & Operational)** | `AA_CA` cutoff `0.80 nm`, `CG_BB` cutoff `1.10 nm`, $\beta_Q = 50\text{ nm}^{-1}$, $\lambda_Q = 1.2$, $Q_{\text{warn}} = 0.60$, $Q_{\text{lat,sep}} = 0.10$, $Q_{\text{long,sep}} = 0.30$, closure bandwidth $\sigma_z = 0.45\,L_{\text{mon}}$, `c0 = 4.5`, `kink_rmse_warn = 0.25 nm`, BH-FDR / BY $\alpha = 0.05$ (when `--ref-window` set), persistence gate `>= 1.0 ns` (or $\max(1.0\text{ ns}, 3\tau_{\text{corr}})$) | Best, Hummer & Eaton (2013); Benjamini & Hochberg (1995); Benjamini & Yekutieli (2001); empirical AA/Martini sensitivity calibration; adversarial synthetic ground-truth benchmark (curve smoothing and kink diagnostic) |
