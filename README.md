# `mtgeom` — Microtubule 3D Geometry, Integrity & Interface Loss Rate (v0.6.5)

[English](README.md) | [简体中文](README_zh.md)

> **Release Focus Notice (v0.6.5):** Development is currently focused on the **UCSF ChimeraX plugin (`ChimeraX-mtgeom`)**. Standalone Python package & CLI maintenance and downloads are **temporarily paused / closed** (the Python `.whl` download has been removed from GitHub Releases). Please use the self-contained ChimeraX plugin below.

**`mtgeom`** is a biophysically grounded tool for quantitative 3D analysis of microtubule (MT) protofilament geometry, structural integrity, interface loss rate (ILR), and disassembly dynamics, delivered as a native **UCSF ChimeraX plugin**.

It natively supports **static structures** (`PDB`, `mmCIF`, `GRO`) and **MD trajectories** (`DCD`, `XTC`), works seamlessly across **all-atom (`CA`)** and **Martini coarse-grained (`BB`)** representations, and handles **both intact 13-protofilament microtubules and incomplete lattices** (missing protofilaments, truncated protofilaments, internal monomer vacancies, partial arcs `< 180°`, and tapered ends).

---

## Key Capabilities (v0.6.5)

| Capability | Design & Biophysical Rationale |
|---|---|
| **Stage 0 Topology & Integrity Audit** | Anti-PCA-flip consensus axis (safe for short tubes $L < \sqrt{6}R$), robust circle fit (with soft radius prior only for `< 180°` partial arcs), canonical left-handed $13_3$ ring direction & Seam lock (`PF13-PF01`), missing-slot preservation (`missing_pf_ids`), **truncated protofilament detection (`truncated_protofilaments`)**, internal-vacancy fragment bridging, and explicit `open_boundary` tracking. |
| **De Novo Cross-Gap Closure Engine** | Automatically tracks flanking protofilaments across deleted or truncated PF gaps, quantifying Gaussian-kernel normalized closure contact density $C_{\text{new}}(z) = \rho_{\text{new}}(z)/\rho_{\text{native,ref}}$, trajectory peak $C_{\text{new}}(t)$, and cross-gap width $W_{\text{open}}$ (`min_gap_d_perp_nm`). |
| **Local Parallel Transport Frame (PTF) Cross-Sections** | Fits a smooth centerline $\mathbf{C}(s)$ and slices protofilaments strictly orthogonal to the local tangent $\mathbf{T}(s)$ via a Bishop Parallel Transport Frame — **eliminating bend-induced false ovalization** (`local_ptf` default + `global_z` fast mode). |
| **Opposite-PF Curvature Decoupling** | Huber vector decomposition $\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$ separates whole-tube banana bending from symmetric outward splay and unilateral local flaring. |
| **AA/CG Contact $Q$ & Separation Thresholds** | Best–Hummer–Eaton continuous $Q(t)$ with resolution-specific defaults (**`AA_CA = 0.80 nm`**, $\Delta d_\perp \ge 1.00\text{ nm}$; **`CG_BB = 1.10 nm`**, $\Delta d_\perp \ge 1.10\text{ nm}$) and strict lateral separation cutoff **`Q_lat < 0.10`** (`> 90%` native contact loss; longitudinal inter-dimer `Q_long < 0.30`), outputting raw $Q$, $\Delta Q$, and equilibrium-standardized $Z_Q$ with full provenance metadata. |
| **Strict Length-Unit Enforcement** | `PDB`/`mmCIF` default to `Å`, `GRO`/`XTC` default to `nm`; **`DCD` has no silent default** and requires explicit `--traj-length-unit A|nm` (preventing silent $10\times$ scaling errors). |
| **Dynamic Connectivity Graph $G(t)=(V,E(t))$** | Distinguishes local interface opening (`N_lattice_attached_abnormal`) from true detachment from the anchored main lattice (`N_detached`, `N_detached_monomer`, `N_detached_dimer`, `N_detached_oligomer`, plus fragment lifecycle tracking). |
| **Event Detection & Optional Reference Window** | Default `ref_window=None` applies pure physical dual-threshold + `≥ 1.0 ns` persistence gating (avoiding biased variance estimates from position-restrained NVT/NPT phases). Passing explicit `--ref-window START:END` enables full stationarity checks, Geyer ACF/$\tau_{\text{corr}}$ block averaging, BH-FDR ($q < 0.05$) / BY testing, and $t_{\text{onset}}$ confidence intervals. |
| **User-Reference-Only Baseline Policy** | Never imposes hardcoded personal models or synthetic ideal lattices. Baselines are extracted strictly from the user's `--ref` structure, trajectory reference frame/window, or standalone `self_structure_only` pure geometry, with 11-field metadata provenance. |
| **Interface Loss Rate (ILR) & Five Figures** | Martini core BB+SC ($\alpha$ 1–436, $\beta$ 1–427) ring-wide interface loss rate `ILR(t) = (1 - T(t)/T(0)) × 100%` (Scheme A: `T = T_native + T_gap`, including cross-gap flanking pairs across missing/truncated PFs while excluding opposite-wall collisions; `T_gap_nm_inv3` exported in `timeseries.csv`; 100% identical to native-only on intact 13-PF tubes), integrated directly into ChimeraX live analysis, static+ref comparison, Summary Card, Interfaces table, and 5 figures (`S1`–`T3`). [ILR definition](docs/CONTACT_RETENTION.md) · [Chinese technical manual](docs/SOFTWARE_ARCHITECTURE_ZH.md) |

---

## Installation

### UCSF ChimeraX Plugin (Active & Recommended)
Download `chimerax_mtgeom-0.6.5-py3-none-any.whl` from the [GitHub Releases](https://github.com/LAOYU-OF/mtgeom/releases) page (pure Python, self-contained — no external `mtgeom` or Python install needed!), then either:
- **Drag and drop** the `.whl` file directly into the UCSF ChimeraX window, **or**
- Run in the ChimeraX command line:
  ```text
  toolshed install "/path/to/chimerax_mtgeom-0.6.5-py3-none-any.whl" reinstall true
  ```
Then open **`Tools → Structure Analysis → mtgeom`** or run `mtgeom analyze #1`. See [`docs/CHIMERAX_GUIDE.md`](docs/CHIMERAX_GUIDE.md) for the complete GUI & command guide.

### Standalone Python Package & CLI (Temporarily Paused)
Standalone Python package & CLI updates and downloads are **temporarily paused / closed** while we focus exclusively on stabilizing and polishing the UCSF ChimeraX plugin. Previous Python wheel downloads have been removed from GitHub Releases and will be reconsidered in a future update.

---

## Quick Start

### 1. Run the Self-Contained Synthetic Demo (Zero External Data Needed)
```bash
python examples/run_synthetic_demo.py
```
This generates a synthetic 13-PF microtubule cracking trajectory, runs the full `mtgeom` pipeline, and outputs CSV/JSON tables, figures (`S1`, `S2`, `T1`, `T2`, `T3`), and ChimeraX 3D overlays under `demo_output/analysis/`.

### 2. Command-Line Usage (`mtgeom analyze`)

**Single static structure (pure geometry):**
```bash
mtgeom analyze structure.pdb --selection core --out results_static --plots --chimerax
```

**Static endpoint vs. user reference structure (`--ref`):**
```bash
mtgeom analyze final.pdb --ref initial.pdb --selection core --out results_vs_ref --plots --chimerax
```

**MD trajectory (`PDB + DCD`, explicit length unit required for `DCD`):**
```bash
mtgeom analyze topology.pdb \
    --traj production.dcd \
    --traj-length-unit A \
    --timeline timeline.tsv \
    --stride 5 \
    --selection core \
    --slice-mode local_ptf \
    --out results_traj \
    --plots \
    --chimerax
    # Optional: add `--ref-window START:END` ONLY for an unrestrained equilibrated baseline
    # (do NOT point `--ref-window` at position-restrained NVT/NPT phases)
```

### 3. Python API Usage
```python
from mtgeom.pipeline import analyze_static, analyze_trajectory

# Analyze a trajectory (ref_window=None default uses pure physical dual-threshold + persistence gating)
res = analyze_trajectory(
    "topology.pdb",
    "production.dcd",
    traj_length_unit="A",
    ref_window=None,  # Optional: pass (start_ns, end_ns) only for unrestrained equilibrium windows
    stride=5,
    selection_mode="core",
    slice_mode="local_ptf",
    out_dir="results_run1",
    make_plots=True,
    export_chimerax=True,
)
print(res.summary_dict["summary_card_final"])
```

---

## Documentation

| Document | Description |
|---|---|
| [**Complete User Tutorial (`docs/TUTORIAL.md`)**](docs/TUTORIAL.md) | Step-by-step workflows for static structures, `--ref` comparisons, MD trajectories, incomplete MTs, output schemas, figure interpretation, and FAQ. |
| [**UCSF ChimeraX Guide (`docs/CHIMERAX_GUIDE.md`)**](docs/CHIMERAX_GUIDE.md) | Plugin installation, interactive GUI walkthrough, live trajectory sync, `mtgeom analyze` command reference, and offline `.cxc`/`.bild` usage. |
| [**Metrics, Theory & Provenance (`docs/METRICS_AND_THEORY.md`)**](docs/METRICS_AND_THEORY.md) | Complete mathematical definitions (Stage 0, A–E metrics, PTF, curvature decoupling, AA/CG $Q$, dynamic graph $G(t)$, BH-FDR/BY event statistics) and T1/T2/T3 parameter provenance table. |
| [**中文说明 (`README_zh.md`)**](README_zh.md) | 完整中文简介、安装说明与快速上手指南。 |

---

## Repository Layout

```text
mtgeom/
├── src/mtgeom/                 # Core pure-NumPy/SciPy engine, CLI, plotting & ChimeraX exporter
│   ├── units.py                # Explicit unit enforcement & provenance (no silent DCD guessing)
│   ├── baselines.py            # User-reference-only baselines & AA_CA / CG_BB Q calibration
│   ├── io_readers.py           # Pure-Python PDB / mmCIF / GRO / DCD readers + XTC adapter
│   ├── topology.py             # Stage 0 Integrity Audit, anti-PCA-flip axis, Seam & vacancy bridging
│   ├── geometry.py             # A–E metrics, PTF cross-sections, curvature decoupling & Q bank
│   ├── graph.py                # Dynamic connectivity graph G(t) & fragment lifecycle tracker
│   ├── events.py               # Stationarity, ACF/tau_corr, block averaging & BH-FDR/BY events
│   ├── plotting.py             # 5 publication figures (S1, S2, T1, T2, T3)
│   ├── chimerax_export.py      # BILD geometry and CXC export with PF labels
│   ├── pipeline.py             # High-level static & trajectory orchestration + CSV/JSON output
│   ├── cli.py                  # `mtgeom analyze` command-line interface
│   └── synthetic.py            # Synthetic 13_3 microtubule generator for verification
├── chimerax_bundle/            # Self-contained UCSF ChimeraX 1.6+ / 1.10 plugin bundle
├── docs/                       # Tutorials, ChimeraX guide, mathematical definitions & provenance
├── examples/                   # Zero-dependency synthetic demo script
├── scripts/                    # ChimeraX wheel build helper (`build_chimerax_wheel.py`)
└── tests/                      # v6.1 synthetic acceptance test suite (`pytest`)
```

---

## License

Released under the [MIT License](LICENSE).
