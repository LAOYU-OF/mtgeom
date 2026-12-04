# `mtgeom` — Microtubule 3D Geometry, Integrity & Instability Analysis (v0.6.2)

[English](README.md) | [简体中文](README_zh.md)

**`mtgeom`** is a biophysically grounded Python package, command-line tool, and **UCSF ChimeraX plugin** for quantitative 3D analysis of microtubule (MT) protofilament geometry, structural integrity, and disassembly dynamics.

It natively supports **static structures** (`PDB`, `mmCIF`, `GRO`) and **MD trajectories** (`DCD`, `XTC`), works seamlessly across **all-atom (`CA`)** and **Martini coarse-grained (`BB`)** representations, and handles **both intact 13-protofilament microtubules and incomplete lattices** (missing protofilaments, internal monomer vacancies, partial arcs `< 180°`, and tapered ends).

---

## Key Capabilities (v0.6.2)

| Capability | Design & Biophysical Rationale |
|---|---|
| **Stage 0 Topology & Integrity Audit** | Anti-PCA-flip consensus axis (safe for short tubes $L < \sqrt{6}R$), robust circle fit (with soft radius prior only for `< 180°` partial arcs), internal-vacancy fragment bridging, automatic `Seam` vs `B-lattice` identification, and explicit `open_boundary` tracking. |
| **Local Parallel Transport Frame (PTF) Cross-Sections** | Fits a smooth centerline $\mathbf{C}(s)$ and slices protofilaments strictly orthogonal to the local tangent $\mathbf{T}(s)$ via a Bishop Parallel Transport Frame — **eliminating bend-induced false ovalization** (`local_ptf` default + `global_z` fast mode). |
| **Opposite-PF Curvature Decoupling** | Huber vector decomposition $\vec{\kappa}_i = \vec{\kappa}_{\text{shaft}} + \kappa_{\text{sym}}\hat{e}_{r,i} + \vec{\varepsilon}_i$ separates whole-tube banana bending from symmetric outward splay and unilateral local flaring. |
| **Independent `AA_CA` & `CG_BB` Native Contact $Q$** | Best–Hummer–Eaton continuous $Q(t)$ with resolution-specific defaults (**`AA_CA = 0.80 nm`**, **`CG_BB = 1.10 nm`**), outputting raw $Q$, $\Delta Q$, and equilibrium-standardized $Z_Q$ with full provenance metadata. |
| **Strict Length-Unit Enforcement** | `PDB`/`mmCIF` default to `Å`, `GRO`/`XTC` default to `nm`; **`DCD` has no silent default** and requires explicit `--traj-length-unit A|nm` (preventing silent $10\times$ scaling errors). |
| **Dynamic Connectivity Graph $G(t)=(V,E(t))$** | Distinguishes local interface opening (`N_lattice_attached_abnormal`) from true detachment from the anchored main lattice (`N_detached`, `N_detached_monomer`, `N_detached_dimer`, `N_detached_oligomer`, plus fragment lifecycle tracking). |
| **Autocorrelation-Aware Event Statistics** | Reference-window stationarity diagnostics, Geyer initial-positive-sequence ACF / $\tau_{\text{corr}}$ block averaging, explicit testing-family Benjamini–Hochberg FDR ($q < 0.05$) + conservative Benjamini–Yekutieli ($q_{\text{BY}}$), persistence gating, and $t_{\text{onset}}$ confidence intervals. |
| **User-Reference-Only Baseline Policy** | Never imposes hardcoded personal models or synthetic ideal lattices. Baselines are extracted strictly from the user's `--ref` structure, trajectory reference frame/window, or standalone `self_structure_only` pure geometry, with 11-field metadata provenance. |
| **6 Publication Figures + ChimeraX 3D Plugin** | Exports `S1`, `S2`, `T1`, `T2`, `T3`, `C1` (`300 DPI PNG` + editable vector `PDF`, `Seam` always pinned at top/12 o'clock) plus an interactive **UCSF ChimeraX 1.6+ / 1.10 plugin** with live trajectory sync and five toggleable 3D layers, including PF labels. |

---

## Installation

### Option A: UCSF ChimeraX Plugin (Recommended for Interactive 3D Inspection)
Download `chimerax_mtgeom-0.6.2-py3-none-any.whl` from the [GitHub Releases](https://github.com/LAOYU-OF/mtgeom/releases) page (pure Python, self-contained — no external `mtgeom` install needed!), then either:
- **Drag and drop** the `.whl` file directly into the UCSF ChimeraX window, **or**
- Run in the ChimeraX command line:
  ```text
  toolshed install "/path/to/chimerax_mtgeom-0.6.2-py3-none-any.whl"
  ```
Then open **`Tools → Structure Analysis → mtgeom`** or run `mtgeom analyze #1`. See [`docs/CHIMERAX_GUIDE.md`](docs/CHIMERAX_GUIDE.md) for the complete GUI & command guide.

### Option B: Python Package & CLI (`pip`)
Requires Python `>= 3.10`, `numpy`, `scipy`, and `matplotlib` (no MDAnalysis/MDTraj required for `PDB`, `mmCIF`, `GRO`, and `DCD`; optional `mdtraj`/`MDAnalysis` enables `XTC`/`TRR`).

```bash
git clone https://github.com/LAOYU-OF/mtgeom.git
cd mtgeom
pip install -e .
```

Verify installation with the built-in synthetic acceptance test suite (`7/7` tests):
```bash
pytest -v tests/test_v61_acceptance.py
```

---

## Quick Start

### 1. Run the Self-Contained Synthetic Demo (Zero External Data Needed)
```bash
python examples/run_synthetic_demo.py
```
This generates a synthetic 13-PF microtubule cracking trajectory, runs the full v6.1 pipeline, and outputs CSV/JSON tables, figures (`S1`, `S2`, `T1`, `T2`, `T3`), and ChimeraX 3D overlays under `demo_output/analysis/`.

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
    --ref-window 0:5 \
    --stride 5 \
    --selection core \
    --slice-mode local_ptf \
    --out results_traj \
    --plots \
    --chimerax
```

### 3. Python API Usage
```python
from mtgeom.pipeline import analyze_static, analyze_trajectory
from mtgeom.plotting import plot_c1_multi_run_comparison

# Analyze a trajectory
res = analyze_trajectory(
    "topology.pdb",
    "production.dcd",
    traj_length_unit="A",
    ref_window=(0.0, 5.0),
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
| [**Complete User Tutorial (`docs/TUTORIAL.md`)**](docs/TUTORIAL.md) | Step-by-step workflows for static structures, `--ref` comparisons, MD trajectories, incomplete MTs, multi-run comparison, output schemas, figure interpretation, and FAQ. |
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
│   ├── plotting.py             # 6 publication figures (S1, S2, T1, T2, T3, C1)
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
