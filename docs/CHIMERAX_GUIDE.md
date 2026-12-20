# UCSF ChimeraX Plugin Guide (`ChimeraX-mtgeom`, v0.6.4)

`ChimeraX-mtgeom` brings the full `mtgeom` v0.6.4 numerical engine directly into **UCSF ChimeraX (1.6+ / 1.10)** with an interactive side-pane GUI, live trajectory scrubbing sync, native `mtgeom analyze` / `mtgeom export` commands, and five toggleable 3D layers.

> **Note:** Standalone Python package & CLI updates and downloads are temporarily paused while development focuses on the UCSF ChimeraX plugin.

---

## 1. Installation

### For End Users (Single Self-Contained `.whl`, Zero External Dependencies)
The plugin wheel bundles the pure-Python `mtgeom` core and uses ChimeraX's built-in `numpy` and `scipy` — **no external Python environment is required**.

1. Download `chimerax_mtgeom-0.6.4-py3-none-any.whl` from the [GitHub Releases](https://github.com/LAOYU-OF/mtgeom/releases) page.
2. Open UCSF ChimeraX and either:
   - **Drag and drop** the `.whl` file directly into the ChimeraX window, **or**
   - Run in the ChimeraX command line:
     ```text
     toolshed install "/path/to/chimerax_mtgeom-0.6.4-py3-none-any.whl" reinstall true
     ```
3. Restart ChimeraX once after installation (or upgrade with `reinstall true`).

To uninstall later:
```text
toolshed uninstall ChimeraX-mtgeom
```

### For Developers (Building from Source)
Run the included sync & build script from the repository root:
```bash
# Windows example
python scripts/build_chimerax_wheel.py --chimerax "D:/ChimeraX 1.10/bin/ChimeraX-console.exe" --install

# macOS / Linux example
python scripts/build_chimerax_wheel.py --chimerax ChimeraX --install
```
This automatically copies `src/mtgeom/` into `chimerax_bundle/src/_mtgeom/`, builds the standalone wheel into `chimerax_bundle/dist/`, and installs it into your local ChimeraX.

---

## 2. Interactive Side-Pane GUI (`Tools → Structure Analysis → mtgeom`)

Open your microtubule structure or trajectory first:
- **Static structure**: `File → Open...` (`PDB` or `mmCIF`, all-atom `CA` or Martini `BB`).
- **MD trajectory**: Open the topology `PDB`, then load the `DCD` trajectory onto that model (`open traj.dcd structureModel #1`, or drag `traj.dcd` onto ChimeraX and associate it with `#1`).

Then open **`Tools → Structure Analysis → mtgeom`**.

### Panel Walkthrough

1. **`mtgeom Controls`**
   - **`Target MT` (`Refresh`)**: Automatically tracks all open `AtomicStructure` models (updates live whenever models are opened or closed).
   - **`Reference`**:
     - `Auto (Frame 1 if traj / Self)`: For trajectories (`> 1` frames), automatically uses **Frame 1** as the user reference baseline (enabling live `Q_lat`, `Max Δd`, `ILR`, and red crack links!). For single static models, runs pure geometry (`self_structure_only`).
     - Select another open model (e.g. `#2`) to compare two static structures (`#1` vs `#2`).
   - **`Slice`**: `local_ptf` (default, orthogonal to smooth local centerline — bend-safe) or `global_z`.
   - **`Atoms`**: `core` (default, tubulin structured core $\alpha$ 1–430 / $\beta$ 1–426) or `full` (all backbone atoms).
   - **`Q Cutoff`**: Independent cutoffs for **`CG_BB` (`1.10 nm`)** and **`AA_CA` (`0.80 nm`)**; `mtgeom` automatically picks the cutoff matching the model's resolution (default lateral separation `Q_lat < 0.10`, `Δd_perp >= 1.10 nm` [CG] / `1.00 nm` [AA]).
   - Click **`Analyze Current Frame`** to run the `mtgeom` engine on the displayed frame and update the five 3D layers attached to the target model.
   - **`Live Trajectory Sync`**: Check this box while viewing a trajectory — hooks ChimeraX's native `'changes'` (`'active_coordset changed'`) trigger with Frame-1 reference caching so scrubbing or playing the trajectory slider updates the 3D vectors, summary card, and tables smoothly in real time.
   - **`Export Full Trajectory (CSV + Plots)...`** opens an export dialog with auto-selected frame stride, auto-detected `continuous_timeline.tsv` / `frame_times.csv` / `timeline.tsv`, and an optional reference-window field (leave blank for default pure physical dual-threshold + persistence gating). Exports include Layer 1–3 CSV/JSON tables, `S1` and `S2` for the final analyzed frame, and `T1`, `T2`, and `T3` when at least two frames are analyzed. The dialog also offers plot language (`en`/`zh`), `pdf` or `svg` alongside `png`, and optional ChimeraX `.cxc`/`.bild` scripts.

2. **`3D Vector Layers & Views`**
   - **`MT_Axis`**: Blue central axis cylinder + plus-end cone arrow (+ golden whole-tube bending arrow when bent).
   - **`PF_Lines`**: Fitted protofilament lines color-coded by radial tilt (`Blue` = inward collapse, `Gray` = straight, `Red` = outward flaring).
   - The **`PF_Labels`** layer displays `PF01`–`PF13` on a complete 13-PF microtubule. Labels sit just beyond each plus end and use the same IDs as the table and CSV export. A gold ★ marks each side of the detected seam. Click `End-on Ring` to look down the tube axis. Use the checkbox to hide or show labels. To hide the atoms of structure #1 while keeping its child layers visible, use `hide #!1 atoms`.
   - **`Interface_Links`**: Connects exact 3D monomer centroids **only** for `warning` (amber) and `separated` (thick red) lateral pairs; intact interfaces stay hidden to keep the 3D scene uncluttered.
   - **`Reference_Overlay`**: Gray reference radius rings at minus/plus ends (hidden by default; check to visually compare flattening or radial shrinkage).
   - Quick camera buttons: `End-on Ring` (deterministic view down the MT axis with ★ Seam at 12 o'clock), `Side / Seam` (deterministic side view facing ★ Seam with +end up), and `Reset View`.

3. **`Whole-MT Summary Card`**
   Displays topology class, monomer/PF count, `Seam` ID, radius $R$ (vs. reference $R_0$), PTF flattening $e_{\max}$, axial ratio $\eta_{\max}$, bend radius $R_{\text{bend}}$, $\bar{Q}_{\text{lat}}$, $F_{\text{lat,sep}}$, whole-tube **Interface Loss Rate (`ILR`)** (relative to Frame 1 / reference for Martini CG models: `0%` baseline, `+` loss, `-` gain), and dynamic graph counts `N_det` (detached) & `abn` (lattice-attached abnormal). `RMSD_ref` is no longer shown in the GUI or `mtgeom analyze` log.

4. **`Protofilaments` & `Interfaces (Seam top)` Tables**
   - **`Protofilaments`**: Per-PF monomer count, radial tilt $\theta_{\text{rad}}$, tip flaring $\theta_{\text{tip}}$, and line RMSE.
   - **`Interfaces (Seam top)`**: Pins `★ Seam` at Row 1, showing per-interface **`ILR (%)`**, `Max Δd (nm)`, `Min Q`, and color-highlighted `WARNING` (amber) / `SEPARATED` (red) rows.

---

## 3. ChimeraX Command-Line Reference

```text
mtgeom analyze #1 [ref #2] [sliceMode local_ptf|global_z] [selection core|full] [cgCutoff 1.1] [aaCutoff 0.8] [render true|false]
mtgeom export  #1 outDir "/path/to/out" [stride 1] [refWindow START:END] [dtNs 0.1] [timeline "/path/timeline.tsv"] [lang en|zh] [vector pdf|svg]
```
*(Omit `refWindow` in `mtgeom export` to use the default pure physical dual-threshold + persistence gating; specify `refWindow` only for unrestrained equilibrated reference segments.)*

**Examples:**
```text
# Analyze active single structure or current trajectory frame
mtgeom analyze #1

# Compare deformed model #1 against reference model #2
mtgeom analyze #1 ref #2 selection core sliceMode local_ptf

# Jump to frame 2100 of a Martini trajectory and analyze with 1.1 nm cutoff
coordset #1 2100
mtgeom analyze #1 selection core cgCutoff 1.1
```

The target model contains an `mtgeom Overlay (<model name>)` group in the ChimeraX Model Panel. Expand it to toggle `MT_Axis`, `PF_Lines`, `Interface_Links`, `Reference_Overlay`, or `PF_Labels`.

---

## 4. Offline `.cxc` / `.bild` Export (From CLI)

Running `mtgeom analyze ... --chimerax` from the terminal exports `MT_Axis.bild`, `PF_Lines.bild`, `Interface_Links.bild`, `Reference_Overlay.bild`, and `visualize.cxc`. Open `visualize.cxc` in an empty ChimeraX session to load the layers, native `PF_Labels`, and the `view_ring`, `view_seam`, and `view_max_sep` presets. ChimeraX can open these exports without the mtgeom plugin. For trajectory exports, keep `overlay_frame.dcd` beside the script. It applies the last analyzed coordinates to the source topology before ChimeraX draws the overlays.

Exported figures (from `mtgeom export` or the GUI Export dialog) use the v0.6.4 five-figure layout: `S1` (local ILR + radial tilt), `S2` (orthogonal views + axial `Q`, no cyan boxes), `T1` (4 raw whole-tube panels with synced ILR + `T` dual axis and no RMSD), `T2` (single `RdBu_r` per-interface ILR heatmap centered at 0%, red = loss / blue = gain), and `T3` (plus-end flaring, radial shift, and final flaring bar chart).
