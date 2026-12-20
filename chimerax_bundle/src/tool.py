"""Interactive ChimeraX side-pane inspector for mtgeom.

Features:
- Automatic detection of both `AtomicStructure` and coarse-grained `Structure` (`atomic false`).
- Cached `Live Trajectory Sync` hooked to ChimeraX's native `'changes'` trigger (`'active_coordset changed'`).
- One-click `Export Full Trajectory (CSV + Plots)` dialog generating Layer 1-3 CSV/JSON + all figures.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import numpy as np

from ._mtgeom import __version__

try:
    from chimerax.core.tools import ToolInstance  # type: ignore
except ImportError:
    class ToolInstance:  # type: ignore
        def __init__(self, session, tool_name):
            self.session = session
            self.tool_name = tool_name


class MtgeomTool(ToolInstance):
    """Side-pane GUI tool for interactive microtubule geometry & trajectory analysis."""

    SESSION_ENDURING = False
    SESSION_SAVE = False

    def __init__(self, session, tool_name):
        super().__init__(session, tool_name)
        from chimerax.ui import MainToolWindow  # type: ignore
        from Qt.QtCore import Qt, QTimer  # type: ignore
        from Qt.QtGui import QColor  # type: ignore
        from Qt.QtWidgets import (  # type: ignore
            QApplication,
            QCheckBox,
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QDoubleSpinBox,
            QFileDialog,
            QFormLayout,
            QGroupBox,
            QGridLayout,
            QHBoxLayout,
            QHeaderView,
            QLabel,
            QLineEdit,
            QMessageBox,
            QProgressDialog,
            QPushButton,
            QSpinBox,
            QTableWidget,
            QTableWidgetItem,
            QTabWidget,
            QVBoxLayout,
            QWidget,
        )

        self._Qt = Qt
        self._QTimer = QTimer
        self._QColor = QColor
        self._QApplication = QApplication
        self._QTableWidgetItem = QTableWidgetItem
        self._QDialog = QDialog
        self._QDialogButtonBox = QDialogButtonBox
        self._QFileDialog = QFileDialog
        self._QFormLayout = QFormLayout
        self._QHBoxLayout = QHBoxLayout
        self._QLineEdit = QLineEdit
        self._QMessageBox = QMessageBox
        self._QProgressDialog = QProgressDialog
        self._QPushButton = QPushButton
        self._QSpinBox = QSpinBox
        self._QDoubleSpinBox = QDoubleSpinBox
        self._QComboBox = QComboBox
        self._QCheckBox = QCheckBox

        self._layer_models = {}
        self._last_result = None
        self._coordset_handler = None
        self._watched_model = None
        self._add_models_handler = None
        self._remove_models_handler = None
        self._sync_scheduled = False
        self._sync_busy = False

        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area
        root = QVBoxLayout()
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- Controls Group ---
        ctrl_box = QGroupBox(f"mtgeom v{__version__} Controls")
        form = QFormLayout()

        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_target_changed)
        refresh_btn = QPushButton("Refresh")
        refresh_btn.setMaximumWidth(70)
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(refresh_btn)
        form.addRow("Target MT:", model_row)

        self.ref_combo = QComboBox()
        form.addRow("Reference:", self.ref_combo)

        opts_row = QHBoxLayout()
        self.slice_combo = QComboBox()
        self.slice_combo.addItems(["local_ptf", "global_z"])
        self.sel_combo = QComboBox()
        self.sel_combo.addItems(["core", "full"])
        opts_row.addWidget(QLabel("Slice:"))
        opts_row.addWidget(self.slice_combo)
        opts_row.addWidget(QLabel("Atoms:"))
        opts_row.addWidget(self.sel_combo)
        form.addRow("Options:", opts_row)

        cut_row = QHBoxLayout()
        self.cg_spin = QDoubleSpinBox()
        self.cg_spin.setRange(0.50, 2.00)
        self.cg_spin.setSingleStep(0.05)
        self.cg_spin.setValue(1.10)
        self.cg_spin.setSuffix(" nm")
        self.aa_spin = QDoubleSpinBox()
        self.aa_spin.setRange(0.40, 1.50)
        self.aa_spin.setSingleStep(0.05)
        self.aa_spin.setValue(0.80)
        self.aa_spin.setSuffix(" nm")
        cut_row.addWidget(QLabel("CG_BB:"))
        cut_row.addWidget(self.cg_spin)
        cut_row.addWidget(QLabel("AA_CA:"))
        cut_row.addWidget(self.aa_spin)
        form.addRow("Q Cutoff:", cut_row)

        act_row = QHBoxLayout()
        self.run_btn = QPushButton("Analyze Current Frame")
        self.run_btn.clicked.connect(self._on_run)
        self.live_cb = QCheckBox("Live Trajectory Sync")
        self.live_cb.setToolTip("Automatically update 3D overlays and metrics when scrubbing/playing trajectory frames.")
        self.live_cb.toggled.connect(self._on_live_toggled)
        act_row.addWidget(self.run_btn, 1)
        act_row.addWidget(self.live_cb)
        form.addRow(act_row)

        self.export_btn = QPushButton("Export Full Trajectory (CSV + Plots)...")
        self.export_btn.setToolTip(
            "Export CSV/JSON tables and S1/S2 figures for the final analyzed frame. "
            "T1/T2/T3 are also generated when two or more frames are analyzed. "
            "Figures include PNG and PDF or SVG. ChimeraX scripts are optional."
        )
        self.export_btn.clicked.connect(self._on_export_dialog)
        form.addRow(self.export_btn)

        ctrl_box.setLayout(form)
        root.addWidget(ctrl_box)

        # --- 3D Layers & Camera Presets ---
        vis_box = QGroupBox("3D Vector Layers && Views")
        vis_v = QVBoxLayout()
        layer_grid = QGridLayout()
        self.layer_cbs = {}
        for idx, (lname, default_on) in enumerate((
            ("MT_Axis", True),
            ("PF_Lines", True),
            ("PF_Labels", True),
            ("Interface_Links", True),
            ("Reference_Overlay", False),
        )):
            cb = QCheckBox(lname)
            cb.setChecked(default_on)
            cb.toggled.connect(lambda checked, name=lname: self._toggle_layer(name, checked))
            self.layer_cbs[lname] = cb
            layer_grid.addWidget(cb, idx // 3, idx % 3)
        vis_v.addLayout(layer_grid)

        cam_row = QHBoxLayout()
        btn_ring = QPushButton("End-on Ring")
        btn_ring.clicked.connect(lambda: self._set_view("ring"))
        btn_side = QPushButton("Side / Seam")
        btn_side.clicked.connect(lambda: self._set_view("side"))
        btn_fit = QPushButton("Reset View")
        btn_fit.clicked.connect(lambda: self._set_view("fit"))
        cam_row.addWidget(btn_ring)
        cam_row.addWidget(btn_side)
        cam_row.addWidget(btn_fit)
        vis_v.addLayout(cam_row)
        vis_box.setLayout(vis_v)
        root.addWidget(vis_box)

        # --- Whole-MT Summary Card ---
        sum_box = QGroupBox("Whole-MT Summary Card")
        sum_v = QVBoxLayout()
        self.summary_label = QLabel("Open a microtubule PDB/CIF (or PDB + DCD trajectory) and click Analyze.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        sum_v.addWidget(self.summary_label)
        sum_box.setLayout(sum_v)
        root.addWidget(sum_box)

        # --- Tabbed Tables (Protofilaments & Interfaces) ---
        tabs = QTabWidget()
        self.pf_table = QTableWidget(0, 5)
        self.pf_table.setHorizontalHeaderLabels(["PF", "n_mon", "θ_rad (°)", "θ_tip (°)", "RMSE (nm)"])
        self.pf_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tabs.addTab(self.pf_table, "Protofilaments")

        self.ifc_table = QTableWidget(0, 6)
        self.ifc_table.setHorizontalHeaderLabels(["Interface", "Kind", "ILR (%)", "Max Δd (nm)", "Min Q", "Status"])
        self.ifc_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tabs.addTab(self.ifc_table, "Interfaces (Seam top)")
        root.addWidget(tabs, 1)

        widget = QWidget()
        widget.setLayout(root)
        parent_layout = QVBoxLayout()
        parent_layout.setContentsMargins(0, 0, 0, 0)
        parent_layout.addWidget(widget)
        parent.setLayout(parent_layout)

        self._refresh_models()
        self._attach_session_triggers()
        self.tool_window.manage("side")

    def _is_model_alive(self, m) -> bool:
        if m is None:
            return False
        try:
            return not bool(m.deleted)
        except Exception:
            return False

    def _get_atomic_models(self):
        from chimerax.atomic import Structure  # type: ignore
        from chimerax.markers import MarkerSet  # type: ignore

        return [
            m for m in self.session.models.list(type=Structure)
            if self._is_model_alive(m) and not isinstance(m, MarkerSet)
        ]

    def _resolve_model(self, model_id):
        if model_id is None:
            return None
        for m in self._get_atomic_models():
            if m.id == model_id:
                return m
        return None

    def _attach_session_triggers(self):
        try:
            self._add_models_handler = self.session.triggers.add_handler(
                "add models", self._on_models_changed
            )
            self._remove_models_handler = self.session.triggers.add_handler(
                "remove models", self._on_models_changed
            )
        except Exception:
            pass

    def _on_models_changed(self, _trigger_name, models):
        from chimerax.atomic import Structure  # type: ignore
        from chimerax.markers import MarkerSet  # type: ignore

        if any(isinstance(m, Structure) and not isinstance(m, MarkerSet) for m in (models or ())):
            self._refresh_models()

    def _on_target_changed(self, _idx: int):
        if self.live_cb.isChecked():
            self._on_live_toggled(True)

    def _refresh_models(self):
        prev_target_id = self.model_combo.currentData()
        prev_ref_id = self.ref_combo.currentData()

        models = self._get_atomic_models()
        self.model_combo.blockSignals(True)
        self.ref_combo.blockSignals(True)
        self.model_combo.clear()
        self.ref_combo.clear()
        self.ref_combo.addItem("Auto (Frame 1 if traj / Self)", None)
        for m in models:
            label = f"#{m.id_string} {m.name}"
            if getattr(m, "num_coordsets", 1) > 1:
                label += f" [{m.num_coordsets} frames]"
            # Store plain tuple `m.id` (never raw C++ Structure pointer) to prevent stale _c_pointer_ref errors
            self.model_combo.addItem(label, tuple(m.id))
            self.ref_combo.addItem(label, tuple(m.id))

        if prev_target_id is not None:
            idx = self.model_combo.findData(prev_target_id)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        if prev_ref_id is not None:
            idx = self.ref_combo.findData(prev_ref_id)
            if idx >= 0:
                self.ref_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)
        self.ref_combo.blockSignals(False)

        if self._watched_model is not None and not self._is_model_alive(self._watched_model):
            self._detach_coordset_handler()
            if self.live_cb.isChecked():
                self._on_live_toggled(True)

    def _toggle_layer(self, layer_name: str, visible: bool):
        lm = self._layer_models.get(layer_name)
        if self._is_model_alive(lm):
            lm.display = bool(visible)

    def _set_view(self, mode: str):
        from chimerax.core.commands import run  # type: ignore

        if mode == "fit":
            run(self.session, "view")
            return

        if self._last_result is not None and mode in ("ring", "side"):
            from chimerax.geometry import orthonormal_frame  # type: ignore

            anchor_model = self._resolve_model(self.model_combo.currentData())
            if not self._is_model_alive(anchor_model):
                anchor_model = self._layer_models.get("PF_Labels")
            if self._is_model_alive(anchor_model):
                fr = self._last_result.frame_results[-1]
                topo = self._last_result.topology
                axis = np.asarray(fr.axis_unit, dtype=np.float64)
                axis /= np.linalg.norm(axis) + 1e-12
                e1 = np.asarray(fr.basis_e1, dtype=np.float64) if fr.basis_e1 is not None else np.asarray(topo.basis_e1, dtype=np.float64)
                e2 = np.asarray(fr.basis_e2, dtype=np.float64) if fr.basis_e2 is not None else np.asarray(topo.basis_e2, dtype=np.float64)
                ref_seam_az = getattr(topo, "ref_seam_azimuth_rad", None)
                if ref_seam_az is not None:
                    u_front = np.cos(float(ref_seam_az)) * e1 + np.sin(float(ref_seam_az)) * e2
                else:
                    u_front = e1.copy()
                u_front -= np.dot(u_front, axis) * axis
                u_front /= np.linalg.norm(u_front) + 1e-12

                scene_pos = anchor_model.scene_position
                scene_axis = scene_pos.transform_vector(axis)
                scene_front = scene_pos.transform_vector(u_front)
                view = self.session.main_view
                origin = view.camera.position.origin()
                if mode == "ring":
                    view.camera.position = orthonormal_frame(scene_axis, ydir=scene_front, origin=origin)
                else:
                    view.camera.position = orthonormal_frame(scene_front, ydir=scene_axis, origin=origin)
                run(self.session, "view")
                return

        if mode == "ring":
            run(self.session, "view")
        elif mode == "side":
            run(self.session, "turn x 90; view")

    def _detach_coordset_handler(self):
        if self._watched_model is not None and self._coordset_handler is not None:
            try:
                if self._is_model_alive(self._watched_model):
                    self._watched_model.triggers.remove_handler(self._coordset_handler)
            except Exception:
                pass
        self._watched_model = None
        self._coordset_handler = None
        self._sync_scheduled = False

    def _on_structure_changes(self, _trigger_name, change_info):
        """Native ChimeraX 1.10 Structure `'changes'` handler matching `coordset_gui.py`."""
        try:
            _s, changes = change_info
            reasons = changes.structure_reasons()
        except Exception:
            return
        if "active_coordset changed" not in reasons:
            return
        if not self._sync_scheduled:
            self._sync_scheduled = True
            self._QTimer.singleShot(0, self._flush_live_sync)

    def _flush_live_sync(self):
        self._sync_scheduled = False
        if self._sync_busy or not self.live_cb.isChecked():
            return
        self._sync_busy = True
        try:
            self._on_run()
        finally:
            self._sync_busy = False

    def _on_live_toggled(self, checked: bool):
        self._detach_coordset_handler()
        if not checked:
            return
        model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self._refresh_models()
            model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            return
        try:
            # Official ChimeraX 1.10 Structure trigger for trajectory frame changes
            self._coordset_handler = model.triggers.add_handler(
                "changes", self._on_structure_changes
            )
            self._watched_model = model
            # Immediately analyze & warm the Frame-1 reference cache
            self._on_run()
        except Exception as exc:
            self.session.logger.warning(f"[mtgeom] Could not attach Live Trajectory Sync: {exc}")

    def _on_run(self):
        from .cmd import run_analysis_on_chimerax_model

        model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self._refresh_models()
            model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self.summary_label.setText("No microtubule Structure open. Open a PDB/CIF (or trajectory) first.")
            return

        ref_model = self._resolve_model(self.ref_combo.currentData())
        try:
            res, _group, layers = run_analysis_on_chimerax_model(
                self.session,
                model,
                ref_model=ref_model,
                selection_mode=self.sel_combo.currentText(),
                slice_mode=self.slice_combo.currentText(),
                cg_cutoff=float(self.cg_spin.value()),
                aa_cutoff=float(self.aa_spin.value()),
                render=True,
                show_ref_layer=self.layer_cbs["Reference_Overlay"].isChecked(),
                use_cache=True,
            )
            self._last_result = res
            self._layer_models = layers
            for lname, cb in self.layer_cbs.items():
                self._toggle_layer(lname, cb.isChecked())
            self._populate_ui(model, res)
        except Exception as exc:
            self.summary_label.setText(f"Error: {exc}")
            self.session.logger.error(f"[mtgeom] Analysis failed: {exc}")

    def _on_export_dialog(self):
        """Open export settings dialog and export full trajectory CSV/JSON + publication plots."""
        from .cmd import ExportCancelledError, export_chimerax_full_trajectory

        model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self._refresh_models()
            model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self._QMessageBox.warning(
                self.tool_window.ui_area,
                "mtgeom Export",
                "No microtubule Structure is currently open.",
            )
            return

        num_cs = int(getattr(model, "num_coordsets", 1))
        src_file = getattr(model, "filename", None)
        base_dir = Path(src_file).parent if src_file else Path.home()
        safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", Path(model.name).stem).strip(" ._") or "microtubule"
        default_out = base_dir / f"mtgeom_export_{safe_stem}"

        detected_tl = ""
        if src_file:
            for filename in ("continuous_timeline.tsv", "frame_times.csv", "timeline.tsv"):
                candidate = base_dir / filename
                if candidate.is_file():
                    detected_tl = str(candidate)
                    break

        dlg = self._QDialog(self.tool_window.ui_area)
        dlg.setWindowTitle(f"Export Full Analysis — {model.name} ({num_cs} frame{'s' if num_cs > 1 else ''})")
        dlg.setMinimumWidth(460)
        form = self._QFormLayout(dlg)

        out_row = self._QHBoxLayout()
        out_edit = self._QLineEdit(str(default_out))
        browse_out = self._QPushButton("Browse...")
        browse_out.clicked.connect(
            lambda: self._pick_dir(dlg, out_edit)
        )
        out_row.addWidget(out_edit, 1)
        out_row.addWidget(browse_out)
        form.addRow("Output Folder:", out_row)

        stride_spin = self._QSpinBox()
        stride_spin.setRange(1, max(1, num_cs))
        default_stride = 1 if num_cs <= 60 else (5 if num_cs <= 300 else (10 if num_cs <= 1500 else 20))
        stride_spin.setValue(default_stride)
        stride_spin.setEnabled(num_cs > 1)
        form.addRow("Frame Stride:", stride_spin)

        rw_edit = self._QLineEdit("")
        rw_edit.setPlaceholderText("Optional start:end in ns (blank = pure physical gating)")
        rw_edit.setEnabled(num_cs > 1)
        form.addRow("Ref Window (ns):", rw_edit)

        dt_spin = self._QDoubleSpinBox()
        dt_spin.setDecimals(4)
        dt_spin.setRange(0.0001, 100.0)
        dt_spin.setValue(0.1)
        dt_spin.setSuffix(" ns/frame")
        dt_spin.setEnabled(num_cs > 1)
        form.addRow("Fallback dt:", dt_spin)

        tl_row = self._QHBoxLayout()
        tl_edit = self._QLineEdit(detected_tl)
        tl_edit.setPlaceholderText("Optional TSV/CSV frame timeline")
        tl_edit.setEnabled(num_cs > 1)
        browse_tl = self._QPushButton("Browse...")
        browse_tl.setEnabled(num_cs > 1)
        browse_tl.clicked.connect(lambda: self._pick_file(dlg, tl_edit))
        tl_row.addWidget(tl_edit, 1)
        tl_row.addWidget(browse_tl)
        form.addRow("Timeline File:", tl_row)

        lang_combo = self._QComboBox()
        lang_combo.addItems(["en", "zh"])
        form.addRow("Plot Language:", lang_combo)

        vec_combo = self._QComboBox()
        vec_combo.addItems(["pdf", "svg"])
        form.addRow("Vector Format:", vec_combo)

        cx_cb = self._QCheckBox("Also export offline ChimeraX .cxc / .bild scripts")
        cx_cb.setChecked(True)
        form.addRow(cx_cb)

        buttons = self._QDialogButtonBox(
            self._QDialogButtonBox.Ok | self._QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        if dlg.exec() != self._QDialog.Accepted:
            return

        out_text = out_edit.text().strip()
        if not out_text:
            self._QMessageBox.warning(
                self.tool_window.ui_area,
                "mtgeom Export",
                "Please choose a non-empty output folder.",
            )
            return
        out_path = Path(out_text)

        ref_model = self._resolve_model(self.ref_combo.currentData())
        rw_text = rw_edit.text().strip() or None
        tl_text = tl_edit.text().strip() or None

        prog = self._QProgressDialog(
            f"Running mtgeom v{__version__} export...", "Cancel", 0, 100, self.tool_window.ui_area
        )
        prog.setWindowTitle("mtgeom Export")
        prog.setWindowModality(self._Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)
        self._QApplication.processEvents()

        def _cb(step: int, total: int, msg: str) -> bool:
            pct = int(100 * step / max(1, total))
            prog.setLabelText(msg)
            prog.setValue(min(99, pct))
            self._QApplication.processEvents()
            return not prog.wasCanceled()

        try:
            res, files = export_chimerax_full_trajectory(
                self.session,
                model,
                out_path,
                ref_model=ref_model,
                selection_mode=self.sel_combo.currentText(),
                slice_mode=self.slice_combo.currentText(),
                cg_cutoff=float(self.cg_spin.value()),
                aa_cutoff=float(self.aa_spin.value()),
                stride=int(stride_spin.value()),
                ref_window=rw_text,
                dt_ns_fallback=float(dt_spin.value()),
                timeline_path=tl_text,
                make_plots=True,
                export_chimerax=cx_cb.isChecked(),
                lang=lang_combo.currentText(),
                vector_fmt=vec_combo.currentText(),
                progress_cb=_cb,
            )
            prog.setValue(100)
            prog.close()

            n_fig = sum(1 for k in files if k.startswith("fig_"))
            msg_box = self._QMessageBox(self.tool_window.ui_area)
            msg_box.setIcon(self._QMessageBox.Information)
            msg_box.setWindowTitle("mtgeom Export Complete")
            msg_box.setText(
                f"Exported {len(res.frame_results)} analyzed frame(s), "
                f"{len(res.lateral_events)} lateral event(s), "
                f"and {n_fig} figure file(s).\n\nOutput folder:\n{out_path}"
            )
            open_btn = msg_box.addButton("Open Output Folder", self._QMessageBox.ActionRole)
            msg_box.addButton(self._QMessageBox.Ok)
            msg_box.exec()
            if msg_box.clickedButton() == open_btn:
                self._open_folder(out_path)
        except ExportCancelledError:
            prog.close()
        except Exception as exc:
            prog.close()
            self._QMessageBox.critical(
                self.tool_window.ui_area,
                "mtgeom Export Failed",
                f"Export failed:\n{exc}",
            )
            self.session.logger.error(f"[mtgeom] Export failed: {exc}")

    def _pick_dir(self, parent_dlg, line_edit):
        chosen = self._QFileDialog.getExistingDirectory(parent_dlg, "Select Output Folder", line_edit.text())
        if chosen:
            line_edit.setText(chosen)

    def _pick_file(self, parent_dlg, line_edit):
        chosen, _ = self._QFileDialog.getOpenFileName(
            parent_dlg, "Select Timeline TSV/CSV", line_edit.text(), "Timeline (*.tsv *.csv *.txt);;All Files (*)"
        )
        if chosen:
            line_edit.setText(chosen)

    @staticmethod
    def _open_folder(path: Path):
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                import subprocess
                subprocess.Popen(["open", str(path)])
            else:
                import subprocess
                subprocess.Popen(["xdg-open", str(path)])
        except Exception:
            pass

    def _populate_ui(self, model, res):
        from .cmd import format_metric

        rep = res.topology.integrity_report
        fr = res.frame_results[0]
        sc = res.summary_dict["summary_card_final"]
        frame_txt = ""
        if getattr(model, "num_coordsets", 1) > 1:
            frame_txt = f" | Frame {model.active_coordset_id}/{model.num_coordsets}"
        q_val = sc.get("Q_lat_mean")
        q_txt = f"{q_val:.3f}" if (q_val is not None and np.isfinite(q_val)) else "N/A"
        ilr_val = sc.get("ILR_pct")
        if ilr_val is not None and np.isfinite(ilr_val):
            ilr_txt = "0.0%" if abs(ilr_val) < 0.05 else f"{ilr_val:+.1f}%"
        else:
            ilr_txt = "N/A"
        rbend = sc.get("bend_radius_nm")
        bend_txt = f"{rbend:.0f} nm" if (rbend is not None and np.isfinite(rbend) and rbend < 1e4) else "Straight"
        self.summary_label.setText(
            f"<b>{model.name}</b> ({res.structure.resolution}, {res.structure.selection_mode}){frame_txt}<br>"
            f"Topology: <b>{rep.topology_class}</b> ({rep.n_monomers_total} mon, {rep.n_protofilaments} PFs) | "
            f"Seam: <b>{rep.seam_interface_id}</b><br>"
            f"R = <b>{format_metric(sc.get('radius_mean_nm'), '.2f')} nm</b> (Ref {format_metric(res.user_baseline.radius_nm, '.2f')}) | "
            f"e_max = <b>{format_metric(sc.get('e_memet_max'), '.3f')}</b> | "
            f"η_max = <b>{format_metric(sc.get('eta_max'), '.2f')}</b> | "
            f"R_bend = <b>{bend_txt}</b><br>"
            f"Q_lat = <b>{q_txt}</b> | F_sep = <b>{format_metric(sc.get('F_lat_sep'), '.1%')}</b> | "
            f"ILR = <b>{ilr_txt}</b> | "
            f"N_det = <b>{sc.get('N_detached', 0)}</b> (abn={sc.get('N_lattice_attached_abnormal', 0)})"
        )

        # Populate PF table
        pms = sorted(fr.pf_metrics, key=lambda x: x["pf_id"])
        self.pf_table.setRowCount(len(pms))
        for r, pm in enumerate(pms):
            vals = [
                f"PF{pm['pf_id']:02d}",
                str(pm["n_monomers"]),
                format_metric(pm.get("theta_rad_deg"), "+.2f"),
                format_metric(pm.get("theta_tip_deg"), "+.2f"),
                format_metric(pm.get("line_rmse_nm"), ".3f"),
            ]
            for c, txt in enumerate(vals):
                item = self._QTableWidgetItem(txt)
                item.setTextAlignment(self._Qt.AlignCenter)
                self.pf_table.setItem(r, c, item)

        # Populate Interface table (Seam first!)
        seam_id = rep.seam_interface_id
        ifcs = sorted(
            fr.interface_metrics,
            key=lambda x: (0 if x["interface_id"] == seam_id else 1, x["pf_i"]),
        )
        self.ifc_table.setRowCount(len(ifcs))
        for r, im in enumerate(ifcs):
            is_seam = im["interface_id"] == seam_id
            label = f"★ {im['interface_id']}" if is_seam else im["interface_id"]
            ilr_e = im.get("ILR_pct")
            if ilr_e is not None and np.isfinite(ilr_e) and abs(ilr_e) < 0.05:
                ilr_e_txt = "0.0"
            else:
                ilr_e_txt = format_metric(ilr_e, "+.1f")
            dd_max = im.get("delta_d_perp_max_nm")
            q_min = im.get("Q_lat_min")
            states = [p["state"] for p in im["pairs"]]
            if "separated" in states:
                status = "SEPARATED"
                bg = self._QColor(255, 205, 205)
            elif "warning" in states:
                status = "WARNING"
                bg = self._QColor(255, 238, 195)
            elif im["kind"] == "open_boundary":
                status = "OPEN"
                bg = self._QColor(230, 230, 230)
            else:
                status = "intact"
                bg = None
            vals = [
                label,
                im["lattice_kind"],
                ilr_e_txt,
                format_metric(dd_max, "+.2f"),
                format_metric(q_min, ".3f"),
                status,
            ]
            for c, txt in enumerate(vals):
                item = self._QTableWidgetItem(txt)
                item.setTextAlignment(self._Qt.AlignCenter)
                if bg is not None:
                    item.setBackground(bg)
                self.ifc_table.setItem(r, c, item)

    def delete(self):
        self._detach_coordset_handler()
        for h in (self._add_models_handler, self._remove_models_handler):
            if h is not None:
                try:
                    self.session.triggers.remove_handler(h)
                except Exception:
                    pass
        self._add_models_handler = None
        self._remove_models_handler = None
        super().delete()
