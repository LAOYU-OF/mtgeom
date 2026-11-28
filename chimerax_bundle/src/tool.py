"""Interactive ChimeraX 1.10 Side-Pane Inspector for `mtgeom` v6.1."""

from __future__ import annotations

import numpy as np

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
        from Qt.QtCore import Qt  # type: ignore
        from Qt.QtGui import QColor  # type: ignore
        from Qt.QtWidgets import (  # type: ignore
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFormLayout,
            QGroupBox,
            QHBoxLayout,
            QHeaderView,
            QLabel,
            QPushButton,
            QTableWidget,
            QTableWidgetItem,
            QTabWidget,
            QVBoxLayout,
            QWidget,
        )

        self._QColor = QColor
        self._QTableWidgetItem = QTableWidgetItem
        self._Qt = Qt
        self._layer_models = {}
        self._last_result = None
        self._coordset_handler = None
        self._watched_model = None
        self._add_models_handler = None
        self._remove_models_handler = None

        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area
        root = QVBoxLayout()
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # --- Controls Group ---
        ctrl_box = QGroupBox("mtgeom v6.1 Controls")
        form = QFormLayout()

        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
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
        self.live_cb.toggled.connect(self._on_live_toggled)
        act_row.addWidget(self.run_btn, 1)
        act_row.addWidget(self.live_cb)
        form.addRow(act_row)

        ctrl_box.setLayout(form)
        root.addWidget(ctrl_box)

        # --- 3D Layers & Camera Presets ---
        vis_box = QGroupBox("3D Vector Layers && Views")
        vis_v = QVBoxLayout()
        cb_row = QHBoxLayout()
        self.layer_cbs = {}
        for lname, default_on in (
            ("MT_Axis", True),
            ("PF_Lines", True),
            ("Interface_Links", True),
            ("Reference_Overlay", False),
        ):
            cb = QCheckBox(lname)
            cb.setChecked(default_on)
            cb.toggled.connect(lambda checked, name=lname: self._toggle_layer(name, checked))
            self.layer_cbs[lname] = cb
            cb_row.addWidget(cb)
        vis_v.addLayout(cb_row)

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

        self.ifc_table = QTableWidget(0, 5)
        self.ifc_table.setHorizontalHeaderLabels(["Interface", "Kind", "Max Δd (nm)", "Min Q", "Status"])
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
        from chimerax.atomic import AtomicStructure  # type: ignore

        return [m for m in self.session.models.list(type=AtomicStructure) if self._is_model_alive(m)]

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
        from chimerax.atomic import AtomicStructure  # type: ignore

        if any(isinstance(m, AtomicStructure) for m in (models or ())):
            self._refresh_models()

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
            # Store plain tuple `m.id` (never raw C++ AtomicStructure pointer) to prevent stale _c_pointer_ref errors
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
        elif mode == "ring":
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

    def _on_live_toggled(self, checked: bool):
        self._detach_coordset_handler()
        if not checked:
            return
        model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            return
        try:
            self._coordset_handler = model.triggers.add_handler(
                "coordset changed", lambda _name, _data: self._on_run()
            )
            self._watched_model = model
        except Exception as exc:
            self.session.logger.warning(f"[mtgeom] Could not attach coordset trigger: {exc}")

    def _on_run(self):
        from .cmd import run_analysis_on_chimerax_model

        model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self._refresh_models()
            model = self._resolve_model(self.model_combo.currentData())
        if model is None:
            self.summary_label.setText("No AtomicStructure open. Open a microtubule PDB/CIF first.")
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
            )
            self._last_result = res
            self._layer_models = layers
            for lname, cb in self.layer_cbs.items():
                self._toggle_layer(lname, cb.isChecked())
            self._populate_ui(model, res)
        except Exception as exc:
            self.summary_label.setText(f"Error: {exc}")
            self.session.logger.error(f"[mtgeom] Analysis failed: {exc}")

    def _populate_ui(self, model, res):
        rep = res.topology.integrity_report
        fr = res.frame_results[0]
        sc = res.summary_dict["summary_card_final"]
        frame_txt = ""
        if getattr(model, "num_coordsets", 1) > 1:
            frame_txt = f" | Frame {model.active_coordset_id}/{model.num_coordsets}"
        q_txt = f"{sc['Q_lat_mean']:.3f}" if sc["Q_lat_mean"] is not None else "N/A"
        rmsd_txt = f"{sc['rmsd_ref_nm']:.2f} nm" if sc["rmsd_ref_nm"] is not None else "N/A"
        rbend = sc["bend_radius_nm"]
        bend_txt = f"{rbend:.0f} nm" if (rbend is not None and np.isfinite(rbend) and rbend < 1e4) else "Straight"
        self.summary_label.setText(
            f"<b>{model.name}</b> ({res.structure.resolution}, {res.structure.selection_mode}){frame_txt}<br>"
            f"Topology: <b>{rep.topology_class}</b> ({rep.n_monomers_total} mon, {rep.n_protofilaments} PFs) | "
            f"Seam: <b>{rep.seam_interface_id}</b><br>"
            f"R = <b>{sc['radius_mean_nm']:.2f} nm</b> (Ref {res.user_baseline.radius_nm:.2f}) | "
            f"e_max = <b>{sc['e_memet_max']:.3f}</b> | η_max = <b>{sc['eta_max']:.2f}</b> | "
            f"R_bend = <b>{bend_txt}</b><br>"
            f"Q_lat = <b>{q_txt}</b> | F_sep = <b>{sc['F_lat_sep']*100:.1f}%</b> | "
            f"RMSD_ref = <b>{rmsd_txt}</b> | "
            f"N_det = <b>{sc['N_detached']}</b> (abn={sc['N_lattice_attached_abnormal']})"
        )

        # Populate PF table
        pms = sorted(fr.pf_metrics, key=lambda x: x["pf_id"])
        self.pf_table.setRowCount(len(pms))
        for r, pm in enumerate(pms):
            vals = [
                f"PF{pm['pf_id']:02d}",
                str(pm["n_monomers"]),
                f"{pm['theta_rad_deg']:+.2f}",
                f"{pm['theta_tip_deg']:+.2f}" if np.isfinite(pm["theta_tip_deg"]) else "N/A",
                f"{pm['line_rmse_nm']:.3f}",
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
            dd_max = im["delta_d_perp_max_nm"]
            q_min = im["Q_lat_min"]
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
                f"{dd_max:+.2f}" if np.isfinite(dd_max) else "N/A",
                f"{q_min:.3f}" if np.isfinite(q_min) else "N/A",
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
