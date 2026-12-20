"""Exercise the ChimeraX export entry point without ChimeraX or Qt."""

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from mtgeom.io_readers import DCDTrajectoryReader, load_structure
from mtgeom.pipeline import analyze_static, analyze_trajectory
from mtgeom.synthetic import generate_synthetic_13pf_centroids, write_synthetic_dcd, write_synthetic_pdb


class MockAtoms:
    def __init__(self, names, rows, coords, coord_indices):
        self.names, self.rows, self.coords = names, rows, coords
        self.coord_indices = coord_indices

    def __getitem__(self, mask):
        return MockAtoms(self.names[mask], self.rows[mask], self.coords[mask], self.coord_indices[mask])

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


class MockModel:
    def __init__(self, filename, names, atoms, frames, *, order=None):
        self.filename = str(filename)
        self.name = filename.name
        self.num_coordsets = len(frames)
        self.coordset_ids = [10 + 2 * i for i in range(len(frames))]
        self.active_coordset_id = self.coordset_ids[-1]
        if order is None:
            order = np.arange(len(names))
        self.atoms = MockAtoms(names[order], atoms[order], frames[-1][order], order)
        self._coordsets = dict(zip(self.coordset_ids, frames))

    def coordset(self, coordset_id):
        return SimpleNamespace(xyzs=self._coordsets[coordset_id])

    @property
    def active_coordset(self):
        return self.coordset(self.active_coordset_id)


@pytest.fixture
def bundle_cmd(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("chimerax_bundle.src.cmd")


def test_bundle_ignores_stale_installed_mtgeom(bundle_cmd, monkeypatch):
    stale = ModuleType("mtgeom")
    stale.__version__ = "0.1.0"
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "mtgeom", stale)
        importlib.reload(sys.modules[bundle_cmd.__package__])
        importlib.reload(bundle_cmd)
        assert sys.modules["mtgeom"] is stale
        assert bundle_cmd.__version__ == "0.6.4"
        assert bundle_cmd.AnalysisResult.__module__ == f"{bundle_cmd.__package__}._mtgeom.pipeline"
        assert bundle_cmd.write_outputs.__module__ == bundle_cmd.AnalysisResult.__module__


@pytest.fixture(scope="module")
def lattice(tmp_path_factory):
    root = tmp_path_factory.mktemp("chimerax_lattice")
    points, subtypes, slots = generate_synthetic_13pf_centroids(
        n_monomers_per_pf=8,
        missing_slots=(5,),
        internal_vacancies=tuple((9, z) for z in range(2, 8)),
    )
    points[:, 1] *= -1
    backbone = write_synthetic_pdb(root / "backbone.pdb", points, subtypes, atoms_per_monomer=100, atom_name="BB")
    lines = []
    names = []
    atoms = []
    xyz = []
    bb_rows = []

    def add_atom(line):
        name = line[12:16].strip()
        if name == "BB":
            bb_rows.append(len(atoms))
        names.append(name)
        atoms.append(SimpleNamespace(residue=SimpleNamespace(
            chain_id=line[21:22].strip(), number=int(line[22:26]), name=line[17:20].strip(),
        )))
        xyz.append([float(line[col:col + 8]) for col in (30, 38, 46)])
        lines.append(line[:6] + f"{len(atoms):5d}" + line[11:])

    add_atom("HETATM    1  W   HOH W   1      70.000  80.000  90.000  1.00  0.00           O\n")
    for line in backbone.read_text().splitlines(keepends=True):
        if line.startswith("ATOM"):
            add_atom(line)
            if int(line[22:26]) == 50:
                add_atom(line[:12] + " SC1" + line[16:])
        elif line.startswith("TER"):
            lines.append(line)
    add_atom("HETATM    1  NA   NA I   1      90.000  80.000  70.000  1.00  0.00          NA\n")
    pdb = root / "lattice.pdb"
    pdb.write_text("".join(lines) + "END\n", encoding="ascii")

    bb_rows = np.asarray(bb_rows)
    first = np.asarray(xyz)
    last = first.copy()
    # Bring the two flanks of the missing PF closer in the final turn, forming new cross-gap contacts.
    i, j = slots.index((4, 7)), slots.index((6, 7))
    delta = (points[j] - points[i]) * 10.0 * 0.30
    for monomer, displacement in ((i, delta), (j, -delta)):
        last[bb_rows[monomer * 100:(monomer + 1) * 100]] += displacement
    frames = [first, first.copy(), last, first.copy()]
    names = np.asarray(names)
    atoms = np.asarray(atoms, dtype=object)
    # The CLI PDB parser excludes HETATM records, while the live model also has water and an ion.
    cli_frames = [frame[1:-1] for frame in frames]
    dcd = write_synthetic_dcd(root / "lattice.dcd", cli_frames)
    frames = [frame.astype(np.float32).astype(np.float64) for frame in frames]
    # ChimeraX atom collection positions can differ from the native coordinate-set indices.
    order = np.r_[1, 0, np.arange(2, len(names))]
    return SimpleNamespace(
        pdb=pdb, dcd=dcd, bb_rows=bb_rows, frames=frames,
        trajectory=MockModel(pdb, names, atoms, frames, order=order),
        static=MockModel(pdb, names, atoms, [first]),
    )


def assert_plots_match(result, files, cli_result, figures):
    plot_keys = {key for key in files if key.startswith("fig_")}
    assert plot_keys == {
        key for key in cli_result.output_files if key.startswith("fig_")
    }
    assert {key.split("_")[1] for key in plot_keys} == figures
    assert len(plot_keys) == 2 * len(figures)
    for key in sorted(plot_keys):
        path = Path(result.output_files[key])
        if key.endswith("_png"):
            png = path.read_bytes()
            assert png.startswith(b"\x89PNG\r\n\x1a\n")
            assert png == Path(cli_result.output_files[key]).read_bytes(), key
        else:
            assert path.read_bytes().startswith(b"%PDF-")


def test_chimerax_trajectory_exports_match_cli(bundle_cmd, lattice, tmp_path):
    result, files = bundle_cmd.export_chimerax_full_trajectory(
        None, lattice.trajectory, tmp_path / "bundle", stride=2,
    )
    cli = analyze_trajectory(
        lattice.pdb, lattice.dcd, traj_length_unit="A", stride=2,
        out_dir=tmp_path / "cli", make_plots=True,
    )
    assert [frame.frame_idx for frame in result.frame_results] == [0, 2]
    assert result.ref_window_diagnostics is None
    assert result.event_provenance == cli.event_provenance
    assert result.event_provenance["lateral"]["detection_mode"] == "physical_persistence"
    assert result.contact_profile.lateral_sep_delta_nm == 1.10
    assert result.contact_profile.lateral_Q_sep == 0.10
    assert result.topology.integrity_report.to_dict() == cli.topology.integrity_report.to_dict()
    assert result.topology.integrity_report.missing_pf_ids
    assert result.topology.integrity_report.truncated_protofilaments
    assert len(lattice.frames[2]) > len(lattice.bb_rows)
    assert result.final_coords_nm.shape == (len(lattice.bb_rows), 3)
    np.testing.assert_array_equal(result.final_coords_nm, lattice.frames[2][lattice.bb_rows] * 0.1)
    overlay = DCDTrajectoryReader(files["chimerax_frame_dcd"], length_unit="A")
    np.testing.assert_array_equal(overlay.read_frame_nm(0), lattice.frames[2] * 0.1)

    closures = result.frame_results[-1].closure_metrics
    assert any(row["n_closure_contacts"] > 0 and row["rho_native_ref_per_nm"] > 0 for row in closures)
    assert closures == cli.frame_results[-1].closure_metrics
    assert_plots_match(result, files, cli, {"S1", "S2", "T1", "T2", "T3"})


def test_chimerax_static_export_matches_cli(bundle_cmd, lattice, tmp_path):
    result, files = bundle_cmd.export_chimerax_full_trajectory(None, lattice.static, tmp_path / "bundle")
    cli = analyze_static(lattice.pdb, out_dir=tmp_path / "cli", make_plots=True)
    assert result.mode == "static"
    assert len(result.frame_results) == 1
    assert result.topology.integrity_report.to_dict() == cli.topology.integrity_report.to_dict()
    np.testing.assert_array_equal(result.final_coords_nm, result.structure.coords_nm)
    np.testing.assert_array_equal(result.final_coords_nm, lattice.static.atoms.coords[lattice.bb_rows] * 0.1)
    closures = result.frame_results[0].closure_metrics
    assert closures and all(row["rho_native_ref_per_nm"] > 0 for row in closures)
    assert closures == cli.frame_results[0].closure_metrics
    assert_plots_match(result, files, cli, {"S1", "S2"})


def test_chimerax_explicit_ref_window_matches_cli(bundle_cmd, lattice, tmp_path):
    timeline = tmp_path / "frame_times.csv"
    timeline.write_text("frame,time_ns\n0,0.0\n1,0.5\n2,1.5\n3,2.0\n", encoding="ascii")
    result, _ = bundle_cmd.export_chimerax_full_trajectory(
        None, lattice.trajectory, tmp_path / "bundle", timeline_path=timeline,
        ref_window="0.0:1.5", make_plots=False, export_chimerax=False,
    )
    cli = analyze_trajectory(
        lattice.pdb, lattice.dcd, traj_length_unit="A", timeline_path=timeline, ref_window="0.0:1.5",
    )
    assert [frame.time_ns for frame in result.frame_results] == [0.0, 0.5, 1.5, 2.0]
    assert result.event_provenance["lateral"]["detection_mode"] == "ref_window_fdr"
    for key in (
        "reference_window_diagnostics", "contact_calibration", "event_testing_provenance",
        "events_lateral", "events_longitudinal", "summary_card_final",
    ):
        assert result.summary_dict[key] == cli.summary_dict[key]


def test_chimerax_static_external_reference_matches_cli(bundle_cmd, lattice, tmp_path):
    target_path = tmp_path / "rotated.pdb"
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    rotated = lattice.static.atoms.coords @ rotation
    lines = lattice.pdb.read_text().splitlines(keepends=True)
    coords = iter(rotated)
    target_path.write_text("".join(
        line[:30] + "".join(f"{value:8.3f}" for value in next(coords)) + line[54:]
        if line.startswith(("ATOM  ", "HETATM")) else line
        for line in lines
    ), encoding="ascii")
    target = MockModel(target_path, lattice.static.atoms.names, lattice.static.atoms.rows, [rotated])
    cli = analyze_static(target_path, ref_path=lattice.pdb)
    result, _, _ = bundle_cmd.run_analysis_on_chimerax_model(
        None, target, ref_model=lattice.static, render=False,
    )
    direct = bundle_cmd.analyze_chimerax_structure(
        bundle_cmd.structure_from_chimerax_model(target),
        ref_struct=bundle_cmd.structure_from_chimerax_model(lattice.static),
    )
    assert load_structure(target_path).n_atoms != result.structure.n_atoms
    np.testing.assert_allclose(result.frame_results[0].axis_unit, cli.frame_results[0].axis_unit)
    assert result.summary_dict["summary_card_final"] == cli.summary_dict["summary_card_final"]
    assert result.summary_dict["summary_card_final"]["ILR_pct"] == pytest.approx(0.0)
    np.testing.assert_allclose(direct.frame_results[0].axis_unit, cli.frame_results[0].axis_unit)
    direct_card = direct.summary_dict["summary_card_final"]
    cli_card_no_ilr = {k: v for k, v in cli.summary_dict["summary_card_final"].items() if k not in ("ILR_pct", "T_nm_inv3", "T_gap_nm_inv3")}
    assert direct_card == cli_card_no_ilr


def test_plotting_does_not_mutate_rcparams_or_hijack_chimerax_backend(bundle_cmd, lattice, tmp_path, monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt

    plotting = importlib.import_module(f"{bundle_cmd.__package__}._mtgeom.plotting")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "chimerax", ModuleType("chimerax"))
        orig_use = matplotlib.use
        calls = []
        patch.setattr(matplotlib, "use", lambda *a, **kw: calls.append((a, kw)))
        importlib.reload(plotting)
        assert calls == []
        patch.setattr(matplotlib, "use", orig_use)

    sentinel_spines = True
    plt.rcParams["axes.spines.top"] = sentinel_spines
    result, _ = bundle_cmd.export_chimerax_full_trajectory(
        None, lattice.static, tmp_path / "rc_check", make_plots=True, export_chimerax=False,
    )
    assert plt.rcParams["axes.spines.top"] is sentinel_spines
    assert result.mode == "static"


def test_source_monomers_preserves_segid_with_extra_short_chain(bundle_cmd, tmp_path):
    pts, subs, _ = generate_synthetic_13pf_centroids(n_monomers_per_pf=2)
    base_pdb = write_synthetic_pdb(tmp_path / "base.pdb", pts, subs, atoms_per_monomer=105, atom_name="BB")
    extra = [
        "ATOM      1  BB  ALA Z   1      50.000  50.000  50.000  1.00  0.00           C\n",
        "TER\n",
    ]
    base_lines = []
    for line in base_pdb.read_text().splitlines(keepends=True):
        if line.startswith("ATOM"):
            # Inject an explicit segid in columns 73-76 (e.g. A001)
            line = line[:72].ljust(72) + "A001\n"
        base_lines.append(line)
    pdb = tmp_path / "with_short.pdb"
    pdb.write_text("".join(extra + base_lines), encoding="ascii")

    residues = []
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM"):
            residues.append((line[21:22].strip(), int(line[22:26]), line[17:20].strip()))
    mons = bundle_cmd._source_monomers(str(pdb), "CG", residues)
    assert mons is not None
    long_mons = [m for m in mons if len(m.atom_indices) >= 100]
    assert long_mons and all(m.segid == "A001" for m in long_mons)


def test_extract_crr_groups_handles_leading_sc_and_single_frame_sentinel(bundle_cmd):
    # Leading SC1 before first BB with cpp_pointer=None must not raise IndexError.
    # Single-frame model coord_indices sentinel (4294967295) must be ignored.
    names = np.array(["SC1", "BB", "SC1"], dtype=object)
    rows = np.array([
        SimpleNamespace(residue=SimpleNamespace(chain_id="A", number=1, name="ALA")),
        SimpleNamespace(residue=SimpleNamespace(chain_id="A", number=2, name="GLY")),
        SimpleNamespace(residue=SimpleNamespace(chain_id="A", number=2, name="GLY")),
    ], dtype=object)
    coords = np.zeros((3, 3), dtype=np.float64)
    sentinel = np.array([4294967295, 4294967295, 4294967295], dtype=np.uint32)
    model = SimpleNamespace(
        num_coordsets=1,
        atoms=MockAtoms(names, rows, coords, sentinel),
    )
    from chimerax_bundle.src._mtgeom.io_readers import MonomerRecord
    mon = MonomerRecord(
        monomer_idx=0, label="M001", chain_id="A", segid="A001",
        subunit_type="alpha", subunit_id_source="segid_prefix",
        atom_indices=np.array([0], dtype=np.int64),
        resids=np.array([2], dtype=np.int64),
        resnames=["GLY"], all_backbone_count=1,
        selected_mask=np.array([True]),
    )
    groups = bundle_cmd._extract_crr_groups(model, [mon], "CG")
    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0], [1, 2])

    # Multi-frame model with numpy coordset_ids (matches real ChimeraX 1.10) must not raise ValueError
    multi_model = SimpleNamespace(
        num_coordsets=2,
        coordset_ids=np.array([1, 2], dtype=np.int32),
        coordset=lambda cs_id: SimpleNamespace(xyzs=np.zeros((3, 3), dtype=np.float64)),
        atoms=MockAtoms(names, rows, coords, np.array([0, 1, 2], dtype=np.uint32)),
    )
    groups_multi = bundle_cmd._extract_crr_groups(multi_model, [mon], "CG")
    assert len(groups_multi) == 1
    np.testing.assert_array_equal(groups_multi[0], [1, 2])


def test_live_and_static_ref_compute_ilr_and_log_without_rmsd(bundle_cmd, lattice, tmp_path, monkeypatch):
    # Trajectory live analysis: Frame 1 ILR = 0%, no RMSD in log
    traj = lattice.trajectory
    traj.active_coordset_id = traj.coordset_ids[0]
    res_f1, _, _ = bundle_cmd.run_analysis_on_chimerax_model(
        None, traj, selection_mode="core", render=False,
    )
    assert res_f1.summary_dict["summary_card_final"]["ILR_pct"] == pytest.approx(0.0)
    traj.active_coordset_id = traj.coordset_ids[2]
    res_f2, _, _ = bundle_cmd.run_analysis_on_chimerax_model(
        None, traj, selection_mode="core", render=False,
    )
    assert "ILR_pct" in res_f2.summary_dict["summary_card_final"]
    assert np.isfinite(res_f2.summary_dict["summary_card_final"]["ILR_pct"])

    # Standalone static without ref: ILR absent
    res_self, _, _ = bundle_cmd.run_analysis_on_chimerax_model(
        None, lattice.static, selection_mode="core", render=False,
    )
    assert "ILR_pct" not in res_self.summary_dict["summary_card_final"]

    # Mock ChimeraX errors/markers modules to test mtgeom_analyze_cmd logging & UserError wrapping
    fake_errors = ModuleType("chimerax.core.errors")
    class FakeUserError(Exception):
        pass
    fake_errors.UserError = FakeUserError
    fake_markers = ModuleType("chimerax.markers")
    class FakeMarkerSet:
        pass
    fake_markers.MarkerSet = FakeMarkerSet
    patch_mods = {
        "chimerax": ModuleType("chimerax"),
        "chimerax.core": ModuleType("chimerax.core"),
        "chimerax.core.errors": fake_errors,
        "chimerax.markers": fake_markers,
    }
    logged = []
    session = SimpleNamespace(logger=SimpleNamespace(info=logged.append))
    with monkeypatch.context() as patch:
        for k, v in patch_mods.items():
            patch.setitem(sys.modules, k, v)
        bundle_cmd.mtgeom_analyze_cmd(session, [traj], selection="core", render=False)
        assert len(logged) == 1
        assert "ILR=" in logged[0]
        assert "RMSD_ref=" not in logged[0]
        with pytest.raises(FakeUserError):
            bundle_cmd.mtgeom_export_cmd(session, [traj, lattice.static], str(tmp_path / "x"))

    # chimerax_export handles source_path with Windows-illegal ':' without crashing
    from chimerax_bundle.src._mtgeom.chimerax_export import export_chimerax_overlay
    from dataclasses import replace
    res_colon = replace(res_self, structure=replace(res_self.structure, source_path="model:1:A"))
    cx = export_chimerax_overlay(res_colon, tmp_path / "colon_cx")
    assert Path(cx["chimerax_cxc"]).is_file()
