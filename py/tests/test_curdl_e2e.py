"""End-to-end acceptance tests for curdl CLI, 5 canonical classics, and examples/ sweeps."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from alphacheese_py.aroma.scorer import CheeseAromaScorer
from alphacheese_py.curdl.cli import main as curdl_main
from alphacheese_py.paths import examples_dir, stdlib_dir
from alphacheese_py.sim.engine import SOLUTE_INDEX, run_simulation_from_manifest
from alphacheese_py.sim.recipes import eval_stage_conditions, recipe_from_manifest

CANONICAL_CLASSICS = [
    ("gouda-cheddar", "gouda_cheddar"),
    ("swiss-emmental", "swiss"),
    ("blue-roquefort", "blue"),
    ("bloomy-camembert", "bloomy_rind"),
    ("washed-rind-munster", "washed_rind"),
]


def _invoke_curdl(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    try:
        rc = curdl_main(argv)
        code = 0 if rc is None else int(rc)
    except SystemExit as exc:
        code = 0 if exc.code is None else int(exc.code)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_curdl_console_entrypoint_and_cli_selection_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Verify installed `curdl` script in the active uv environment responds to --help
    curdl_bin = Path(sys.executable).parent / "curdl"
    proc = subprocess.run([str(curdl_bin), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    for subcmd in ("check", "lock", "run", "sweep"):
        assert subcmd in proc.stdout

    classics = stdlib_dir() / "classics.curdl"
    # Multi-recipe file without --recipe must exit 1 listing recipes
    code, _, err = _invoke_curdl(["lock", str(classics), "--out", str(tmp_path)], capsys)
    assert code == 1
    assert "gouda-cheddar" in err

    # Mutually exclusive --recipe and --sweep must exit 1
    code, _, err = _invoke_curdl(
        ["lock", str(classics), "--recipe", "gouda-cheddar", "--sweep", "x"], capsys
    )
    assert code == 1
    assert err.strip() != ""


@pytest.mark.parametrize(("recipe_name", "expected_family"), CANONICAL_CLASSICS)
def test_curdl_run_all_5_classics_and_openpom_landmarks(
    recipe_name: str,
    expected_family: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    classics = stdlib_dir() / "classics.curdl"
    out_dir = tmp_path / recipe_name

    code, out, err = _invoke_curdl(
        ["run", str(classics), "--recipe", recipe_name, "--out", str(out_dir)], capsys
    )
    assert code == 0, f"curdl run {recipe_name} failed:\nstdout={out}\nstderr={err}"

    for artifact in (
        "manifest.json",
        "trajectory.npz",
        "slices_final.parquet",
        "voc_profile.parquet",
        "guards.json",
    ):
        assert (out_dir / artifact).is_file(), f"Missing artifact {artifact} for {recipe_name}"

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    guards = json.loads((out_dir / "guards.json").read_text(encoding="utf-8"))
    assert guards["guards"]["all_passed"] is True, f"Guards failed for {recipe_name}: {guards}"
    assert manifest["scientific_payload"]["expected_family"] == expected_family

    # Verify OpenPOM nearest-family match from simulated VOC profile & trajectory
    voc_rows = pq.read_table(out_dir / "voc_profile.parquet").to_pylist()
    voc_profile = {row["odorant_id"]: float(row["conc_ug_kg"]) for row in voc_rows}
    slices_tbl = pq.read_table(out_dir / "slices_final.parquet").to_pylist()
    assert len(slices_tbl) == manifest["scientific_payload"]["geometry"]["n_shells"]

    traj = np.load(out_dir / "trajectory.npz")
    final_bulk_ph = float(guards["final_state"]["bulk_ph"])
    nh3_headspace_final = float(traj["nh3_headspace_ppmv"][-1])

    # Volume-weighted final moisture from slices_final.parquet
    dz = np.array([float(r["dz_mm"]) for r in slices_tbl])
    vol_w = dz / dz.sum()
    final_moisture = float(np.dot(vol_w, np.array([float(r["moisture"]) for r in slices_tbl])))

    aroma = CheeseAromaScorer().score_profile(
        voc_profile,
        ph=final_bulk_ph,
        temp_c=20.0,
        water_fraction=final_moisture,
        fat_fraction=float(manifest["scientific_payload"]["substrate"]["fat_fraction"]),
        override_nh3_ppmv=nh3_headspace_final,
    )
    assert aroma.nearest_family == expected_family, (
        f"{recipe_name} mapped to {aroma.nearest_landmark} ({aroma.nearest_family}) "
        f"instead of {expected_family}: {aroma.landmark_similarities}"
    )

    # Verify running directly from manifest.json reproduces identical manifest hash
    if recipe_name == "gouda-cheddar":
        out_from_manifest = tmp_path / "from_manifest"
        code2, _, err2 = _invoke_curdl(
            ["run", str(out_dir / "manifest.json"), "--out", str(out_from_manifest)], capsys
        )
        assert code2 == 0, err2
        m2 = json.loads((out_from_manifest / "manifest.json").read_text(encoding="utf-8"))
        assert m2["run_sha256"] == manifest["run_sha256"]

        # Tampered manifest run_sha256 MUST fail closed
        tampered = dict(manifest)
        tampered["run_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="sha256|hash|mismatch|tamper"):
            run_simulation_from_manifest(tampered)


def test_curdl_sweep_examples_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ex_dir = examples_dir()
    example_files = [
        ex_dir / "washed_alpine_sweep.curdl",
        ex_dir / "dry_salted_cheddar_pulse.curdl",
    ]
    for ex_file in example_files:
        assert ex_file.is_file(), f"Missing example file: {ex_file}"
        code, _, err = _invoke_curdl(["check", str(ex_file)], capsys)
        assert code == 0, f"curdl check failed on {ex_file}: {err}"

        out_dir = tmp_path / ex_file.stem
        code, out, err = _invoke_curdl(
            ["sweep", str(ex_file), "--out", str(out_dir), "--workers", "1"], capsys
        )
        assert code == 0, f"curdl sweep failed on {ex_file}:\nstdout={out}\nstderr={err}"

        sm = json.loads((out_dir / "sweep_manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((out_dir / "sweep_summary.json").read_text(encoding="utf-8"))
        parquet_rows = pq.read_table(out_dir / "sweep_summary.parquet").to_pylist()

        n_pts = len(sm["points"])
        assert n_pts == 4
        assert summary["total_points"] == n_pts
        assert summary["passed_points"] == n_pts
        assert summary["all_passed"] is True
        assert len(summary["results"]) == n_pts
        assert len(parquet_rows) == n_pts

        expected_cols = {
            "index",
            "recipe_id",
            "run_sha256",
            "axes_json",
            "all_passed",
            "ph_at_24h",
            "final_bulk_ph",
            "final_surface_ph",
            "final_core_ph",
            "max_headspace_nh3_ppmv",
            "min_aw",
            "max_aw",
            "nearest_landmark",
            "nearest_family",
            "nearest_similarity",
            "total_defect_penalty",
            "wall_time_s",
        }
        assert expected_cols.issubset(set(parquet_rows[0].keys()))

        for pt in sm["points"]:
            pdir = out_dir / pt["recipe_id"]
            for artifact in (
                "manifest.json",
                "trajectory.npz",
                "slices_final.parquet",
                "voc_profile.parquet",
                "guards.json",
            ):
                assert (pdir / artifact).is_file()
            pt_manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
            assert pt_manifest["run_sha256"] == pt["run_sha256"]
            assert pt_manifest["sweep"]["sweep_id"] == sm["sweep_id"]
            assert pt_manifest["sweep"]["index"] == pt["index"]

    # Determinism check: re-locking washed_alpine_sweep.curdl yields identical hashes
    relock_dir = tmp_path / "relock_alpine"
    code, _, err = _invoke_curdl(
        ["lock", str(ex_dir / "washed_alpine_sweep.curdl"), "--out", str(relock_dir)], capsys
    )
    assert code == 0, err
    sm_orig = json.loads((tmp_path / "washed_alpine_sweep" / "sweep_manifest.json").read_text())
    sm_relock = json.loads((relock_dir / "sweep_manifest.json").read_text())
    assert [p["run_sha256"] for p in sm_orig["points"]] == [
        p["run_sha256"] for p in sm_relock["points"]
    ]


def test_every_wash_preserves_salt_outside_window_and_curdl_run_exits_1_on_guard_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Periodic (every ...) wash must return None outside the wash window (Neumann salt retention)
    wash_src = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe wash-test\n"
        "  (geometry plug-1d :half-thickness 18mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.05g-dw/L))\n"
        "  (schedule\n"
        "    (stage acid :for 24h :temp 30C :rh 90%)\n"
        "    (stage wash-stage :for 48h :temp 13C :rh 94% "
        ":wash (every 24h (brine 5%) :for 2h) :max-dt 5h))\n"
        "  guards-standard)\n"
    )
    wash_file = tmp_path / "wash_test.curdl"
    wash_file.write_text(wash_src, encoding="utf-8")
    m_path = tmp_path / "wash_manifest.json"
    code, _, err = _invoke_curdl(["lock", str(wash_file), "--out", str(m_path)], capsys)
    assert code == 0, err

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    rec = recipe_from_manifest(manifest)
    wash_stage = rec.stages[1]

    # Inside [0, 2h) and [24, 26h): active brine; outside: None (zero-flux Neumann, NOT 0.0)
    _, _, b_in = eval_stage_conditions(wash_stage, 1.0)
    _, _, b_out = eval_stage_conditions(wash_stage, 5.0)
    _, _, b_in2 = eval_stage_conditions(wash_stage, 25.0)
    assert b_in == pytest.approx(5.0 * 10000.0 / 58.44)
    assert b_out is None
    assert b_in2 == pytest.approx(5.0 * 10000.0 / 58.44)

    sim = run_simulation_from_manifest(manifest)
    assert sim.guards["all_passed"] is True
    # Salt retained in cheese after wash stage (> 50 mM bulk average, not washed out to 0)
    bulk_nacl = float(np.dot(sim.grid.volume_weights, sim.solutes[-1, :, SOLUTE_INDEX["nacl"]]))
    assert bulk_nacl > 50.0

    # 2. Failed physical guard (0 inoculum -> pH stays ~6.65 > 5.30 at 24h) makes `curdl run` exit 1
    fail_src = (
        '(use "stdlib/cultures.curdl")\n'
        '(use "stdlib/substrates.curdl")\n'
        '(use "stdlib/caves.curdl")\n'
        "(recipe fail-acid\n"
        "  (geometry plug-1d :half-thickness 20mm :shells 10 :surface-dz 0.25mm)\n"
        "  curd-semi-soft\n"
        "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.0g-dw/L))\n"
        "  (schedule (stage acid :for 24h :temp 30C :rh 90%))\n"
        "  guards-standard)\n"
    )
    fail_file = tmp_path / "fail_acid.curdl"
    fail_file.write_text(fail_src, encoding="utf-8")
    fail_out = tmp_path / "fail_out"
    code, _, _ = _invoke_curdl(["run", str(fail_file), "--out", str(fail_out)], capsys)
    assert code == 1
    assert (fail_out / "guards.json").is_file()
    assert json.loads((fail_out / "guards.json").read_text())["guards"]["all_passed"] is False


def test_explicit_zero_mM_brine_desalts_vs_none_neumann_retention(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: explicit `:brine 0mM` leaches salt; `none`/outside window stays Neumann None."""
    from alphacheese_py.sim.recipes import StageSpec

    # 1. Stage condition evaluation distinguishes explicit const 0.0 from none/outside-window None
    s_zero = StageSpec("desalt", 24.0, 12.0, 90.0, brine_curve={"kind": "const", "nacl_mM": 0.0})
    s_none = StageSpec("hold", 24.0, 12.0, 90.0, brine_curve={"kind": "none"})
    s_every = StageSpec(
        "wash",
        48.0,
        12.0,
        90.0,
        brine_curve={"kind": "every", "period_h": 24.0, "for_h": 2.0, "nacl_mM": 500.0},
    )
    s_pulse = StageSpec(
        "pulse",
        24.0,
        12.0,
        90.0,
        brine_curve={
            "kind": "pulse",
            "base_nacl_mM": 0.0,
            "peak_nacl_mM": 500.0,
            "at_h": 4.0,
            "for_h": 4.0,
        },
    )

    assert eval_stage_conditions(s_zero, 5.0)[2] == 0.0
    assert eval_stage_conditions(s_none, 5.0)[2] is None
    assert eval_stage_conditions(s_every, 1.0)[2] == 500.0
    assert eval_stage_conditions(s_every, 5.0)[2] is None
    assert eval_stage_conditions(s_pulse, 1.0)[2] is None
    assert eval_stage_conditions(s_pulse, 5.0)[2] == 500.0
    assert eval_stage_conditions(s_pulse, 10.0)[2] is None

    # 2. End-to-end 24h simulation: `:brine 0mM` leaches high initial NaCl vs `:brine` omitted
    def _run_salt_case(name: str, extra_stage_kw: str) -> float:
        src = (
            '(use "stdlib/cultures.curdl")\n'
            '(use "stdlib/caves.curdl")\n'
            f"(recipe {name}\n"
            "  (geometry plug-1d :half-thickness 12mm :shells 10 :surface-dz 0.25mm)\n"
            "  (substrate :lactose 34mM :citrate 9mM :moisture 0.50 :fat 0.27 :nacl 500mM)\n"
            "  (consortium (strain lactococcus-lactis-inf517 :at :paste :init 0.06g-dw/L))\n"
            "  (schedule\n"
            "    (stage acid :for 24h :temp 30C :rh 90%)\n"
            f"    (stage hold-or-desalt :for 24h :temp 12C :rh 90% {extra_stage_kw}))\n"
            "  guards-standard)\n"
        )
        f = tmp_path / f"{name}.curdl"
        f.write_text(src, encoding="utf-8")
        m_path = tmp_path / f"{name}_manifest.json"
        code, _, err = _invoke_curdl(["lock", str(f), "--out", str(m_path)], capsys)
        assert code == 0, err
        sim = run_simulation_from_manifest(json.loads(m_path.read_text(encoding="utf-8")))
        return float(np.dot(sim.grid.volume_weights, sim.solutes[-1, :, SOLUTE_INDEX["nacl"]]))

    nacl_zero_bath = _run_salt_case("desalt-zero", ":brine 0mM")
    nacl_neumann_hold = _run_salt_case("hold-none", "")

    assert nacl_neumann_hold > 450.0
    assert nacl_zero_bath < nacl_neumann_hold - 50.0
